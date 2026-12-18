from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import shlex

from pydantic import JsonValue
import pytest

from mistralai_vibe_local_harness.protocol import (
    RustRuntimeBuiltinToolCall,
    RustRuntimeBuiltinToolCallAction,
    RustRuntimeBuiltinToolName,
    RustToolFailedEvent,
    RustToolSucceededEvent,
)
from mistralai_vibe_local_harness.vibe import _sandbox_helper
from mistralai_vibe_local_harness.vibe._file_tools import execute_file_tool
from mistralai_vibe_local_harness.vibe._runtime_config import LocalRuntimeAdapterConfig
from mistralai_vibe_local_harness.vibe._sandbox import SandboxExecResult


class FakeFileSandbox:
    python = "python"

    def __init__(self, workspace: Path) -> None:
        self.workspace = str(workspace)

    async def execute(
        self, command: str, cwd: str, timeout: float | None
    ) -> SandboxExecResult:
        output = StringIO()
        with redirect_stdout(output):
            exit_code = _sandbox_helper.main(shlex.split(command)[-3:])
        return SandboxExecResult(exit_code, output.getvalue(), "")

    async def read_file(self, path: str, max_bytes: int) -> bytes | None:
        raise AssertionError("file tool must use the sandbox helper")


def _call(
    name: RustRuntimeBuiltinToolName, **arguments: JsonValue
) -> RustRuntimeBuiltinToolCallAction:
    return RustRuntimeBuiltinToolCallAction(
        action_id="action",
        turn_id="turn",
        call_id="call",
        call=RustRuntimeBuiltinToolCall(name=name, arguments=arguments),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("sandboxed", [False, True], ids=["host", "sandbox"])
async def test_edit_diagnostics_support_one_exact_retry(
    tmp_path: Path, sandboxed: bool
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "example.txt"
    original = (
        b"\xef\xbb\xbfheader\r\n    value = alpha\r\n" + b"    value = beta\r\n" * 6
    )
    target.write_bytes(original)
    config = LocalRuntimeAdapterConfig.at(
        workspace, sandbox=FakeFileSandbox(workspace) if sandboxed else None
    )

    read = await execute_file_tool(
        _call("file_system.read_file", path=target.name), config
    )
    assert isinstance(read, RustToolSucceededEvent)
    current = original.replace(b"    value = alpha", b"\tvalue = alpha")
    target.write_bytes(current)

    for old_string, kind, hint in [
        ("    value = alpha", "missing_match", "the text at line 2"),
        ("    value = beta", "ambiguous_match", "at lines 3, 4, 5, 6, 7 and 1 more"),
    ]:
        failure = await execute_file_tool(
            _call(
                "file_system.edit",
                file_path=target.name,
                old_string=old_string,
                new_string="    value = delta",
            ),
            config,
        )
        assert isinstance(failure, RustToolFailedEvent)
        assert failure.result.error.code == "tool_failed"
        assert failure.result.error.details == {"kind": kind}
        assert hint in failure.result.error.message
        assert target.read_bytes() == current

    reread = await execute_file_tool(
        _call("file_system.read_file", path=target.name, offset=1, limit=2), config
    )
    assert isinstance(reread, RustToolSucceededEvent)
    assert isinstance(reread.result.structured_content, dict)
    content = reread.result.structured_content["content"]
    assert isinstance(content, str)
    assert "\tvalue = alpha" in content
    assert "    value = beta" in content

    repaired = await execute_file_tool(
        _call(
            "file_system.edit",
            file_path=target.name,
            old_string="\tvalue = alpha\n    value = beta",
            new_string="\tvalue = alpha\n    value = delta",
        ),
        config,
    )
    assert isinstance(repaired, RustToolSucceededEvent)
    assert target.read_bytes() == current.replace(b"value = beta", b"value = delta", 1)
    assert repaired.result.meta is not None

    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"private")
    denied = await execute_file_tool(
        _call(
            "file_system.edit",
            file_path=str(outside),
            old_string="missing",
            new_string="new",
        ),
        config,
    )
    assert isinstance(denied, RustToolFailedEvent)
    assert denied.result.error.details is None
    assert "outside the workspace" in denied.result.error.message
    assert outside.read_bytes() == b"private"
