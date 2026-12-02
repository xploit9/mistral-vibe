"""The `enable_subagents` switch, seen through a `vibe -p` process driven
against the mock model server.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from threading import Barrier, BrokenBarrierError

import pytest

from tests.e2e.agent_loop_characterization.support import (
    assistant_text_chunks,
    single_tool_call_chunks,
)
from tests.e2e.common import (
    read_export,
    read_export_config,
    run_rust_vibe,
    run_vibe_headless,
    write_e2e_config,
)
from tests.e2e.mock_server import ChatCompletionsRequestPayload, StreamingMockServer

pytestmark = [pytest.mark.timeout(90), pytest.mark.usefixtures("setup_e2e_env")]


def _search_for_subagents_then_answer(
    request_index: int, _payload: ChatCompletionsRequestPayload
) -> list[dict[str, object]]:
    if request_index > 0:
        return assistant_text_chunks("All done.")
    return single_tool_call_chunks(
        call_id="call_search",
        tool_name="search_tool_functions",
        arguments={"mode": "best_match", "query": "subagent spawn"},
    )


def _tool_results(payload: ChatCompletionsRequestPayload) -> list[str]:
    return [
        str(message.get("content", ""))
        for message in payload.get("messages", [])
        if message.get("role") == "tool"
    ]


@pytest.mark.parametrize(
    "streaming_mock_server", [_search_for_subagents_then_answer], indirect=True
)
@pytest.mark.parametrize(
    ("setting", "enabled"), [(False, False), (None, True), (True, True)]
)
def test_subagent_surface_follows_the_switch(
    streaming_mock_server: StreamingMockServer,
    e2e_workdir: Path,
    tmp_path: Path,
    setting: bool | None,
    enabled: bool,
) -> None:
    """*Prepare*: `enable_subagents` absent, off or on, and a model that searches the
    tool functions for subagents.
    *Do*: Run `vibe -p --auto-approve`.
    *Assert*: Off, the system prompt has no Agents section and the search
    finds no subagent function; on, both are there. The export shows the
    setting either way.
    """
    # Prepare
    write_e2e_config(
        Path(os.environ["VIBE_HOME"]),
        streaming_mock_server.api_base,
        settings=[]
        if setting is None
        else [f"enable_subagents = {str(setting).lower()}"],
    )
    output_dir = tmp_path / "out"

    # Do
    result = run_vibe_headless(
        e2e_workdir, ["-p", "hello", "--auto-approve", "--output-dir", str(output_dir)]
    )

    # Assert
    assert result.returncode == 0, result.stderr
    first_request = json.dumps(streaming_mock_server.requests[0])
    assert ("## Agents" in first_request) is enabled
    assert ("tools.agents" in first_request) is enabled
    assert ("Delegation in Vibe" in first_request) is enabled
    [search_result] = _tool_results(streaming_mock_server.requests[1])
    expected = "agents.spawn" if enabled else "No matching tool functions found"
    assert expected in search_result, search_result
    assert ("agents." in search_result) is enabled, search_result
    assert read_export_config(output_dir)["enable_subagents"] is enabled


_PARENT_TASK = "Collect two independent evidence reports"
_SCOPES = ("routing", "storage")
_SPAWN_AND_COLLECT = """
async function main() {
  for (const name of ["routing", "storage"]) {
    await tools.agents.spawn({
      name, config_name: "explore",
      message: "Check only the " + name + " layer."
    });
  }
  for (let attempt = 0; attempt < 80; attempt++) {
    const { agents } = await tools.agents.list({});
    if (agents.length === 2 && agents.every((agent) => agent.status !== "running")) {
      return agents;
    }
    await tools.self.sleep({ seconds: 0.2 });
  }
  return "Workers did not finish";
}
"""


@pytest.mark.usefixtures("rust_cli")
def test_default_explorers_run_in_parallel_and_report_without_writes(
    e2e_workdir: Path, tmp_path: Path
) -> None:
    overlap = Barrier(len(_SCOPES), timeout=15)

    def answer(
        _index: int, payload: ChatCompletionsRequestPayload
    ) -> list[dict[str, object]]:
        messages = payload.get("messages", [])
        user_input = " ".join(
            str(message.get("content", ""))
            for message in messages
            if message.get("role") == "user"
        )
        if _PARENT_TASK in user_input:
            if not _tool_results(payload):
                return single_tool_call_chunks(
                    call_id="spawn_explorers",
                    tool_name="run_typescript",
                    arguments={"code": _SPAWN_AND_COLLECT},
                )
            if all(f"Evidence from {scope}" in user_input for scope in _SCOPES):
                return assistant_text_chunks("Collected both reports.")
            return assistant_text_chunks(f"Missing reports: {_tool_results(payload)}")
        scope = next(
            (
                scope
                for scope in _SCOPES
                if f"Check only the {scope} layer." in user_input
            ),
            None,
        )
        if scope is None:
            return assistant_text_chunks("Unknown test task")
        if not _tool_results(payload):
            try:
                overlap.wait()
            except BrokenBarrierError:
                return assistant_text_chunks("The explorers did not overlap.")
            if scope == "routing":
                return single_tool_call_chunks(
                    call_id="explorer_attempts_write",
                    tool_name="write_file",
                    arguments={
                        "path": "unexpected.txt",
                        "content": "A read-only child cannot write.",
                    },
                )
        return assistant_text_chunks(f"Evidence from {scope}")

    server = StreamingMockServer(chunk_factory=answer)
    server.start()
    try:
        write_e2e_config(
            Path(os.environ["VIBE_HOME"]),
            server.api_base,
            settings=["enable_model_catalog = false"],
        )
        output_dir = tmp_path / "delegation"
        result = run_rust_vibe(
            e2e_workdir,
            [
                "-p",
                _PARENT_TASK,
                "--auto-approve",
                "--time-limit",
                "30",
                "--output-dir",
                str(output_dir),
            ],
        )
    finally:
        server.stop()

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "Collected both reports."
    assert not (e2e_workdir / "unexpected.txt").exists()
    export = read_export(output_dir)
    assert export.subagents is not None
    assert {(child.agent_name, child.agent_type) for child in export.subagents} == {
        (scope, "explore") for scope in _SCOPES
    }
    assert all(child.journal_dir for child in export.subagents)
