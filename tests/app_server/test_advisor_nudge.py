from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("mistralai_vibe_local_harness.vibe")

from mistralai_vibe_local_harness.protocol import (
    JsonObject,
    RustAlwaysHookSelector as Always,
    RustHarnessHookBinding,
    RustHookToolCall,
    RustPostToolCallHookInput,
    RustProtocolError,
    RustProvidedToolCall,
    RustRuntimeBuiltinToolCall,
    RustTextContentBlock,
    RustToolFailureResult,
    RustToolSuccessResult,
)
from mistralai_vibe_local_harness.vibe import (
    CompiledHooks,
    HookContext,
    LocalRuntimeAdapterConfig,
)
from vibe.app_server._advisor_nudge import (
    ADVISOR_NUDGE,
    ADVISOR_NUDGE_BINDING_ID,
    AdvisorSessions,
    advisor_nudge_hook,
    merge_advisor_nudge_hook,
)

_SESSION = "session-1"
_FAILING: JsonObject = {
    "command": "pytest tests/test_cache.py",
    "description": "Run tests",
}


def _context(
    tmp_path: Path, turn_id: str = "turn-1", session_id: str = _SESSION
) -> HookContext:
    return HookContext(
        config=LocalRuntimeAdapterConfig.at(cwd=tmp_path, roots=(tmp_path,)),
        messages=(),
        session_id=session_id,
        turn_id=turn_id,
    )


def _bash(arguments: JsonObject) -> RustHookToolCall:
    return RustHookToolCall(
        action_id="action-1",
        call_id="call-1",
        call=RustRuntimeBuiltinToolCall(name="file_system.bash", arguments=arguments),
    )


# Bash results as Core returns them: the output is in structured_content only.
def _ran(returncode: int, stdout: str = "") -> RustToolSuccessResult:
    return RustToolSuccessResult(
        structured_content={"stdout": stdout, "stderr": "", "returncode": returncode}
    )


def _printed(stdout: str) -> RustToolSuccessResult:
    return _ran(0, stdout)


def _texts(result: RustToolSuccessResult | RustToolFailureResult) -> list[str]:
    return [
        block.text
        for block in result.content
        if isinstance(block, RustTextContentBlock)
    ]


class _Nudge:
    def __init__(self, tmp_path: Path, *, advisor: bool = True) -> None:
        self.tmp_path = tmp_path
        self.advisor = advisor
        self.sessions: AdvisorSessions = {_SESSION: lambda: self.advisor}
        self.handler = advisor_nudge_hook(self.sessions)

    async def __call__(
        self,
        call: RustHookToolCall,
        result: RustToolSuccessResult | RustToolFailureResult,
        **context: str,
    ) -> list[str]:
        hook_input = RustPostToolCallHookInput(tool_call=call, tool_result=result)
        out = await self.handler(hook_input, _context(self.tmp_path, **context))
        return _texts(out.output.tool_result)


@pytest.mark.asyncio
async def test_a_check_that_fails_again_gets_one_reminder_per_turn(
    tmp_path: Path,
) -> None:
    nudge = _Nudge(tmp_path)

    first = await nudge(_bash(_FAILING), _ran(1))
    passing = await nudge(_bash({"command": "ls"}), _ran(0))
    rerun: JsonObject = {
        **_FAILING,
        "description": "Rerun tests",
        "timeout_seconds": 300,
    }
    again = await nudge(_bash(rerun), _ran(1))
    third = await nudge(_bash(_FAILING), _ran(1))
    next_turn = await nudge(_bash(_FAILING), _ran(1), turn_id="turn-2")

    assert ADVISOR_NUDGE not in first + passing
    assert [json.loads(again[0]), again[1]] == [
        {"stdout": "", "stderr": "", "returncode": 1},
        ADVISOR_NUDGE,
    ]
    assert ADVISOR_NUDGE not in third
    # A new turn starts counting again: one failure is no repeat yet.
    assert ADVISOR_NUDGE not in next_turn


@pytest.mark.asyncio
async def test_a_repeated_tool_failure_or_timeout_counts(tmp_path: Path) -> None:
    nudge = _Nudge(tmp_path)
    edit = RustHookToolCall(
        action_id="action-2",
        call_id="call-2",
        call=RustRuntimeBuiltinToolCall(
            name="file_system.edit", arguments={"file_path": "a.py", "old_string": "x"}
        ),
    )
    failure = RustToolFailureResult(
        content=[RustTextContentBlock(text="not found")],
        error=RustProtocolError(
            code="tool_failed", message="old_string not found", retryable=False
        ),
    )
    timed_out = RustToolSuccessResult(
        structured_content={"returncode": 0, "timed_out": True}
    )

    assert ADVISOR_NUDGE not in await nudge(edit, failure)
    assert ADVISOR_NUDGE in await nudge(edit, failure)
    assert ADVISOR_NUDGE not in await nudge(
        _bash({"command": "sleep 9"}), timed_out, turn_id="t2"
    )
    assert ADVISOR_NUDGE in await nudge(
        _bash({"command": "sleep 9"}), timed_out, turn_id="t2"
    )


@pytest.mark.asyncio
async def test_the_reminder_follows_the_output_the_model_would_have_read(
    tmp_path: Path,
) -> None:
    timed_out = RustToolSuccessResult(
        structured_content={"stdout": "started", "returncode": 1, "timed_out": True}
    )
    failure = RustToolFailureResult(
        structured_content={"stdout": "step 1"},
        error=RustProtocolError(
            code="timeout", message="Command timed out", retryable=False
        ),
    )
    shown = {}
    for turn, result in (("t1", timed_out), ("t2", failure)):
        nudge = _Nudge(tmp_path)
        await nudge(_bash(_FAILING), result, turn_id=turn)
        output, reminder = await nudge(_bash(_FAILING), result, turn_id=turn)
        assert reminder == ADVISOR_NUDGE
        shown[turn] = json.loads(output)

    # As harness/core/src/core/tools/result.rs renders a result with no content.
    assert shown["t1"] == timed_out.structured_content
    assert shown["t2"] == {
        "result": {
            "type": "error",
            "error": {
                "name": "timeout",
                "message": "Command timed out",
                "details": None,
            },
            "output": {"stdout": "step 1"},
        }
    }


@pytest.mark.asyncio
async def test_a_changed_output_is_progress_not_a_repeat(tmp_path: Path) -> None:
    nudge = _Nudge(tmp_path)
    # The script was fixed between the runs; the command text was not.
    first = await nudge(_bash(_FAILING), _ran(1, "JSONDecodeError at line 2744"))
    second = await nudge(_bash(_FAILING), _ran(1, "no object found for ['en']"))
    third = await nudge(_bash(_FAILING), _ran(1, "no object found for ['en']"))

    assert ADVISOR_NUDGE not in first + second
    assert third[-1] == ADVISOR_NUDGE


@pytest.mark.asyncio
async def test_only_digits_changed_still_counts(tmp_path: Path) -> None:
    nudge = _Nudge(tmp_path)

    await nudge(_bash(_FAILING), _ran(1, "1 failed in 0.12s at 10:31:23"))
    again = await nudge(_bash(_FAILING), _ran(1, "1 failed in 0.31s at 10:36:17"))

    assert again[-1] == ADVISOR_NUDGE


@pytest.mark.asyncio
async def test_no_reminder_without_an_advisor_or_after_consulting(
    tmp_path: Path,
) -> None:
    off = _Nudge(tmp_path, advisor=False)
    for _ in range(3):
        assert ADVISOR_NUDGE not in await off(_bash(_FAILING), _ran(2))

    # A subagent never registers, so its session id is unknown to the hook.
    nudge = _Nudge(tmp_path)
    for _ in range(3):
        assert ADVISOR_NUDGE not in await nudge(
            _bash(_FAILING), _ran(2), session_id="child-1"
        )

    consult = RustHookToolCall(
        action_id="action-3",
        call_id="call-3",
        call=RustProvidedToolCall(
            group_name="vibe", tool_name="consult_advisor", arguments={"question": "q"}
        ),
    )
    await nudge(consult, RustToolSuccessResult(content=[]))
    for _ in range(3):
        assert ADVISOR_NUDGE not in await nudge(_bash(_FAILING), _ran(2))

    # Turned on mid-session: the hook reads the setting per call.
    off.advisor = True
    assert ADVISOR_NUDGE not in await off(_bash(_FAILING), _ran(2), turn_id="turn-9")
    assert ADVISOR_NUDGE in await off(_bash(_FAILING), _ran(2), turn_id="turn-9")


@pytest.mark.asyncio
async def test_a_status_the_command_echoes_counts(tmp_path: Path) -> None:
    nudge = _Nudge(tmp_path)
    echoed: JsonObject = {"command": 'pytest; echo "exit=$?"'}
    counted: JsonObject = {"command": "wc -l tests.txt"}

    passed = await nudge(_bash(echoed), _printed("1 passed\nexit=0"))
    first = await nudge(_bash(echoed), _printed("1 failed\nexit=1"))
    again = await nudge(_bash(echoed), _printed("1 failed\nexit=1"))
    # Without `$?` in the command, a trailing number is just output.
    numbers = [
        await nudge(_bash(counted), _printed("12"), turn_id="turn-2") for _ in range(2)
    ]

    assert ADVISOR_NUDGE not in passed + first
    assert again[-1] == ADVISOR_NUDGE
    assert all(ADVISOR_NUDGE not in texts for texts in numbers)


@pytest.mark.asyncio
async def test_a_closed_session_leaves_no_turn_state(tmp_path: Path) -> None:
    nudge = _Nudge(tmp_path)
    nudge.sessions["session-2"] = lambda: True

    await nudge(_bash(_FAILING), _ran(1))
    del nudge.sessions[_SESSION]
    await nudge(_bash({"command": "ls"}), _ran(0), session_id="session-2")
    # Had its state survived, this would count as the repeat.
    nudge.sessions[_SESSION] = lambda: True
    reopened = await nudge(_bash(_FAILING), _ran(1))

    assert ADVISOR_NUDGE not in reopened


def test_binding_takes_the_next_free_order() -> None:
    existing = RustHarnessHookBinding(
        id="user:0", point="post_tool_call", order=4, selector=Always()
    )

    merged = merge_advisor_nudge_hook(CompiledHooks(bindings=(existing,)))

    assert [binding.id for binding in merged.bindings] == [
        "user:0",
        ADVISOR_NUDGE_BINDING_ID,
    ]
    assert merged.bindings[-1].order == 5
    assert merged.bindings[-1].point == "post_tool_call"
