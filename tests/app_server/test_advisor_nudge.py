from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("mistralai_vibe_local_harness.vibe")

from mistralai_vibe_local_harness.protocol import (
    JsonObject,
    RustAcceptCandidate,
    RustAlwaysHookSelector as Always,
    RustCandidateMessage,
    RustCompletionCandidate,
    RustCompletionHookAccept,
    RustCompletionHookInput,
    RustCompletionHookRetry,
    RustHarnessHookBinding,
    RustHookPoint,
    RustHookToolCall,
    RustJsonToolArguments,
    RustModelToolCallPart,
    RustPostToolCallHookInput,
    RustProtocolError,
    RustProvidedToolCall,
    RustRuntimeBuiltinToolCall,
    RustTextContentBlock,
    RustToolFailureResult,
    RustToolSuccessResult,
)
from mistralai_vibe_local_harness.vibe import (
    AcceptOrRetryPostLlmHandler,
    CompiledHooks,
    HookAgentIdentity,
    HookContext,
    LocalRuntimeAdapterConfig,
    PostToolCallHookHandler,
)
from vibe.app_server._advisor_nudge import (
    ADVISOR_NUDGE,
    ADVISOR_NUDGE_BINDING_ID,
    ADVISOR_REVIEW,
    ADVISOR_REVIEW_BINDING_ID,
    AdvisorSessions,
    _bind_after_last,
    advisor_hook_pair,
    advisor_nudge_hook,
)

_SESSION = "session-1"
_FAILING: JsonObject = {
    "command": "pytest tests/test_cache.py",
    "description": "Run tests",
}


def _context(
    tmp_path: Path,
    turn_id: str = "turn-1",
    session_id: str = _SESSION,
    *,
    agent: HookAgentIdentity | None = None,
) -> HookContext:
    return HookContext(
        config=LocalRuntimeAdapterConfig.at(cwd=tmp_path, roots=(tmp_path,)),
        messages=(),
        session_id=session_id,
        turn_id=turn_id,
        agent=agent,
    )


_MAIN = HookAgentIdentity(name="main", main=True)


def _final() -> RustCompletionHookInput:
    return RustCompletionHookInput(
        candidate=RustCompletionCandidate(
            message=RustCandidateMessage(content=[RustTextContentBlock(text="Done.")]),
            finish_reason="stop",
            usage=None,
        )
    )


async def _review(
    handler: AcceptOrRetryPostLlmHandler,
    completion: RustCompletionHookInput,
    tmp_path: Path,
    *,
    agent: HookAgentIdentity | None = _MAIN,
    session_id: str = _SESSION,
    turn_id: str = "turn-1",
) -> RustCompletionHookAccept | RustCompletionHookRetry:
    result = await handler(
        completion, _context(tmp_path, turn_id, session_id, agent=agent)
    )
    assert isinstance(
        result.output, (RustCompletionHookAccept, RustCompletionHookRetry)
    )
    return result.output


async def _run_tool(
    handler: PostToolCallHookHandler,
    call: RustHookToolCall,
    result: RustToolSuccessResult | RustToolFailureResult,
    tmp_path: Path,
    *,
    session_id: str = _SESSION,
    turn_id: str = "turn-1",
) -> list[str]:
    hook_input = RustPostToolCallHookInput(tool_call=call, tool_result=result)
    out = await handler(hook_input, _context(tmp_path, turn_id, session_id))
    return _texts(out.output.tool_result)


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
        *,
        session_id: str = _SESSION,
        turn_id: str = "turn-1",
    ) -> list[str]:
        hook_input = RustPostToolCallHookInput(tool_call=call, tool_result=result)
        out = await self.handler(
            hook_input, _context(self.tmp_path, turn_id, session_id)
        )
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
    fourth = await nudge(_bash(_FAILING), _ran(1))
    next_turn = await nudge(_bash(_FAILING), _ran(1), turn_id="turn-2")

    assert ADVISOR_NUDGE not in first + passing + again
    assert [json.loads(third[0]), third[1]] == [
        {"stdout": "", "stderr": "", "returncode": 1},
        ADVISOR_NUDGE,
    ]
    assert ADVISOR_NUDGE not in fourth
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
    assert ADVISOR_NUDGE not in await nudge(edit, failure)
    assert ADVISOR_NUDGE in await nudge(edit, failure)
    assert ADVISOR_NUDGE not in await nudge(
        _bash({"command": "sleep 9"}), timed_out, turn_id="t2"
    )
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
    fourth = await nudge(_bash(_FAILING), _ran(1, "no object found for ['en']"))

    assert ADVISOR_NUDGE not in first + second + third
    assert fourth[-1] == ADVISOR_NUDGE


@pytest.mark.asyncio
async def test_only_digits_changed_still_counts(tmp_path: Path) -> None:
    nudge = _Nudge(tmp_path)

    first = await nudge(
        _bash(_FAILING), _ran(1, "1 failed in 0.12s at 10:31:23 pid 482913")
    )
    second = await nudge(
        _bash(_FAILING), _ran(1, "1 failed in 0.31s at 10:36:17 pid 482999")
    )
    third = await nudge(
        _bash(_FAILING), _ran(1, "1 failed in 0.45s at 10:39:02 pid 483117")
    )

    assert ADVISOR_NUDGE not in first + second
    assert third[-1] == ADVISOR_NUDGE


@pytest.mark.asyncio
async def test_millisecond_timings_do_not_hide_an_identical_failure(
    tmp_path: Path,
) -> None:
    nudge = _Nudge(tmp_path)

    first = await nudge(
        _bash(_FAILING), _ran(1, "transform 98ms, setup 0ms, collect 210ms")
    )
    second = await nudge(
        _bash(_FAILING), _ran(1, "transform 101ms, setup 1ms, collect 205ms")
    )
    third = await nudge(
        _bash(_FAILING), _ran(1, "transform 104ms, setup 2ms, collect 207ms")
    )

    assert ADVISOR_NUDGE not in first + second
    assert third[-1] == ADVISOR_NUDGE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_output", "second_output", "third_output"),
    [
        pytest.param("[0.12,0.34]", "[0.15,0.39]", "[0.11,0.37]", id="list"),
        pytest.param("10:31:23,481", "10:31:24,002", "10:31:25,123", id="timestamp"),
        pytest.param("98ms", "120ms", "135ms", id="milliseconds"),
        pytest.param("1,234ms", "2,034ms", "1,087ms", id="grouped-ms"),
    ],
)
async def test_changing_timings_and_compact_number_lists_do_not_hide_a_repeat(
    tmp_path: Path, first_output: str, second_output: str, third_output: str
) -> None:
    nudge = _Nudge(tmp_path)

    first = await nudge(_bash(_FAILING), _ran(1, first_output))
    second = await nudge(_bash(_FAILING), _ran(1, second_output))
    third = await nudge(_bash(_FAILING), _ran(1, third_output))

    assert ADVISOR_NUDGE not in first + second
    assert third[-1] == ADVISOR_NUDGE


@pytest.mark.asyncio
async def test_a_changed_fractional_count_is_progress_not_a_repeat(
    tmp_path: Path,
) -> None:
    nudge = _Nudge(tmp_path)

    first = await nudge(_bash(_FAILING), _ran(1, "3.5,5 failed"))
    second = await nudge(_bash(_FAILING), _ran(1, "3.5,5 failed"))
    third = await nudge(_bash(_FAILING), _ran(1, "3.5,6 failed"))

    assert ADVISOR_NUDGE not in first + second + third


@pytest.mark.asyncio
async def test_a_changed_failure_count_is_progress_not_a_repeat(tmp_path: Path) -> None:
    nudge = _Nudge(tmp_path)

    first = await nudge(_bash(_FAILING), _ran(1, "5 failed, 20 passed in 0.12s"))
    second = await nudge(_bash(_FAILING), _ran(1, "3 failed, 22 passed in 0.31s"))
    third = await nudge(_bash(_FAILING), _ran(1, "1 failed, 24 passed in 0.45s"))

    assert ADVISOR_NUDGE not in first + second + third


@pytest.mark.asyncio
async def test_an_identical_failure_reminds_on_the_third_time(tmp_path: Path) -> None:
    nudge = _Nudge(tmp_path)

    first = await nudge(_bash(_FAILING), _ran(1, "1 failed"))
    second = await nudge(_bash(_FAILING), _ran(1, "1 failed"))
    third = await nudge(_bash(_FAILING), _ran(1, "1 failed"))

    assert ADVISOR_NUDGE not in first + second
    assert third[-1] == ADVISOR_NUDGE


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
    assert ADVISOR_NUDGE not in await off(_bash(_FAILING), _ran(2), turn_id="turn-9")
    assert ADVISOR_NUDGE in await off(_bash(_FAILING), _ran(2), turn_id="turn-9")


@pytest.mark.asyncio
async def test_a_status_the_command_echoes_counts(tmp_path: Path) -> None:
    nudge = _Nudge(tmp_path)
    echoed: JsonObject = {"command": 'pytest; echo "exit=$?"'}
    counted: JsonObject = {"command": "wc -l tests.txt"}

    passed = await nudge(_bash(echoed), _printed("1 passed\nexit=0"))
    first = await nudge(_bash(echoed), _printed("1 failed\nexit=1"))
    second = await nudge(_bash(echoed), _printed("1 failed\nexit=1"))
    third = await nudge(_bash(echoed), _printed("1 failed\nexit=1"))
    # Without `$?` in the command, a trailing number is just output.
    numbers = [
        await nudge(_bash(counted), _printed("12"), turn_id="turn-2") for _ in range(3)
    ]

    assert ADVISOR_NUDGE not in passed + first + second
    assert third[-1] == ADVISOR_NUDGE
    assert all(ADVISOR_NUDGE not in texts for texts in numbers)


@pytest.mark.asyncio
async def test_a_closed_session_leaves_no_turn_state(tmp_path: Path) -> None:
    nudge = _Nudge(tmp_path)
    nudge.sessions["session-2"] = lambda: True

    await nudge(_bash(_FAILING), _ran(1))
    await nudge(_bash(_FAILING), _ran(1))
    del nudge.sessions[_SESSION]
    await nudge(_bash({"command": "ls"}), _ran(0), session_id="session-2")
    # Had its state survived, this would count as the third failure.
    nudge.sessions[_SESSION] = lambda: True
    reopened = await nudge(_bash(_FAILING), _ran(1))

    assert ADVISOR_NUDGE not in reopened


@pytest.mark.parametrize(
    ("binding_id", "point"),
    [
        (ADVISOR_NUDGE_BINDING_ID, "post_tool_call"),
        (ADVISOR_REVIEW_BINDING_ID, "post_llm_call"),
    ],
)
def test_bindings_take_the_next_free_order(
    binding_id: str, point: RustHookPoint
) -> None:
    existing = RustHarnessHookBinding(
        id="user:0", point="post_tool_call", order=4, selector=Always()
    )

    merged = _bind_after_last(CompiledHooks(bindings=(existing,)), binding_id, point)

    assert [binding.id for binding in merged.bindings] == ["user:0", binding_id]
    assert merged.bindings[-1].order == 5
    assert merged.bindings[-1].point == point


@pytest.mark.asyncio
async def test_the_finish_check_asks_the_main_model_once_after_tool_work(
    tmp_path: Path,
) -> None:
    sessions: AdvisorSessions = {_SESSION: lambda: True}
    nudge, review = advisor_hook_pair(sessions)

    untouched = await _review(review, _final(), tmp_path)
    assert isinstance(untouched, RustCompletionHookAccept)

    await _run_tool(nudge, _bash({"command": "ls"}), _ran(0), tmp_path)
    retried = await _review(review, _final(), tmp_path)
    assert isinstance(retried, RustCompletionHookRetry)
    [feedback] = retried.feedback
    assert isinstance(feedback, RustTextContentBlock)
    assert feedback.text == ADVISOR_REVIEW
    assert feedback.meta == {"vibe.injected": True}
    assert "never wait for the user to ask" in feedback.text
    assert "not a subagent or helper worker" in feedback.text
    assert "does not prohibit calling it" in feedback.text

    accepted = await _review(review, _final(), tmp_path)
    assert isinstance(accepted, RustCompletionHookAccept)
    assert isinstance(accepted.acceptance, RustAcceptCandidate)

    # A new turn starts fresh: no work yet, no check; work brings it back.
    assert isinstance(
        await _review(review, _final(), tmp_path, turn_id="turn-2"),
        RustCompletionHookAccept,
    )
    await _run_tool(
        nudge, _bash({"command": "ls"}), _ran(0), tmp_path, turn_id="turn-2"
    )
    assert isinstance(
        await _review(review, _final(), tmp_path, turn_id="turn-2"),
        RustCompletionHookRetry,
    )


@pytest.mark.asyncio
async def test_the_finish_check_skips_off_subagents_consulted_and_tool_calls(
    tmp_path: Path,
) -> None:
    off_nudge, off_review = advisor_hook_pair({_SESSION: lambda: False})
    await _run_tool(off_nudge, _bash({"command": "ls"}), _ran(0), tmp_path)
    assert isinstance(
        await _review(off_review, _final(), tmp_path), RustCompletionHookAccept
    )

    nudge, review = advisor_hook_pair({_SESSION: lambda: True})
    await _run_tool(nudge, _bash({"command": "ls"}), _ran(0), tmp_path)
    assert isinstance(
        await _review(
            review,
            _final(),
            tmp_path,
            agent=HookAgentIdentity(name="child", main=False),
        ),
        RustCompletionHookAccept,
    )

    tool_call = RustCompletionHookInput(
        candidate=RustCompletionCandidate(
            message=RustCandidateMessage(
                content=[
                    RustModelToolCallPart(
                        id="call-2",
                        name="file_system.bash",
                        arguments=RustJsonToolArguments(
                            raw='{"command":"ls"}', value={"command": "ls"}
                        ),
                    )
                ]
            ),
            finish_reason="tool_call",
            usage=None,
        )
    )
    assert isinstance(
        await _review(review, tool_call, tmp_path), RustCompletionHookAccept
    )

    consult = RustHookToolCall(
        action_id="action-4",
        call_id="call-4",
        call=RustProvidedToolCall(
            group_name="vibe", tool_name="consult_advisor", arguments={}
        ),
    )
    await _run_tool(nudge, consult, RustToolSuccessResult(content=[]), tmp_path)
    assert isinstance(
        await _review(review, _final(), tmp_path), RustCompletionHookAccept
    )


def test_advisor_hooks_exempt_the_builtin_tool_from_helper_worker_rules() -> None:
    for text in (ADVISOR_NUDGE, ADVISOR_REVIEW):
        assert "not a subagent or helper worker" in text
        assert "does not prohibit calling it" in text


def test_advisor_hooks_defer_to_instructions_against_the_advisor() -> None:
    # A brief saying "Do not call the advisor" must win over the hidden prompts.
    for text in (ADVISOR_NUDGE, ADVISOR_REVIEW):
        assert "the user or your instructions say not to use the advisor" in text
    assert "not a message from the user" in ADVISOR_REVIEW
