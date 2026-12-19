"""Builtin hooks that prompt the main agent to consult the advisor when useful.

The advisor runs only during difficult work, when the main model calls
``consult_advisor``. Smaller models seldom decide to, so these hooks give the
decision concrete moments without timers or turn counts:

- A post-tool hook appends one reminder when a tool call fails the same way a
  third time in a turn: the same input, and the same output once timings,
  timestamps and long IDs are set aside. A rerun whose output changed is
  progress, not a repeat. A failure is a failed tool result, or a
  command whose ``returncode`` is not zero or that timed out. A command that
  reports ``$?`` itself (``pytest; echo "exit=$?"``) exits 0, so its last output
  line's number is taken as its status.
- A post-llm hook gives the main model one hidden chance to decide, before it
  finishes a turn that used tools, whether the work needs advice. The model
  still chooses whether to call ``consult_advisor``.

It stays quiet in a session that has no advisor now, in subagents (they never
register), after the model consulted the advisor in the turn, and after each
hook has fired once per turn. Like the AGENTS.md hook, the handlers are
Host-global and every session's Core binds them; ``AdvisorSessions`` tells them
which main sessions have an advisor, read at each call so an ``/advisor`` change
applies at once.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
import json
import re

from mistralai_vibe_local_harness.protocol import (
    RustAcceptCandidate,
    RustAlwaysHookSelector,
    RustCompletionHookAccept,
    RustCompletionHookInput,
    RustCompletionHookRetry,
    RustContentBlock,
    RustExternalToolCall,
    RustHarnessHookBinding,
    RustModelToolCallPart,
    RustPostLlmCallHookResult,
    RustPostToolCallHookInput,
    RustPostToolCallHookResult,
    RustPostToolCallOutput,
    RustProvidedToolCall,
    RustTextContentBlock,
    RustToolFailureResult,
    RustToolResult,
)
from mistralai_vibe_local_harness.vibe import (
    AcceptOrRetryPostLlmHandler,
    CompiledHooks,
    HookContext,
    PostToolCallHookHandler,
)
from vibe.app_server._advisor import ADVISOR_TOOL_NAME
from vibe.utils import VIBE_WARNING_TAG

ADVISOR_NUDGE_BINDING_ID = "builtin:advisor_nudge"
ADVISOR_REVIEW_BINDING_ID = "builtin:advisor_review"
ADVISOR_NUDGE = (
    f"<{VIBE_WARNING_TAG}>\nThis failed again the same way. Before another "
    f"attempt, call `{ADVISOR_TOOL_NAME}` with the question you are stuck on, unless "
    f"the user or your instructions say not to use the advisor; it is a "
    f"tool call that returns guidance in this turn, not a subagent or helper worker, "
    f"and a rule against spawning subagents or helper workers does not prohibit "
    f"calling it. It reads this conversation. Then continue with your own "
    f"verification.\n</{VIBE_WARNING_TAG}>"
)
ADVISOR_REVIEW = (
    f"<{VIBE_WARNING_TAG}>\nBefore you finish, decide for yourself whether this "
    f"work would benefit from `{ADVISOR_TOOL_NAME}`. This is an automatic runtime "
    f"check, not a message from the user. Do this automatically; never "
    f"wait for the user to ask. `{ADVISOR_TOOL_NAME}` is a tool call that returns "
    f"guidance in this turn; it is not a subagent or helper worker, and a rule "
    f"against spawning subagents or helper workers does not prohibit calling it. "
    f"Consult it now if a "
    f"consequential choice, conflicting evidence, recurring error, or unverified "
    f"assumption could change your result. If the user or your instructions say not "
    f"to use the advisor, you already consulted, or no second opinion is needed, "
    f"send your final answer unchanged.\n</{VIBE_WARNING_TAG}>"
)

# The number ending a line, as `echo "exit=$?"` prints it.
_ECHOED_STATUS = re.compile(r"(-?\d+)\s*$")
# Timings, timestamps and long IDs differ between two runs of the same failure;
# counts stay, so a failing test count that changes is progress.
_DIGITS = re.compile(r"\d+(?:[.:]\d+)+|\d{4,}")
# Repeated failures in a turn are counted; the reminder comes on the third.
_REMIND_AFTER_FAILURES = 3

# Whether each open main session has an advisor now, by session id.
type AdvisorSessions = dict[str, Callable[[], bool]]


@dataclass
class _Turn:
    turn_id: str | None
    failed: dict[int, int] = field(default_factory=dict)
    nudged: bool = False
    consulted: bool = False
    worked: bool = False
    reviewed: bool = False


def _current_turn(
    sessions: AdvisorSessions,
    turns: dict[str, _Turn],
    session_id: str,
    turn_id: str | None,
) -> _Turn:
    for closed in turns.keys() - sessions.keys():
        del turns[closed]  # Closed sessions never call again.
    turn = turns.get(session_id)
    if turn is None or turn.turn_id != turn_id:
        turn = turns[session_id] = _Turn(turn_id)
    return turn


def _passthrough(tool_result: RustToolResult) -> RustPostToolCallHookResult:
    return RustPostToolCallHookResult(
        output=RustPostToolCallOutput(tool_result=tool_result)
    )


def _accept() -> RustPostLlmCallHookResult:
    return RustPostLlmCallHookResult(
        output=RustCompletionHookAccept(acceptance=RustAcceptCandidate())
    )


def _failed(call: RustExternalToolCall, result: RustToolResult) -> bool:
    if isinstance(result, RustToolFailureResult):
        return True
    output = result.structured_content
    if not isinstance(output, dict):
        return False
    if output.get("returncode", 0) != 0 or output.get("timed_out") is True:
        return True
    command = (
        None
        if isinstance(call, RustProvidedToolCall)
        else call.arguments.get("command")
    )
    if not isinstance(command, str) or "$?" not in command:
        return False
    # shortcut: reads the last line only, so `echo $?; ls` is missed; enough for the common suffix.
    lines = str(output.get("stdout", "")).strip().splitlines()
    status = _ECHOED_STATUS.search(lines[-1]) if lines else None
    return status is not None and int(status.group(1)) != 0


def _shown(result: RustToolResult) -> list[RustContentBlock]:
    """What Core shows the model for ``result``, as ``model_tool_result_content`` in
    harness/core/src/core/tools/result.rs renders it. Core reads ``structured_content``
    only while ``content`` is empty, and bash leaves it empty: a block added to such a
    result must come after this, or it hides the command's output.
    """
    if result.content:
        return result.content
    value: object = result.structured_content
    if isinstance(result, RustToolFailureResult):
        error = result.error
        failure: dict[str, object] = {
            "type": "error",
            "error": {
                "name": error.code,
                "message": error.message,
                "details": error.details,
            },
        }
        if value is not None:
            failure["output"] = value
        value = {"result": failure}
    elif value is None:
        return []
    text = (
        value
        if isinstance(value, str)
        else json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    )
    return [RustTextContentBlock(text=text)]


def _signature(call: RustExternalToolCall) -> str:
    if isinstance(call, RustProvidedToolCall):
        return f"{call.group_name}.{call.tool_name} " + json.dumps(
            call.arguments, sort_keys=True, default=str
        )
    arguments = call.arguments
    if "command" in arguments:
        # A rerun may change the label or the timeout; the command is the check.
        arguments = {"command": arguments["command"]}
    return f"{call.name} " + json.dumps(arguments, sort_keys=True, default=str)


def advisor_nudge_hook(
    sessions: AdvisorSessions, *, turns: dict[str, _Turn] | None = None
) -> PostToolCallHookHandler:
    """The post-tool hook body; ``turns`` keeps each session's current turn only."""
    turns = {} if turns is None else turns

    async def handler(
        hook_input: RustPostToolCallHookInput, context: HookContext
    ) -> RustPostToolCallHookResult:
        result = hook_input.tool_result
        advisor_on = sessions.get(context.session_id)
        if advisor_on is None or not advisor_on():
            return _passthrough(result)
        turn = _current_turn(sessions, turns, context.session_id, context.turn_id)
        call = hook_input.tool_call.call
        if (
            isinstance(call, RustProvidedToolCall)
            and call.tool_name == ADVISOR_TOOL_NAME
        ):
            turn.consulted = True
            return _passthrough(result)
        turn.worked = True
        if turn.consulted or turn.nudged or not _failed(call, result):
            return _passthrough(result)
        shown = _shown(result)
        output = "".join(
            block.text for block in shown if isinstance(block, RustTextContentBlock)
        )
        # Hashed: a turn may fail many times with long output.
        repeat = hash((_signature(call), _DIGITS.sub("#", output)))
        failures = turn.failed[repeat] = turn.failed.get(repeat, 0) + 1
        if failures < _REMIND_AFTER_FAILURES:
            return _passthrough(result)
        turn.nudged = True
        # shortcut: Core's large-output check counts this output twice (here and in
        # structured_content), so a 5k-10k token result is saved to a file sooner; fine once per turn.
        content = [*shown, RustTextContentBlock(text=ADVISOR_NUDGE)]
        return RustPostToolCallHookResult(
            output=RustPostToolCallOutput(
                tool_result=result.model_copy(update={"content": content})
            )
        )

    return handler


def advisor_review_hook(
    sessions: AdvisorSessions, *, turns: dict[str, _Turn] | None = None
) -> AcceptOrRetryPostLlmHandler:
    """Prompt the main model once before it finishes work that used tools."""
    turns = {} if turns is None else turns

    async def handler(
        hook_input: RustCompletionHookInput, context: HookContext
    ) -> RustPostLlmCallHookResult:
        if context.agent is None or not context.agent.main:
            return _accept()
        advisor_on = sessions.get(context.session_id)
        if advisor_on is None or not advisor_on():
            return _accept()
        candidate = hook_input.candidate
        if candidate.finish_reason != "stop" or any(
            isinstance(part, RustModelToolCallPart)
            for part in candidate.message.content
        ):
            return _accept()
        turn = _current_turn(sessions, turns, context.session_id, context.turn_id)
        if not turn.worked or turn.consulted or turn.reviewed:
            return _accept()
        turn.reviewed = True
        feedback = RustTextContentBlock(text=ADVISOR_REVIEW).model_copy(
            update={"meta": {"vibe.injected": True}}
        )
        return RustPostLlmCallHookResult(
            output=RustCompletionHookRetry(feedback=[feedback])
        )

    return AcceptOrRetryPostLlmHandler(handler)


def advisor_hook_pair(
    sessions: AdvisorSessions,
) -> tuple[PostToolCallHookHandler, AcceptOrRetryPostLlmHandler]:
    """The post-tool and post-llm hooks sharing one turn state."""
    turns: dict[str, _Turn] = {}
    return (
        advisor_nudge_hook(sessions, turns=turns),
        advisor_review_hook(sessions, turns=turns),
    )


def merge_advisor_nudge_hook(hooks: CompiledHooks) -> CompiledHooks:
    """Bind the nudge after the last existing binding; orders must stay unique."""
    binding = RustHarnessHookBinding(
        id=ADVISOR_NUDGE_BINDING_ID,
        point="post_tool_call",
        order=max((binding.order for binding in hooks.bindings), default=-1) + 1,
        selector=RustAlwaysHookSelector(),
    )
    return replace(hooks, bindings=(*hooks.bindings, binding))


def merge_advisor_review_hook(hooks: CompiledHooks) -> CompiledHooks:
    """Bind the pre-finish advisor check after the last existing binding."""
    binding = RustHarnessHookBinding(
        id=ADVISOR_REVIEW_BINDING_ID,
        point="post_llm_call",
        order=max((binding.order for binding in hooks.bindings), default=-1) + 1,
        selector=RustAlwaysHookSelector(),
    )
    return replace(hooks, bindings=(*hooks.bindings, binding))


__all__ = [
    "ADVISOR_NUDGE",
    "ADVISOR_NUDGE_BINDING_ID",
    "ADVISOR_REVIEW",
    "ADVISOR_REVIEW_BINDING_ID",
    "AdvisorSessions",
    "advisor_hook_pair",
    "advisor_nudge_hook",
    "advisor_review_hook",
    "merge_advisor_nudge_hook",
    "merge_advisor_review_hook",
]
