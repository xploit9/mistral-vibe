"""Builtin post-tool hook that asks the main agent to consult the advisor when a check keeps failing.

The advisor runs only during difficult work, when the main model calls
``consult_advisor``. Smaller models seldom decide to, so this hook gives the
decision a concrete trigger: the first time a tool call fails again in a turn
with the same input and the same output, digits aside, it appends one reminder
to that result. A rerun whose output changed is progress, not a repeat. A failure
is a failed tool result, or a command whose ``returncode`` is not zero or that
timed out. A command that reports ``$?`` itself (``pytest; echo "exit=$?"``)
exits 0, so its last output line's number is taken as its status.

It stays quiet in a session that has no advisor now, in subagents (they never
register), after the model consulted the advisor in the turn, and after one
reminder per turn. Like the AGENTS.md hook, the handler is Host-global and every
session's Core binds it; ``AdvisorSessions`` tells it which main sessions have an
advisor, read at each call so an ``/advisor`` change applies at once.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
import json
import re

from mistralai_vibe_local_harness.protocol import (
    RustAlwaysHookSelector,
    RustContentBlock,
    RustExternalToolCall,
    RustHarnessHookBinding,
    RustPostToolCallHookInput,
    RustPostToolCallHookResult,
    RustPostToolCallOutput,
    RustProvidedToolCall,
    RustTextContentBlock,
    RustToolFailureResult,
    RustToolResult,
)
from mistralai_vibe_local_harness.vibe import (
    CompiledHooks,
    HookContext,
    PostToolCallHookHandler,
)
from vibe.app_server._advisor import ADVISOR_TOOL_NAME
from vibe.utils import VIBE_WARNING_TAG

ADVISOR_NUDGE_BINDING_ID = "builtin:advisor_nudge"
ADVISOR_NUDGE = (
    f"<{VIBE_WARNING_TAG}>\nThis failed again the same way. Before another "
    f"attempt, call `{ADVISOR_TOOL_NAME}` with the question you are stuck on; it reads "
    f"this conversation. Then continue with your own verification.\n</{VIBE_WARNING_TAG}>"
)

# The number ending a line, as `echo "exit=$?"` prints it.
_ECHOED_STATUS = re.compile(r"(-?\d+)\s*$")
# Timings, timestamps and process ids differ between two runs of the same failure.
_DIGITS = re.compile(r"\d+")

# Whether each open main session has an advisor now, by session id.
type AdvisorSessions = dict[str, Callable[[], bool]]


@dataclass
class _Turn:
    turn_id: str | None
    failed: set[int] = field(default_factory=set)
    done: bool = False


def _passthrough(tool_result: RustToolResult) -> RustPostToolCallHookResult:
    return RustPostToolCallHookResult(
        output=RustPostToolCallOutput(tool_result=tool_result)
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


def advisor_nudge_hook(sessions: AdvisorSessions) -> PostToolCallHookHandler:
    """The post-tool hook body; ``turns`` keeps each session's current turn only."""
    turns: dict[str, _Turn] = {}

    async def handler(
        hook_input: RustPostToolCallHookInput, context: HookContext
    ) -> RustPostToolCallHookResult:
        result = hook_input.tool_result
        advisor_on = sessions.get(context.session_id)
        if advisor_on is None or not advisor_on():
            return _passthrough(result)
        turn = turns.get(context.session_id)
        if turn is None or turn.turn_id != context.turn_id:
            for closed in turns.keys() - sessions.keys():
                del turns[closed]  # Closed sessions never call again.
            turn = turns[context.session_id] = _Turn(context.turn_id)
        call = hook_input.tool_call.call
        if (
            isinstance(call, RustProvidedToolCall)
            and call.tool_name == ADVISOR_TOOL_NAME
        ):
            turn.done = True
        if turn.done or not _failed(call, result):
            return _passthrough(result)
        shown = _shown(result)
        output = "".join(
            block.text for block in shown if isinstance(block, RustTextContentBlock)
        )
        # Hashed: a turn may fail many times with long output.
        repeat = hash((_signature(call), _DIGITS.sub("#", output)))
        if repeat not in turn.failed:
            turn.failed.add(repeat)
            return _passthrough(result)
        turn.done = True
        # shortcut: Core's large-output check counts this output twice (here and in
        # structured_content), so a 5k-10k token result is saved to a file sooner; fine once per turn.
        content = [*shown, RustTextContentBlock(text=ADVISOR_NUDGE)]
        return RustPostToolCallHookResult(
            output=RustPostToolCallOutput(
                tool_result=result.model_copy(update={"content": content})
            )
        )

    return handler


def merge_advisor_nudge_hook(hooks: CompiledHooks) -> CompiledHooks:
    """Bind the nudge after the last existing binding; orders must stay unique."""
    binding = RustHarnessHookBinding(
        id=ADVISOR_NUDGE_BINDING_ID,
        point="post_tool_call",
        order=max((binding.order for binding in hooks.bindings), default=-1) + 1,
        selector=RustAlwaysHookSelector(),
    )
    return replace(hooks, bindings=(*hooks.bindings, binding))


__all__ = [
    "ADVISOR_NUDGE",
    "ADVISOR_NUDGE_BINDING_ID",
    "AdvisorSessions",
    "advisor_nudge_hook",
    "merge_advisor_nudge_hook",
]
