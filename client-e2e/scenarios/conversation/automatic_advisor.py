"""Show the completed advisor review under an ordinary work prompt."""

from __future__ import annotations

from e2e.app_server.events import (
    assistant_msg,
    hook_completed,
    hook_run_completed,
    hook_run_started,
    notice,
    turn_completed,
    turn_started,
    user_msg,
)
from e2e.app_server.scenario import Timeline

_PROMPT = "Design a test that reproduces the stale cache read."
_REVIEW = "Mistral Large 4 reviewed this turn."
_ANSWER = "Write a new value and check the next read."

timeline: Timeline = [
    f"{_PROMPT}\r",
    hook_run_started("pre_agent"),
    notice(
        "Hook started",
        {"kind": "hook_started", "hookName": "Advisor", "scope": "pre_agent"},
    ),
    hook_completed(
        hook_name="Advisor", content=_REVIEW, status="ok", scope="pre_agent"
    ),
    hook_run_completed("pre_agent"),
    user_msg(_PROMPT),
    turn_started(),
    assistant_msg(_ANSWER),
    turn_completed(),
]

screen_contains = (f"> {_PROMPT}", f"[Advisor] {_REVIEW}", _ANSWER)
