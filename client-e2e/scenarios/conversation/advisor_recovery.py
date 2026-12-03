"""Show why the advisor was unavailable and keep the main answer visible."""

from __future__ import annotations

from e2e.app_server.events import (
    assistant_msg,
    hook_completed,
    hook_run_completed,
    hook_run_started,
    turn_completed,
    turn_started,
    user_msg,
)
from e2e.app_server.scenario import Timeline

_PROMPT = "Find a way to reproduce the stale read."
_DETAIL = "Advisor unavailable. The provider rate limited the request. Continuing with the task."
_ANSWER = "Hold the writer before commit and observe the concurrent read."

timeline: Timeline = [
    f"{_PROMPT}\r",
    hook_run_started("pre_agent"),
    hook_completed(
        hook_name="Advisor", content=_DETAIL, status="warning", scope="pre_agent"
    ),
    hook_run_completed("pre_agent"),
    user_msg(_PROMPT),
    turn_started(),
    assistant_msg(_ANSWER),
    turn_completed(),
]

screen_contains = ("The provider rate limited the request.", _ANSWER)
