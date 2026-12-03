"""Show why the advisor was unavailable and keep the main answer visible."""

from __future__ import annotations

from e2e.app_server.events import (
    _added,
    _entry,
    assistant_msg,
    turn_completed,
    turn_started,
    user_msg,
)
from e2e.app_server.scenario import Timeline

_PROMPT = "Find a way to reproduce the stale read."
_TOOL = "vibe.consult_advisor"
_DETAIL = "Advisor unavailable. The provider rate limited the request. Continuing with the task."
_ANSWER = "Hold the writer before commit and observe the concurrent read."

timeline: Timeline = [
    f"{_PROMPT}\r",
    turn_started(),
    user_msg(_PROMPT),
    _added(
        _entry(
            "effect",
            title=_TOOL,
            detail={"kind": "tool", "toolName": _TOOL, "display": {"summary": _TOOL}},
            state={
                "status": "failed",
                "error": {"code": "tool_failed", "message": _DETAIL},
                "display": {"success": False, "message": _DETAIL},
            },
        )
    ),
    assistant_msg(_ANSWER),
    turn_completed(),
    "\x0f",
]

screen_contains = (f"Error: {_DETAIL}", _ANSWER)
