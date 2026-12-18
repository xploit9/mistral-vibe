"""Show a consultation between a completed tool and the final answer."""

from __future__ import annotations

from e2e.app_server.events import (
    _added,
    _entry,
    assistant_msg,
    bash,
    turn_completed,
    turn_started,
    user_msg,
)
from e2e.app_server.scenario import Timeline

_PROMPT = "Check when the new cache value becomes visible."
_TOOL = "vibe.consult_advisor"
_ANSWER = "Write a new value and check the next read."

timeline: Timeline = [
    f"{_PROMPT}\r",
    turn_started(),
    user_msg(_PROMPT),
    bash("cat cache.txt", "Cached value remains stale after acknowledgement."),
    _added(
        _entry(
            "effect",
            title=_TOOL,
            detail={"kind": "tool", "toolName": _TOOL, "display": {"summary": _TOOL}},
            state={
                "status": "completed",
                "outputText": "Assert the exact value immediately after the write.",
                "display": {"success": True, "message": _TOOL},
            },
        )
    ),
    assistant_msg(_ANSWER),
    turn_completed(),
    "\x0f",
]

screen_contains = ("cat cache.txt", _TOOL, _ANSWER)
