"""A spawn's capacity warning stays visible without expanding the tool group."""

from __future__ import annotations

from e2e.app_server.events import (
    _updated,
    agent_result,
    assistant_msg,
    subagent,
    turn_completed,
    turn_started,
    user_msg,
)
from e2e.app_server.scenario import Timeline

_PROMPT = "Ask a fresh advisor about the cache."
_START = subagent("Review the cache", tool_name="agents.spawn")
_ENTRY = _START["params"]["entry"]
_ENTRY["generationStatus"] = "in_progress"
_ENTRY["state"] = {"status": "running"}

screen_contains = (
    "Started fresh-advisor",
    "Closed first-advisor to make room.",
    "The advisor is ready.",
)

timeline: Timeline = [
    f"{_PROMPT}\r",
    turn_started(),
    user_msg(_PROMPT),
    _START,
    _updated(
        _ENTRY["id"],
        [
            {"op": "replace", "path": "/generationStatus", "value": "completed"},
            {
                "op": "replace",
                "path": "/state",
                "value": {
                    "status": "completed",
                    "display": {
                        "success": True,
                        "message": "Started fresh-advisor",
                        "warnings": ["Closed first-advisor to make room."],
                    },
                },
            },
        ],
    ),
    agent_result("completed", agent_name="fresh-advisor", output="Test stale reads."),
    assistant_msg("The advisor is ready."),
    turn_completed(),
]
