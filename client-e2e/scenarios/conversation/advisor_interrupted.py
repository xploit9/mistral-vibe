"""An interrupted advisor consultation says it stopped seeking wisdom, not a bare "wisdom"."""

from __future__ import annotations

from e2e.app_server.events import (
    _added,
    _entry,
    _updated,
    read_file,
    turn_interrupted,
    turn_started,
    user_msg,
)
from e2e.app_server.scenario import Timeline
from scenarios.conversation._advisor import DETAIL, PROMPT

# As the app server projects a cancelled consultation the Harness gave no display.
_STOPPED = {
    "status": "cancelled",
    "reason": "Interrupted by the user",
    "display": {"success": False, "message": "Stopped seeking wisdom"},
}

timeline: Timeline = [
    f"{PROMPT}\r",
    turn_started(),
    user_msg(PROMPT),
    read_file("src/cache.py", "x = 1\n", 1),
    _added(
        _entry(
            "effect",
            entry_id="advice-1",
            generation_status="in_progress",
            title=DETAIL["toolName"],
            detail=DETAIL,
            state={"status": "running", "outputText": ""},
        )
    ),
    _updated(
        "advice-1",
        [
            {"op": "replace", "path": "/state", "value": _STOPPED},
            {"op": "replace", "path": "/generationStatus", "value": "completed"},
        ],
    ),
    turn_interrupted(),
    "\x0f",
]

screen_contains = ("Stopped seeking wisdom", "Skipped: Interrupted by the user")
