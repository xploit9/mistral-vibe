"""A running advisor consultation shows its own "Seeking wisdom" row, outside the tool group."""

from __future__ import annotations

from e2e.app_server.events import _added, _entry, read_file, turn_started, user_msg
from e2e.app_server.scenario import Timeline
from scenarios.conversation._advisor import DETAIL, PROMPT

timeline: Timeline = [
    f"{PROMPT}\r",
    turn_started(),
    user_msg(PROMPT),
    read_file("src/cache.py", "x = 1\n", 1),
    read_file("src/store.py", "y = 2\n", 1),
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
]

screen_contains = ("Read 2 files", "Seeking wisdom")
screen_excludes = ("tool",)
