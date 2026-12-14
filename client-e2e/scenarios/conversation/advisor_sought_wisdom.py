"""A settled advisor consultation names the advisor, keeps its own row and unfolds to the advice."""

from __future__ import annotations

from e2e.app_server.events import (
    _added,
    _entry,
    assistant_msg,
    read_file,
    turn_completed,
    turn_started,
    user_msg,
)
from e2e.app_server.scenario import Timeline
from scenarios.conversation._advisor import DETAIL, PROMPT

_ADVICE = "Hold the writer before commit, then read from a second connection."
_ANSWER = "Reproduced: the second connection reads the old row."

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
            title=DETAIL["toolName"],
            detail=DETAIL,
            state={
                "status": "completed",
                "output": _ADVICE,
                "outputText": _ADVICE,
                "display": {
                    "success": True,
                    "verb": "Sought",
                    "message": "wisdom from zai-glm-5-3",
                    "warnings": [],
                    "suffix": "",
                },
            },
        )
    ),
    assistant_msg(_ANSWER),
    turn_completed(),
    "\x0f",
]

screen_contains = ("Sought wisdom from zai-glm-5-3", _ADVICE, _ANSWER)
screen_excludes = ("tool",)
