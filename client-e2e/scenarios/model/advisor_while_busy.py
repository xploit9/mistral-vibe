"""The border leaves the advisor out; `/advisor` typed during a turn waits behind it, like every idle-only command."""

from __future__ import annotations

import json
from typing import Any

from e2e.app_server.config import FIXTURE_PATH
from e2e.app_server.events import assistant_msg, turn_started, user_msg
from e2e.app_server.scenario import Timeline
from scenarios.model._pinned import MEDIUM, pinned_config, pinned_handshake

_RUNTIME = json.loads(FIXTURE_PATH.read_text())["handshake"]["runtime/read"]["runtime"]
_ADVISOR = MEDIUM["alias"]


def _result(alias: str) -> dict[str, Any]:
    config = {**_RUNTIME["config"], **pinned_config(), "advisorModel": alias}
    return {"runtime": {**_RUNTIME, "config": config}}


handshake = {**pinned_handshake(), "runtime/read": _result(_ADVISOR)}
timeline: Timeline = [
    "first\r",
    turn_started(),
    user_msg("first"),
    assistant_msg("Working on it."),
    {"release": 4},
    "/advisor",
    "\r",
]
screen_contains = ("» Waiting — /advisor runs after this turn",)
screen_excludes = ("Select Advisor Model", "cannot be queued", f"advisor {_ADVISOR}")
