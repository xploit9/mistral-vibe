"""Set the advisor through the picker and direct commands while keeping the active model."""

from __future__ import annotations

import json
from typing import Any

from e2e.app_server.config import FIXTURE_PATH
from e2e.app_server.scenario import Timeline
from scenarios.model._pinned import DEVSTRAL, MEDIUM, pinned_config, pinned_handshake

_RUNTIME = json.loads(FIXTURE_PATH.read_text())["handshake"]["runtime/read"]["runtime"]
_ADVISOR = MEDIUM["alias"]


def _result(alias: str) -> dict[str, Any]:
    config = {**_RUNTIME["config"], **pinned_config(), "advisorModel": alias}
    return {"runtime": {**_RUNTIME, "config": config}}


handshake = {
    **pinned_handshake(),
    "runtime/read": _result(_ADVISOR),
    "config/write": [
        _result(_ADVISOR),
        _result(""),
        _result(DEVSTRAL["alias"]),
        _result(""),
        _result(""),
    ],
}
request_methods = {"config/write", "config/reload"}
timeline: Timeline = [
    "/advisor",
    "\r",
    "\r",  # Enter saves the highlighted advisor without a thinking prompt.
    "/advisor",
    "\r",
    "k",
    "s",  # The leading Off row can apply just to this session.
    f"/advisor {DEVSTRAL['alias']}",
    "\r",
    "/advisor off",
    "\r",
    "/advisor unavailable-model",
    "\r",
    f"/advisor {_ADVISOR}",
    "\r",  # A higher layer keeps the advisor off.
    "/advisor",
    "\r",
]
screen_contains = (
    "Select Advisor Model",
    "› Off",
    "Advisor set to Off for this session.",
    f"Advisor set to {DEVSTRAL['alias']}.",
    "Unknown advisor model unavailable-model",
    f"Requested advisor {_ADVISOR}. Current advisor is Off.",
)
screen_excludes = ("Select Thinking Level", "Failed to apply advisor")
