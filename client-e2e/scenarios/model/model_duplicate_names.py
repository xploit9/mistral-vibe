"""Models that share a display name show their aliases in the picker."""

from __future__ import annotations

from typing import Any

from e2e.app_server.scenario import Timeline, take_snapshot


def _model(alias: str, display_name: str) -> dict[str, Any]:
    return {
        "name": alias,
        "alias": alias,
        "thinking": "off",
        "supportsImages": False,
        "displayName": display_name,
    }


_DEFAULT = _model("mistral-medium-3.5", "Mistral Medium 3.5")
_MODELS = [
    _DEFAULT,
    _model("zai-glm-5-3", "GLM 5.3"),
    _model("zai-glm-5-3-flash", "GLM 5.3"),
]


def _config() -> dict[str, Any]:
    return {
        "activeModel": _DEFAULT,
        "activeModelPinned": False,
        "defaultModelAlias": _DEFAULT["alias"],
        "models": _MODELS,
    }


handshake = {
    "config/read": {"config": _config()},
    "runtime/read": {"runtime": {"config": _config()}},
}
timeline: Timeline = ["/model", "\r", take_snapshot()]
screen_contains = ("GLM 5.3 (zai-glm-5-3)", "GLM 5.3 (zai-glm-5-3-flash)")
