from __future__ import annotations

import logging
from typing import Any

import pytest

from vibe.app_server._advisor import (
    AdvisorConsultArgs,
    AdvisorUnavailableError,
    advisor_model_alias,
    advisor_profile,
    consult_mid_turn,
    validate_advisor_selection,
)
from vibe.app_server._projection import project_config_view
from vibe.core.config import VibeConfigSchema

_LARGE_4 = "mistral-large-4-0"
_MAIN = "mistral-medium-3.5"


def test_advisor_selection_is_independent_of_active_model() -> None:
    config = VibeConfigSchema(active_model=_MAIN, advisor_model=_LARGE_4)
    assert advisor_model_alias(config) == _LARGE_4
    view = project_config_view(config)
    assert view.advisor_model == _LARGE_4
    assert view.active_model.alias == _MAIN
    profile = advisor_profile(config)
    assert profile is not None
    assert profile.name == "vibe-advisor"
    assert profile.overrides == {
        "active_model": _LARGE_4,
        "disabled_tools": ["*"],
        "disabled_skills": ["*"],
    }
    assert project_config_view(VibeConfigSchema()).advisor_model == ""


@pytest.mark.parametrize(
    "config_input",
    [
        {"advisor_model": "unknown"},
        {"advisor_model": _LARGE_4, "enable_subagents": False},
        {"advisor_model": _LARGE_4, "allowed_models": ["mistral-vibe-cli-latest"]},
    ],
)
def test_ineligible_advisor_declines_without_affecting_the_main_route(
    config_input: dict[str, Any],
) -> None:
    config = VibeConfigSchema.model_validate({"active_model": _MAIN, **config_input})
    assert advisor_profile(config) is None
    assert project_config_view(config).active_model.alias == _MAIN
    with pytest.raises(ValueError):
        validate_advisor_selection(config, config.advisor_model)


@pytest.mark.asyncio
async def test_an_unavailable_consultation_logs_why(
    caplog: pytest.LogCaptureFixture,
) -> None:
    args = AdvisorConsultArgs(question="Which test?", evidence="Two checks disagree.")
    caplog.set_level(logging.WARNING, logger="vibe")

    with pytest.raises(AdvisorUnavailableError):
        await consult_mid_turn(
            args,
            session_id="s",
            config=VibeConfigSchema(active_model=_MAIN, advisor_model="unknown"),
            credentials_for=lambda _: pytest.fail("no credentials needed"),
            budget=None,
        )
    with pytest.raises(AdvisorUnavailableError):
        await consult_mid_turn(
            args,
            session_id="s",
            config=VibeConfigSchema(active_model=_MAIN, advisor_model=_LARGE_4),
            credentials_for=None,
            budget=None,
        )

    messages = [record.getMessage() for record in caplog.records]
    assert "Advisor 'unknown' is off or not runnable in this session" in messages
    assert f"Advisor {_LARGE_4} has no provider credentials in this session" in messages
