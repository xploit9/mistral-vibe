from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Literal

import httpx2
from mistralai.client.errors import SDKError
import pytest

from tests.stubs.fake_utility_completion import FakeUtilityCompletion
from vibe.app_server import _advisor
from vibe.app_server._advisor import (
    ADVISOR_GUIDANCE,
    ADVISOR_TOOL_DESCRIPTION,
    AdvisorConsultArgs,
    AdvisorHistory,
    AdvisorUnavailableError,
    advisor_model_alias,
    advisor_profile,
    consult_mid_turn,
    render_transcript,
    validate_advisor_selection,
)
from vibe.app_server._projection import project_config_view
from vibe.app_server.models import (
    CompletedEffectState,
    GenericEffectDetail,
    PublicEffectEntry,
    PublicEntryGenerationStatus,
    PublicHistoryEntry,
    PublicMessageEntry,
    RunningEffectState,
    TextContentBlock,
)
from vibe.config_values import DEFAULT_LOG_LEVEL
from vibe.core.config import DEFAULT_MODELS, ModelConfig, VibeConfigSchema
from vibe.utils.tool_presentation import EffectCallDisplay, EffectResultDisplay

_LARGE_4 = "mistral-large-4-0"
_MAIN = "mistral-medium-3.5"
# v3.2.5 no longer ships this model, so the tests declare it: the main model
# must differ from the advisor's.
_MODELS = {
    **{model.alias: model for model in DEFAULT_MODELS},
    _MAIN: ModelConfig(name="mistral-vibe-cli-latest", provider="mistral", alias=_MAIN),
}


def test_advisor_tool_description_exempts_the_builtin_tool_from_worker_rules() -> None:
    description = " ".join(ADVISOR_TOOL_DESCRIPTION.split())
    assert "not a subagent or helper worker" in description
    assert "does not prohibit calling it" in description
    assert "say not to use the advisor, do not call it" in description

    guidance = " ".join(ADVISOR_GUIDANCE.split())
    assert "not a subagent or helper worker" not in guidance
    assert "Continue on your evidence if the advisor is unavailable." in guidance


def test_advisor_selection_is_independent_of_active_model() -> None:
    config = VibeConfigSchema(
        models=_MODELS, active_model=_MAIN, advisor_model=_LARGE_4
    )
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
    config = VibeConfigSchema.model_validate({
        "models": _MODELS,
        "active_model": _MAIN,
        **config_input,
    })
    assert advisor_profile(config) is None
    assert project_config_view(config).active_model.alias == _MAIN
    with pytest.raises(ValueError):
        validate_advisor_selection(config, config.advisor_model)


def _consultation_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    lines = [
        r for r in caplog.records if r.getMessage().startswith("Advisor consultation:")
    ]
    # The file handler's default level: a line below it never reaches vibe.log.
    assert all(r.levelno >= logging.getLevelName(DEFAULT_LOG_LEVEL) for r in lines)
    return [re.sub(r"seconds=[\d.]+", "seconds=S", r.getMessage()) for r in lines]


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
            history=None,
            config=VibeConfigSchema(
                models=_MODELS, active_model=_MAIN, advisor_model="unknown"
            ),
            credentials_for=lambda _: pytest.fail("no credentials needed"),
            budget=None,
        )
    with pytest.raises(AdvisorUnavailableError):
        await consult_mid_turn(
            args,
            session_id="s",
            history=None,
            config=VibeConfigSchema(
                models=_MODELS, active_model=_MAIN, advisor_model=_LARGE_4
            ),
            credentials_for=None,
            budget=None,
        )

    assert _consultation_lines(caplog) == [
        "Advisor consultation: unavailable ('unknown' is off or not runnable in this "
        "session); model=- attempts=0 finish=- seconds=S session=s",
        "Advisor consultation: unavailable (no provider credentials in this session); "
        f"model={_LARGE_4} attempts=0 finish=- seconds=S session=s",
    ]


def _message(role: Literal["user", "assistant"], text: str) -> PublicMessageEntry:
    return PublicMessageEntry(
        id=text[:20], session_id="s", created_at=0, updated_at=0,
        generation_status=PublicEntryGenerationStatus.COMPLETED, role=role, content=[TextContentBlock(text=text)],
    )  # fmt: skip


def _effect(
    output: str, *, command: str = "pytest", running: bool = False
) -> PublicEffectEntry:
    return PublicEffectEntry(
        id=output[:20], session_id="s", created_at=0, updated_at=0,
        generation_status=PublicEntryGenerationStatus.COMPLETED, title="bash",
        detail=GenericEffectDetail(
            tool_name="bash", display=EffectCallDisplay(summary="bash", status_text=""),
            input={"command": command},
        ),
        state=RunningEffectState()
        if running
        else CompletedEffectState(
            output_text=output, display=EffectResultDisplay(success=True, message="")
        ),
    )  # fmt: skip


def test_the_transcript_keeps_both_requests_and_the_newest_entries_within_budget() -> (
    None
):
    history: list[PublicHistoryEntry] = [
        _message("user", "TASK: fix the cache"),
        *(_effect(f"old {i} ") for i in range(5)),
        _message("user", "NOW: also fix the reader"),
        *(_effect(f"run {i} " + "x" * 10_000) for i in range(50)),
        _effect("still running", running=True),
        _message("assistant", "LAST: the write is stale"),
    ]

    transcript = render_transcript(history, budget=20_000)

    assert transcript.startswith("[user]\nTASK: fix the cache")
    assert "[user]\nNOW: also fix the reader" in transcript
    assert "[... 46 entries omitted ...]" in transcript
    assert transcript.endswith("[assistant]\nLAST: the write is stale")
    assert '[tool bash] {"command": "pytest"}' in transcript
    assert "characters cut" in transcript
    assert "run 49 " in transcript and "run 0 " not in transcript
    assert "still running" not in transcript
    assert len(transcript) < 20_000 + 300
    assert render_transcript([]) == ""


def test_the_transcript_keeps_an_orca_brief_after_skills_fill_the_opening() -> None:
    pointer = _message(
        "user", "Get your task via `orca orchestration brief --dispatch ctx_test`."
    )
    brief_text = (
        "TASK: fix the advisor context\n"
        + "a" * 3_000
        + "BRIEF-SENTINEL: keep the Orca task for the advisor"
        + "b" * 6_000
    )
    history: list[PublicHistoryEntry] = [
        pointer,
        *(_effect(f"skill {i} " + "s" * 6_990) for i in range(5)),
        _effect(brief_text, command="orca orchestration brief --dispatch ctx_test"),
        *(_message("assistant", f"newer {i} " + "x" * 5_000) for i in range(100)),
    ]

    transcript = render_transcript(history)

    assert "BRIEF-SENTINEL: keep the Orca task for the advisor" in transcript
    assert "newer 99 " in transcript
    assert "[... " in transcript and " entries omitted ...]" in transcript


def test_a_later_command_mentioning_the_orca_brief_does_not_replace_it() -> None:
    brief_text = "TASK: REAL-BRIEF-SENTINEL fix the advisor\n" + "a" * 6_000
    history: list[PublicHistoryEntry] = [
        _message(
            "user", "Get your task via `orca orchestration brief --dispatch ctx_test`."
        ),
        _effect(brief_text, command="orca orchestration brief --dispatch ctx_test"),
        *(_message("assistant", f"work {i} " + "x" * 5_000) for i in range(20)),
        _effect(
            "docs/x.md:3: the orchestration brief text",
            command="git grep -n 'orchestration brief'",
        ),
        *(_message("assistant", f"newer {i} " + "x" * 5_000) for i in range(60)),
    ]

    transcript = render_transcript(history, has_older_entries=True)

    assert "REAL-BRIEF-SENTINEL" in transcript
    assert "docs/x.md:3" not in transcript


def test_a_later_orca_brief_fragment_does_not_replace_the_first_brief() -> None:
    first_brief = "TASK: FIRST-BRIEF-SENTINEL fix the advisor\n" + "a" * 6_000
    later_fragment = "TASK: SECOND-PAGE-SENTINEL\n" + "b" * 6_000
    history: list[PublicHistoryEntry] = [
        _message(
            "user", "Get your task via `orca orchestration brief --dispatch ctx_test`."
        ),
        _effect(first_brief, command="orca orchestration brief --dispatch ctx_test"),
        *(_message("assistant", f"work {i} " + "x" * 5_000) for i in range(20)),
        _effect(
            later_fragment,
            command=(
                "orca orchestration brief --dispatch ctx_test | sed -n '100,250p'"
            ),
        ),
        *(_message("assistant", f"newer {i} " + "x" * 5_000) for i in range(60)),
    ]

    transcript = render_transcript(history, has_older_entries=True)

    assert "FIRST-BRIEF-SENTINEL" in transcript
    assert "SECOND-PAGE-SENTINEL" not in transcript


def test_the_transcript_marks_older_history_before_its_first_kept_entry() -> None:
    transcript = render_transcript(
        [_message("user", "latest window entry")], has_older_entries=True
    )

    assert transcript == (
        "[... older entries omitted ...]\n\n[user]\nlatest window entry"
    )
    assert render_transcript([], has_older_entries=True) == ""


def test_older_history_skips_the_opening_but_still_pins_the_orca_brief() -> None:
    brief_text = (
        "TASK: fix the advisor context\n"
        + "a" * 3_000
        + "BRIEF-SENTINEL: keep the Orca task for the advisor"
        + "b" * 6_000
    )
    history: list[PublicHistoryEntry] = [
        _message("assistant", "MID-SESSION-OPENING " + "x" * 1_000),
        _message("user", "latest user request"),
        _effect(brief_text, command="orca orchestration brief --dispatch ctx_test"),
        *(_message("assistant", f"newer {i} " + "x" * 5_000) for i in range(100)),
    ]

    transcript = render_transcript(history, has_older_entries=True)

    assert transcript.startswith("[... older entries omitted ...]")
    assert "MID-SESSION-OPENING" not in transcript
    assert "[user]\nlatest user request" in transcript
    assert "BRIEF-SENTINEL: keep the Orca task for the advisor" in transcript
    assert "newer 99 " in transcript


@pytest.mark.asyncio
async def test_a_consultation_sends_the_conversation_or_falls_back_to_the_question(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    briefs: list[str] = []

    async def advise(_config: object, _model: object, brief: str, **_: object) -> str:
        briefs.append(brief)
        return "advice"

    async def conversation() -> AdvisorHistory:
        return AdvisorHistory([_message("user", "TASK: fix the cache")])

    async def capped() -> AdvisorHistory:
        return AdvisorHistory(
            [_message("user", "TASK: fix the cache")], has_older_entries=True
        )

    async def unreadable() -> AdvisorHistory:
        raise RuntimeError("closed")

    monkeypatch.setattr(_advisor, "request_advice", advise)
    caplog.set_level(logging.WARNING, logger="vibe")
    config = VibeConfigSchema(
        models=_MODELS, active_model=_MAIN, advisor_model=_LARGE_4
    )
    for history, question in [
        (conversation, "Which test?"),
        (capped, "Which test?"),
        (unreadable, "Which test?"),
        (None, ""),
    ]:
        result = await consult_mid_turn(
            AdvisorConsultArgs(question=question),
            session_id="s",
            history=history,
            config=config,
            credentials_for=lambda _: pytest.fail("no credentials needed"),
            budget=None,
        )
        assert result.advice == "advice"

    with_history, with_older, unread, bare = briefs
    assert with_history.startswith("Conversation so far\n[user]\nTASK: fix the cache")
    assert with_older.startswith(
        "Conversation so far\n[... older entries omitted ...]\n\n[user]\nTASK: fix the cache"
    )
    assert with_history.endswith("Question\nWhich test?")
    assert unread == "Question\nWhich test?"
    assert bare.startswith("Question\nNone given.")
    assert "Advisor could not read the session history (RuntimeError)" in [
        record.getMessage() for record in caplog.records
    ]


def _reply(text: str, finish: str) -> Any:
    from mistralai_vibe_local_harness.protocol import RustTokenUsage
    from mistralai_vibe_local_harness.vibe import UtilityReply

    usage = RustTokenUsage(input_tokens=1, output_tokens=8192, total_tokens=8193)
    return UtilityReply(text=text, usage=usage, finish_reason=finish)  # type: ignore[arg-type]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("replies", "outcome"),
    [
        ([("Half an answer", "length")], "Half an answer" + _advisor._CUT_OFF),
        ([("Let me check.", "tool_call"), ("Use a lock.", "stop")], "Use a lock."),
        ([("Let me check.", "tool_call")] * 2, "tried to call a tool"),
        ([("", "length")] * 2, "whole output budget reasoning"),
        ([402], r"billing \(HTTP 402\).*Provider says: budget exhausted"),
    ],
)
async def test_a_review_returns_partial_advice_or_says_why_it_has_none(
    monkeypatch: pytest.MonkeyPatch, replies: list[Any], outcome: str
) -> None:
    from vibe.core.llm.completion import UtilityCompletionError

    async def complete(**_: object) -> Any:
        step = replies.pop(0)
        if step == 402:
            raise UtilityCompletionError(
                "refused", status=402, rejection=None, explanation="budget exhausted"
            )
        return _reply(*step)

    monkeypatch.setattr(_advisor, "complete_once", complete)
    config = VibeConfigSchema(
        models=_MODELS, active_model=_MAIN, advisor_model=_LARGE_4
    )
    review = _advisor.request_advice(
        config,
        config.models[_LARGE_4],
        "brief",
        session_id="s",
        credentials_for=lambda _: None,  # type: ignore[arg-type, return-value]
        budget=None,
    )
    if outcome[0].isupper():
        assert await review == outcome
    else:
        with pytest.raises(AdvisorUnavailableError, match=outcome):
            await review
    assert not replies


@pytest.mark.asyncio
async def test_a_provider_refusal_is_named_through_the_real_completion_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """*Prepare*: The provider adapter refuses with HTTP 402; ``complete_once`` is real.
    *Do*: Ask for a review.
    *Assert*: The failure names the billing refusal, so the advisor catches the
        error class ``complete_once`` raises, not one a test double raises.
    """
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    provider = FakeUtilityCompletion(
        error=SDKError("provider returned 402", httpx2.Response(402), "refused")
    ).install(monkeypatch)
    config = VibeConfigSchema(
        models=_MODELS, active_model=_MAIN, advisor_model=_LARGE_4
    )

    with pytest.raises(AdvisorUnavailableError, match=r"billing \(HTTP 402\)"):
        await _advisor.request_advice(
            config,
            config.models[_LARGE_4],
            "brief",
            session_id="s",
            credentials_for=lambda _: None,  # type: ignore[arg-type, return-value]
            budget=None,
        )

    assert len(provider.requests) == 1


def test_a_long_question_is_clipped_not_refused() -> None:
    args = AdvisorConsultArgs(question="q" * 9_000, evidence="e" * 9_000)
    assert len(_advisor._clip(args.question, _advisor._NOTE_CHARS)) < 8_100


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("replies", "line"),
    [
        (
            [("Let me check.", "tool_call"), ("Use a lock.", "stop")],
            "advice; model=M attempts=2 finish=tool_call,stop",
        ),
        (
            [402],
            "unavailable (UtilityCompletionError, HTTP 402); model=M attempts=1 finish=error",
        ),
        (
            [("Let me check.", "tool_call"), "hang"],
            "unavailable (deadline); model=M attempts=2 finish=tool_call,error",
        ),
        (
            [("", "length"), ("", "stop")],
            "unavailable (no advice, output_tokens=8192); model=M attempts=2 finish=length,stop",
        ),
    ],
)
async def test_each_consultation_logs_one_line_with_its_attempts(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    replies: list[Any],
    line: str,
) -> None:
    """*Prepare*: A provider answering with ``replies``; "hang" never answers.
    *Do*: Consult the advisor once.
    *Assert*: One line, at a level vibe.log keeps by default, gives the outcome,
        each attempt's finish reason and the session, and no question or advice text.
    """
    from vibe.core.llm.completion import UtilityCompletionError

    # Prepare
    async def complete(**_: object) -> Any:
        step = replies.pop(0)
        if step == 402:
            raise UtilityCompletionError(
                "refused", status=402, rejection=None, explanation="budget exhausted"
            )
        if step == "hang":
            await asyncio.sleep(10)
        return _reply(*step)

    monkeypatch.setattr(_advisor, "complete_once", complete)
    monkeypatch.setattr(_advisor, "_DEADLINE_SECONDS", 0.2)
    caplog.set_level(logging.WARNING, logger="vibe")
    config = VibeConfigSchema(
        models=_MODELS, active_model=_MAIN, advisor_model=_LARGE_4
    )

    # Do
    try:
        await consult_mid_turn(
            AdvisorConsultArgs(question="SECRET-QUESTION", evidence="SECRET-NOTES"),
            session_id="s-9",
            history=None,
            config=config,
            credentials_for=lambda _: None,  # type: ignore[arg-type, return-value]
            budget=None,
        )
    except AdvisorUnavailableError:
        pass

    # Assert
    assert _consultation_lines(caplog) == [
        f"Advisor consultation: {line.replace('model=M', f'model={_LARGE_4}')}"
        " seconds=S session=s-9"
    ]
    assert "SECRET" not in caplog.text and "Use a lock." not in caplog.text
