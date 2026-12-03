from __future__ import annotations

import asyncio
from collections.abc import Callable
import json

import httpx
import pytest
import respx

from vibe.app_server import _advisor
from vibe.app_server.models import (
    HookNoticeDetail,
    PublicMessageEntry,
    PublicNoticeEntry,
)
from vibe.app_server.protocol import ConfigWriteOpWire
from vibe.app_server.session import AppServerSession

_MODEL = "mistral-large-4-0"
_TASK = "Design a regression test for a cache that returns stale results after writes."
_ADVICE = "Seed the old value, commit a newer one, then assert the next read."


def _advisor_results(session: AppServerSession) -> list[HookNoticeDetail]:
    return [
        entry.detail
        for entry in session.history
        if isinstance(entry, PublicNoticeEntry)
        and isinstance(entry.detail, HookNoticeDetail)
        and entry.detail.kind == "hook_completed"
        and entry.detail.hook_name == "Advisor"
    ]


@pytest.mark.both_paths
@pytest.mark.asyncio
@pytest.mark.parametrize("first_response", ["rate_limit", "output_limit"])
async def test_automatic_advisor_recovers_before_the_main_model_starts(
    first_response: str,
    backend_contract_session: AppServerSession,
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
) -> None:
    session = backend_contract_session
    reply = backend_contract_mistral_response
    advisor_caps: list[int] = []
    main_requests: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if payload["model"] != _MODEL:
            main_requests.append(json.dumps(payload["messages"]))
            return reply("Proposed a regression test.")
        advisor_caps.append(payload["max_tokens"])
        assert not payload.get("tools")
        if len(advisor_caps) > 1:
            return reply(_ADVICE)
        if first_response == "rate_limit":
            return httpx.Response(
                429, headers={"Retry-After": "1"}, json={"message": "Temporary limit"}
            )
        return reply("", finish_reason="length")

    backend_contract_mistral_api.mock(side_effect=respond)
    changed = await session.resources.config.write(
        [ConfigWriteOpWire(op="set", path="/advisor_model", value=_MODEL)],
        reason="default advisor",
    )
    assert not changed.rejected and not changed.failures

    _ = [event async for event in session.act(_TASK)]

    [review] = _advisor_results(session)
    assert review.status == "ok"
    assert len(advisor_caps) == 2 and len(main_requests) == 1
    assert _ADVICE in main_requests[0]
    assert (advisor_caps[1] > advisor_caps[0]) == (first_response == "output_limit")


@pytest.mark.both_paths
@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["long_rate_limit", "timeout"])
async def test_automatic_advisor_reports_bounded_failures(
    failure: str,
    monkeypatch: pytest.MonkeyPatch,
    backend_contract_session: AppServerSession,
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
) -> None:
    session = backend_contract_session
    calls: list[str] = []
    deadline_reached = asyncio.Event()
    if failure == "timeout":
        monkeypatch.setattr(_advisor, "_DEADLINE_SECONDS", 0.5)

    async def respond(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        calls.append(model)
        if model != _MODEL:
            return backend_contract_mistral_response("Continued the task.")
        if failure == "timeout":
            try:
                await asyncio.Event().wait()
            finally:
                deadline_reached.set()
        return httpx.Response(
            429, headers={"Retry-After": "60"}, json={"message": "Temporary limit"}
        )

    backend_contract_mistral_api.mock(side_effect=respond)
    changed = await session.resources.config.write(
        [ConfigWriteOpWire(op="set", path="/advisor_model", value=_MODEL)],
        reason="default advisor",
    )
    assert not changed.rejected and not changed.failures

    _ = [event async for event in session.act(_TASK)]

    [review] = _advisor_results(session)
    assert review.status == "warning"
    reason = "deadline" if failure == "timeout" else "rate limit"
    assert reason in (review.content or "").casefold()
    assert len(calls) == 2 and calls[0] == _MODEL and calls[1] != _MODEL
    if failure == "timeout":
        assert deadline_reached.is_set()


@pytest.mark.both_paths
@pytest.mark.asyncio
async def test_automatic_advisor_reaches_an_ordinary_turn(
    backend_contract_session: AppServerSession,
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
) -> None:
    session = backend_contract_session
    advisor_requests: list[str] = []
    parent_requests: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        messages = json.dumps(payload["messages"])
        if payload["model"] == _MODEL:
            advisor_requests.append(messages)
            assert not payload.get("tools")
            return backend_contract_mistral_response(_ADVICE)
        parent_requests.append(messages)
        return backend_contract_mistral_response("Proposed a regression test.")

    backend_contract_mistral_api.mock(side_effect=respond)
    changed = await session.resources.config.write(
        [ConfigWriteOpWire(op="set", path="/advisor_model", value=_MODEL)],
        reason="default advisor",
    )
    assert not changed.rejected and not changed.failures
    assert advisor_requests == []

    _ = [event async for event in session.act(_TASK)]

    assert len(advisor_requests) == 1
    assert _TASK in advisor_requests[0]
    assert _ADVICE in parent_requests[-1]
    [prompt] = [
        entry
        for entry in session.history
        if isinstance(entry, PublicMessageEntry) and entry.role == "user"
    ]
    assert prompt.text == _TASK
    [review] = _advisor_results(session)
    assert review.status == "ok"

    followup = "Work out how to prove that two writers do not race."
    _ = [event async for event in session.act(followup)]

    assert len(advisor_requests) == 2
    assert followup in advisor_requests[1]
    assert _TASK not in advisor_requests[1]
    assert len(_advisor_results(session)) == 2


@pytest.mark.both_paths
@pytest.mark.asyncio
async def test_automatic_advisor_skips_quick_and_disabled_turns_and_fails_open(
    backend_contract_session: AppServerSession,
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
) -> None:
    session = backend_contract_session
    advisor_calls = 0
    parent_calls = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal advisor_calls, parent_calls
        if json.loads(request.content)["model"] == _MODEL:
            advisor_calls += 1
            return httpx.Response(400, json={"message": "Mock advisor unavailable"})
        parent_calls += 1
        return backend_contract_mistral_response("Proposed a regression test.")

    backend_contract_mistral_api.mock(side_effect=respond)
    changed = await session.resources.config.write(
        [ConfigWriteOpWire(op="set", path="/advisor_model", value=_MODEL)],
        reason="default advisor",
    )
    assert not changed.rejected and not changed.failures

    _ = [event async for event in session.act("Thanks!")]
    assert advisor_calls == 0 and parent_calls == 1

    _ = [event async for event in session.act(_TASK)]
    assert advisor_calls == 1 and parent_calls == 2
    [failure] = _advisor_results(session)
    assert failure.status == "warning"
    assert failure.content == (
        "Advisor unavailable. The provider returned HTTP 400. Continuing with the task."
    )

    disabled = await session.resources.config.write(
        [ConfigWriteOpWire(op="set", path="/advisor_model", value="")],
        reason="advisor off",
    )
    assert not disabled.rejected and not disabled.failures
    _ = [event async for event in session.act(_TASK)]
    assert advisor_calls == 1 and parent_calls == 3
    assert _advisor_results(session) == [failure]
