from __future__ import annotations

from collections.abc import Callable
import json

import httpx
import pytest
import respx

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
    assert failure.content == "Advisor unavailable. Continuing with the task."

    disabled = await session.resources.config.write(
        [ConfigWriteOpWire(op="set", path="/advisor_model", value="")],
        reason="advisor off",
    )
    assert not disabled.rejected and not disabled.failures
    _ = [event async for event in session.act(_TASK)]
    assert advisor_calls == 1 and parent_calls == 3
    assert _advisor_results(session) == [failure]
