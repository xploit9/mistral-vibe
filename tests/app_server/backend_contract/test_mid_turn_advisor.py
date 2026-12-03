from __future__ import annotations

from collections.abc import Callable
import json

import httpx
import pytest
import respx

from vibe.app_server.models import (
    CompletedEffectState,
    FailedEffectState,
    PublicEffectEntry,
)
from vibe.app_server.protocol import ConfigWriteOpWire, SessionOptions
from vibe.app_server.session import AppServerSession

pytestmark = [pytest.mark.both_paths, pytest.mark.asyncio]

_MODEL = "mistral-large-4-0"
_TOOL = "consult_advisor"
_TASK = "Choose a test for the cache write path."
_QUESTION = "Which test proves the write is visible?"
_EVIDENCE = (
    "The todo result has zero entries. A concurrent reader can see the old value."
)
_ADVICE = "Assert the exact value after releasing the writer."
_BRIEF = {"question": _QUESTION, "evidence": _EVIDENCE}


@pytest.fixture
def backend_contract_session_options() -> SessionOptions:
    return SessionOptions(enabled_tools=["todo", _TOOL])


def _call(
    respond: Callable[..., httpx.Response], tool: str, call_id: str, arguments: object
) -> httpx.Response:
    return respond(
        "",
        tool_calls=[
            {
                "id": call_id,
                "index": 0,
                "function": {"name": tool, "arguments": json.dumps(arguments)},
            }
        ],
    )


async def _configure(
    session: AppServerSession, choice: str, *, deny: bool = False
) -> None:
    ops = [ConfigWriteOpWire(op="set", path="/advisor_model", value=choice)]
    if deny:
        ops.append(
            ConfigWriteOpWire(
                op="set", path=f"/tools/{_TOOL}/permission", value="never"
            )
        )
    changed = await session.resources.config.write(ops, reason="advisor setting")
    assert not changed.rejected and not changed.failures


async def test_consult_after_work_and_receive_advice_in_the_same_turn(
    backend_contract_session: AppServerSession,
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
) -> None:
    session = backend_contract_session
    reply = backend_contract_mistral_response
    trace: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        messages = payload["messages"]
        text = json.dumps(messages)
        if payload["model"] == _MODEL:
            assert not payload.get("tools")
            if _QUESTION in text:
                assert _EVIDENCE in text and _TASK not in text
                if "provider rate limit" not in trace:
                    trace.append("provider rate limit")
                    return httpx.Response(
                        429,
                        headers={"Retry-After": "1"},
                        json={"message": "Temporary limit"},
                    )
                trace.append("consultation")
                return reply(_ADVICE)
            trace.append("opening review")
            return reply("Check the cache invariant.")
        delivered = {m.get("tool_call_id") for m in messages if m["role"] == "tool"}
        if "repeat" in delivered:
            trace.append("repeat refused")
            assert "already consulted" in text
            return reply("Done.")
        if "review" in delivered:
            trace.append("advice delivered")
            assert _ADVICE in text and _MODEL in text
            return _call(reply, _TOOL, "repeat", _BRIEF)
        if "inspect" in delivered:
            trace.append("evidence gathered")
            assert any(t["function"]["name"] == _TOOL for t in payload["tools"])
            return _call(reply, _TOOL, "review", _BRIEF)
        return _call(reply, "todo", "inspect", {"action": "read"})

    backend_contract_mistral_api.mock(side_effect=respond)
    await _configure(session, _MODEL)
    _ = [event async for event in session.act(_TASK)]

    assert trace == [
        "opening review",
        "evidence gathered",
        "provider rate limit",
        "consultation",
        "advice delivered",
        "repeat refused",
    ]
    inspect, review, repeat = [
        entry for entry in session.history if isinstance(entry, PublicEffectEntry)
    ]
    assert inspect.turn_id == review.turn_id == repeat.turn_id
    assert isinstance(review.state, CompletedEffectState)
    assert isinstance(repeat.state, FailedEffectState)


@pytest.mark.parametrize("mode", ["off", "denied", "unavailable"])
async def test_mid_turn_advisor_respects_controls_and_fails_open(
    mode: str,
    backend_contract_session: AppServerSession,
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
) -> None:
    session = backend_contract_session
    reply = backend_contract_mistral_response
    consultations = 0
    finished = False

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal consultations, finished
        payload = json.loads(request.content)
        messages = payload["messages"]
        text = json.dumps(messages)
        if payload["model"] == _MODEL:
            if _QUESTION in text:
                consultations += 1
                return httpx.Response(400, json={"message": "Mock advisor unavailable"})
            return reply("Opening review.")
        if not any(m["role"] == "tool" for m in messages):
            if mode == "off":
                assert all(
                    t["function"]["name"] != _TOOL for t in payload.get("tools", [])
                )
            return _call(reply, _TOOL, "review", _BRIEF)
        finished = True
        if mode == "unavailable":
            assert "Advisor unavailable" in text
        return reply("Continued the task.")

    backend_contract_mistral_api.mock(side_effect=respond)
    await _configure(session, _MODEL)
    if mode == "off":
        await _configure(session, "")
    if mode == "denied":
        await _configure(session, _MODEL, deny=True)
    _ = [event async for event in session.act(_TASK)]

    assert finished
    assert consultations == (1 if mode == "unavailable" else 0)
