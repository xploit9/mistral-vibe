from __future__ import annotations

import asyncio
from collections.abc import Callable
import json
from pathlib import Path

import httpx
import pytest
import respx

from tests.app_server.backend_contract.conftest import connect_backend_contract_host
from vibe.app_server import _advisor
from vibe.app_server._process_services import ProcessServices
from vibe.app_server.models import CompletedEffectState, PublicEffectEntry
from vibe.app_server.protocol import (
    ClientCapabilities,
    ConfigWriteOpWire,
    SessionOptions,
)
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
_REMINDER = "This failed again the same way"
_REVIEW = "or no second opinion is needed, send your final answer unchanged"


@pytest.fixture
def backend_contract_session_options() -> SessionOptions:
    return SessionOptions(enabled_tools=["todo", "read_file", "bash", _TOOL])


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


async def test_configured_advisor_waits_for_the_main_model_to_request_it(
    backend_contract_session: AppServerSession,
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
) -> None:
    session = backend_contract_session
    calls: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        calls.append(payload["model"])
        if payload["model"] != _MODEL:
            assert any(tool["function"]["name"] == _TOOL for tool in payload["tools"])
        return backend_contract_mistral_response("Write a test for stale reads.")

    backend_contract_mistral_api.mock(side_effect=respond)
    await _configure(session, _MODEL)
    assert calls == []
    _ = [event async for event in session.act(_TASK)]
    _ = [event async for event in session.act("Explain the expected assertion.")]

    assert len(calls) == 2 and _MODEL not in calls


async def test_finish_check_lets_the_main_model_choose_a_consultation(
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
            trace.append("advisor")
            assert _QUESTION in text and _ADVICE not in text
            return reply(_ADVICE)
        turn = max(
            i
            for i, message in enumerate(messages)
            if message["role"] == "user" and _REVIEW not in json.dumps(message)
        )
        current = messages[turn + 1 :]
        results = [m for m in current if m.get("role") == "tool"]
        if not results:
            trace.append("work")
            return _call(reply, "todo", "inspect", {"action": "read"})
        if "review" in {m.get("tool_call_id") for m in results}:
            trace.append("advice delivered")
            assert _ADVICE in text and _MODEL in text
            return reply("Finished after advice.")
        if _REVIEW in json.dumps(current):
            trace.append("pre-finish check")
            return _call(reply, _TOOL, "review", _BRIEF)
        trace.append("unprompted final")
        return reply("Finished without advice.")

    backend_contract_mistral_api.mock(side_effect=respond)
    await _configure(session, _MODEL)
    _ = [event async for event in session.act("Review the cache write path.")]

    assert trace == [
        "work",
        "unprompted final",
        "pre-finish check",
        "advisor",
        "advice delivered",
    ]
    effects = [
        entry for entry in session.history if isinstance(entry, PublicEffectEntry)
    ]
    assert [effect.detail.tool_name for effect in effects] == [
        "vibe.todo",
        "vibe.consult_advisor",
    ]
    review = effects[-1]
    assert isinstance(review.state, CompletedEffectState)
    assert review.detail.display.status_text == "Seeking wisdom"
    assert review.state.display.text == f"Sought wisdom from {_MODEL}"
    assert review.state.output_text == _ADVICE


@pytest.mark.parametrize("first_response", ["rate_limit", "output_limit", "tool_call"])
async def test_consult_after_work_and_receive_advice_in_the_same_turn(
    first_response: str,
    backend_contract_session: AppServerSession,
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
) -> None:
    session = backend_contract_session
    reply = backend_contract_mistral_response
    trace: list[str] = []
    advisor_caps: list[int] = []
    efforts: list[str | None] = []
    nudged: list[bool] = []

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        messages = payload["messages"]
        text = json.dumps(messages)
        if payload["model"] == _MODEL:
            assert not payload.get("tools")
            # Billed to the Vibe plan, like the main model, not the key's API budget.
            assert payload["metadata"]["call_source"] == "vibe_code"
            assert payload["metadata"]["session_id"] == session.session_id
            # It reads the conversation: the task and this turn's earlier tool call.
            assert _QUESTION in text and _EVIDENCE in text and _TASK in text
            assert '[tool vibe.todo] {\\"action\\": \\"read\\"' in text, text
            advisor_caps.append(payload["max_tokens"])
            efforts.append(payload.get("reasoning_effort"))
            nudged.append("You have no tools and cannot check" in text)
            if len(advisor_caps) == 1:
                trace.append("first attempt failed")
                if first_response == "rate_limit":
                    return httpx.Response(
                        429,
                        headers={"Retry-After": "1"},
                        json={"message": "Temporary limit"},
                    )
                if first_response == "tool_call":
                    # A "Let me check" preamble before a tool it does not have.
                    return _call(
                        lambda _text, **kw: reply("Let me check the file.", **kw),
                        "read_file",
                        "peek",
                        {"path": "cache.py"},
                    )
                return reply("", finish_reason="length")
            trace.append("consultation")
            return reply(_ADVICE)
        delivered = {m.get("tool_call_id") for m in messages if m["role"] == "tool"}
        if "review" in delivered:
            trace.append("advice delivered")
            assert _ADVICE in text and _MODEL in text
            return reply("Done.")
        if "inspect" in delivered:
            trace.append("evidence gathered")
            assert any(t["function"]["name"] == _TOOL for t in payload["tools"])
            return _call(reply, _TOOL, "review", _BRIEF)
        return _call(reply, "todo", "inspect", {"action": "read"})

    backend_contract_mistral_api.mock(side_effect=respond)
    await _configure(session, _MODEL)
    _ = [event async for event in session.act(_TASK)]

    assert trace == [
        "evidence gathered",
        "first attempt failed",
        "consultation",
        "advice delivered",
    ]
    assert advisor_caps == [8192, 8192]
    # A review reasons at medium; reasoning that fills the budget retries at the
    # least, and a reach for a tool is re-asked for plain text.
    assert (
        efforts
        == {
            "rate_limit": ["medium", "medium"],
            "output_limit": ["medium", "low"],
            "tool_call": ["medium", "medium"],
        }[first_response]
    )
    assert nudged == [False, first_response == "tool_call"]
    inspect, review = [
        entry for entry in session.history if isinstance(entry, PublicEffectEntry)
    ]
    assert inspect.turn_id == review.turn_id
    assert isinstance(review.state, CompletedEffectState)
    # Clients show the consultation as such, with the advice as its body.
    assert review.detail.display.status_text == "Seeking wisdom"
    assert review.state.display.text == f"Sought wisdom from {_MODEL}"
    assert review.state.output_text == _ADVICE


@pytest.mark.parametrize(
    "mode", ["off", "denied", "unavailable", "rate_limit", "timeout"]
)
async def test_mid_turn_advisor_respects_controls_and_fails_open(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
    backend_contract_session: AppServerSession,
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
) -> None:
    session = backend_contract_session
    reply = backend_contract_mistral_response
    consultations = 0
    finished = False
    cancelled = asyncio.Event()
    if mode == "timeout":
        monkeypatch.setattr(_advisor, "_DEADLINE_SECONDS", 0.5)

    async def respond(request: httpx.Request) -> httpx.Response:
        nonlocal consultations, finished
        payload = json.loads(request.content)
        messages = payload["messages"]
        text = json.dumps(messages)
        if payload["model"] == _MODEL:
            assert _QUESTION in text
            consultations += 1
            if mode == "timeout":
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()
            if mode == "rate_limit":
                return httpx.Response(
                    429, headers={"Retry-After": "60"}, json={"message": "Quota limit"}
                )
            return httpx.Response(400, json={"message": "Mock advisor unavailable"})
        if not any(m["role"] == "tool" for m in messages):
            if mode == "off":
                assert all(
                    t["function"]["name"] != _TOOL for t in payload.get("tools", [])
                )
            return _call(reply, _TOOL, "review", _BRIEF)
        finished = True
        if mode in {"unavailable", "rate_limit", "timeout"}:
            reason = {
                "unavailable": "HTTP 400",
                "rate_limit": "rate limited",
                "timeout": "deadline",
            }[mode]
            assert "Advisor unavailable" in text and reason in text
        return reply("Continued the task.")

    backend_contract_mistral_api.mock(side_effect=respond)
    await _configure(session, _MODEL)
    if mode == "off":
        await _configure(session, "")
    if mode == "denied":
        await _configure(session, _MODEL, deny=True)
    _ = [event async for event in session.act(_TASK)]

    assert finished
    assert consultations == (0 if mode in {"off", "denied"} else 1)
    if mode == "timeout":
        assert cancelled.is_set()


def _fail_thrice(
    reply: Callable[..., httpx.Response],
    tool: str,
    arguments: dict[str, str],
    reminded: list[bool],
    third_results: list[str] | None = None,
) -> Callable[[httpx.Request], httpx.Response]:
    """A model that repeats one failing call per turn, noting where the reminder shows."""

    def respond(request: httpx.Request) -> httpx.Response:
        messages = json.loads(request.content)["messages"]
        turn = max(
            i
            for i, message in enumerate(messages)
            if message["role"] == "user" and _REVIEW not in json.dumps(message)
        )
        current = messages[turn + 1 :]
        results = [m for m in current if m["role"] == "tool"]
        reminded.append(any(_REMINDER in json.dumps(m) for m in results))
        if _REVIEW in json.dumps(current):
            return reply("Stopped retrying.")
        if len(results) == 3:
            if third_results is not None:
                third_results.append(json.dumps(results[-1]))
            return reply("Stopped retrying.")
        return _call(reply, tool, f"{tool}-{len(reminded)}", arguments)

    return respond


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [("read_file", {"path": "absent.txt"}), ("bash", {"command": "exit 3"})],
)
@pytest.mark.parametrize("setup", ["on", "off", "denied"])
async def test_a_repeated_failure_reminds_the_main_model_to_consult(
    setup: str,
    tool: str,
    arguments: dict[str, str],
    backend_contract_session: AppServerSession,
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
) -> None:
    session = backend_contract_session
    reminded: list[bool] = []
    third_results: list[str] = []
    backend_contract_mistral_api.mock(
        side_effect=_fail_thrice(
            backend_contract_mistral_response, tool, arguments, reminded, third_results
        )
    )
    await _configure(session, "" if setup == "off" else _MODEL, deny=setup == "denied")
    allow_bash = ConfigWriteOpWire(
        op="set", path="/tools/bash/permission", value="always"
    )
    changed = await session.resources.config.write([allow_bash], reason="bash setting")
    assert not changed.rejected and not changed.failures
    for _ in range(2):
        _ = [event async for event in session.act(_TASK)]

    # Each turn: only the request after its third identical failure carries the
    # reminder; with the advisor available, one hidden pre-finish request follows.
    expected = [False, False, False, True, True] if setup == "on" else [False] * 4
    assert reminded == expected * 2
    # Bash keeps its output in structured_content: the reminder must not hide it.
    if tool == "bash":
        assert len(third_results) == 2
        assert all("returncode" in result for result in third_results)


async def test_a_resumed_session_still_gets_the_reminder(
    backend_contract_persistent_session: AppServerSession,
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
) -> None:
    session = backend_contract_persistent_session
    reminded: list[bool] = []
    backend_contract_mistral_api.mock(
        side_effect=_fail_thrice(
            backend_contract_mistral_response,
            "read_file",
            {"path": "absent.txt"},
            reminded,
        )
    )
    await _configure(session, _MODEL)
    _ = [event async for event in session.act(_TASK)]
    await session.resume(session.session_id)
    _ = [event async for event in session.act(_TASK)]

    assert reminded == [False, False, False, True, True] * 2


async def test_a_status_the_command_only_prints_counts_as_a_failure(
    tmp_path: Path,
    process_services: ProcessServices,
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
) -> None:
    # Approved up front: a compound command otherwise asks, and a denial is a failure too.
    connection = await connect_backend_contract_host(
        session_options=SessionOptions(
            cwd=str(tmp_path),
            workspace_roots=[str(tmp_path)],
            enabled_tools=["bash", _TOOL],
            auto_approve=True,
        ),
        capabilities=ClientCapabilities(),
        process_services=process_services,
    )
    reminded: list[bool] = []
    backend_contract_mistral_api.mock(
        side_effect=_fail_thrice(
            backend_contract_mistral_response,
            "bash",
            {"command": '(exit 3); echo "exit=$?"'},
            reminded,
        )
    )
    try:
        session = await connection.host.open_session()
        await _configure(session, _MODEL)
        _ = [event async for event in session.act(_TASK)]
    finally:
        await connection.host.close()

    assert reminded == [False, False, False, True, True]
