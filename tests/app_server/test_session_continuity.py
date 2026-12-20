"""Continuity from the durable transcript and the active process queue."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import asdict
import json

import httpx
import pytest
import respx

from tests.app_server.backend_contract.conftest import (
    SESSION_API_SWITCH,
    BackendContractConnection,
    backend_contract_mistral_api as backend_contract_mistral_api,
    backend_contract_mistral_response as backend_contract_mistral_response,
    backend_contract_persistent_config as backend_contract_persistent_config,
    backend_contract_persistent_connection as backend_contract_persistent_connection,
    connect_backend_contract_host,
)
from tests.app_server.backend_contract.test_app_server_tools import (
    _BlockingRunner,
    _echo_tools,
    _tool_call,
)
from vibe.app_server._process_services import ProcessServices
from vibe.app_server._runtime import HarnessProcess
from vibe.app_server._session_continuity import (
    continuity_marker,
    interruption_receipt,
    task_checkpoint,
)
from vibe.app_server.events import AppServerEvent, ServerWarning
from vibe.app_server.models import PublicSessionState
from vibe.app_server.protocol import ClientCapabilities, SessionOptions


@pytest.mark.asyncio
@pytest.mark.parametrize("session_api", [False, True], ids=["direct", "session_api"])
async def test_next_turn_after_compaction_and_reopen_has_task_context(
    monkeypatch: pytest.MonkeyPatch,
    session_api: bool,
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
    backend_contract_persistent_connection: BackendContractConnection,
    process_services: ProcessServices,
) -> None:
    monkeypatch.setenv(SESSION_API_SWITCH, str(session_api).lower())
    response = backend_contract_mistral_response
    backend_contract_mistral_api.mock(
        side_effect=[
            response("Unit tests remain pending"),
            response("<summary>Working on the task</summary>"),
            response("Continued"),
            response("<summary>Still working</summary>"),
            response("Resumed"),
        ]
    )
    session = await backend_contract_persistent_connection.host.open_session()
    try:
        _ = [event async for event in session.act("Use ruff and run the unit tests")]
        assert await session.compact() == "Working on the task"
        _ = [event async for event in session.act("Use pytest directly instead")]
        assert await session.compact() == "Still working"
        session_id = session.session_id
    finally:
        await session.close()

    connection = await connect_backend_contract_host(
        session_options=SessionOptions(),
        capabilities=ClientCapabilities(),
        process_services=process_services,
    )
    try:
        resumed = await connection.host.resume_session(session_id)
        _ = [event async for event in resumed.act("Continue from where we stopped")]
    finally:
        await connection.host.close()

    calls = [
        call.request.content.decode() for call in backend_contract_mistral_api.calls
    ]
    assert "Previous task context" in calls[1]
    assert "Previous task context" in calls[2]
    assert "Use ruff and run the unit tests" in calls[2]
    assert "Unit tests remain pending" in calls[2]
    assert "Previous task context" in calls[4]
    assert "Use pytest directly instead" in calls[4]


def test_interruption_receipt_preserves_queue_identity_and_marks_unfinished_calls() -> (
    None
):
    state = PublicSessionState.model_validate({
        "event_id": 4,
        "session": {
            "id": "session",
            "status": {"type": "idle"},
            "created_at": 0,
            "updated_at": 4,
        },
        "turns": [
            {
                "id": "turn",
                "session_id": "session",
                "status": "interrupted",
                "started_at": 1,
                "completed_at": 4,
            }
        ],
        "history": [
            {
                "id": entry_id,
                "session_id": "session",
                "turn_id": "turn",
                "generation_status": "completed",
                "created_at": 1,
                "updated_at": 3,
                **data,
            }
            for entry_id, data in [
                (
                    "user",
                    {
                        "type": "message",
                        "role": "user",
                        "source": "turn_start",
                        "content": [{"type": "text", "text": "Verify with pytest"}],
                    },
                ),
                (
                    "steer",
                    {
                        "type": "message",
                        "role": "user",
                        "source": "turn_steer",
                        "content": [
                            {
                                "type": "text",
                                "text": "Updated requirement" + "\U0001f600" * 2000,
                            }
                        ],
                    },
                ),
                (
                    "unknown",
                    {
                        "type": "effect",
                        "title": "Command",
                        "tool_call_id": "build",
                        "detail": {
                            "kind": "tool",
                            "tool_name": "bash",
                            "display": {"summary": "Running", "status_text": "Running"},
                            "input": {"arguments": "private"},
                        },
                        "state": {"status": "cancelled", "reason": "interrupted"},
                    },
                ),
            ]
        ],
        "turn_queue": {
            "paused": True,
            "items": [
                {
                    "id": "queued",
                    "created_at": 3,
                    "entries": [
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": "queued prompt"}],
                        }
                    ],
                }
            ],
        },
    })

    assert continuity_marker(state) == "turn"
    live = interruption_receipt(state, "turn", previous_process=False)
    assert asdict(live) == {
        "turn_id": "turn",
        "tool_calls": {"build": "uncertain"},
        "tool_history_partial": False,
        "queued_item_ids": ["queued"],
        "queue_paused": True,
        "previous_process_queue_unavailable": False,
    }
    resumed = interruption_receipt(state, "turn", previous_process=True)
    context = task_checkpoint(state, None, receipt=resumed)
    assert context is not None
    assert len(context.encode()) <= 2048
    body = json.loads(context.split("\n", 1)[1])
    assert body["latest_user_request_or_steering"].startswith("Updated requirement")
    assert body["earlier_user_request"] == "Verify with pytest"
    assert body["uncertain_tool_call_ids"] == "build"
    assert body["previous_process_queue"] == "unavailable"
    assert "private" not in context
    assert "queued prompt" not in live.details()


@pytest.mark.parametrize(
    ("first_source", "expected"), [("turn_start", False), ("turn_steer", True)]
)
def test_interruption_receipt_marks_partial_history_only_mid_turn(
    first_source: str, expected: bool
) -> None:
    state = PublicSessionState.model_validate({
        "event_id": 1,
        "session": {
            "id": "session",
            "status": {"type": "idle"},
            "created_at": 0,
            "updated_at": 1,
        },
        "history_before_cursor": "older",
        "history": [
            {
                "id": "entry",
                "session_id": "session",
                "turn_id": "turn",
                "type": "message",
                "role": "user",
                "source": first_source,
                "content": [{"type": "text", "text": "Continue"}],
                "created_at": 1,
                "updated_at": 1,
                "generation_status": "completed",
            }
        ],
    })

    receipt = interruption_receipt(state, "turn", previous_process=False)

    assert receipt.tool_history_partial is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("session_api", [False, True], ids=["direct", "session_api"])
async def test_live_interrupt_receipt_keeps_queued_input(
    monkeypatch: pytest.MonkeyPatch,
    session_api: bool,
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
    backend_contract_persistent_config: None,
    process_services: ProcessServices,
) -> None:
    monkeypatch.setenv(SESSION_API_SWITCH, str(session_api).lower())
    runner = _BlockingRunner()
    backend_contract_mistral_api.mock(
        return_value=_tool_call(
            backend_contract_mistral_response, "echo", {"value": "private"}
        )
    )
    connection = await connect_backend_contract_host(
        session_options=SessionOptions(),
        capabilities=ClientCapabilities(),
        process_services=process_services,
        process=HarnessProcess(
            services=process_services, client_tools=_echo_tools(runner)
        ),
    )
    try:
        session = await connection.host.open_session()
        session_id = session.session_id

        async def consume() -> list[AppServerEvent]:
            return [event async for event in session.act("run a tool")]

        async with asyncio.TaskGroup() as tasks:
            turn = tasks.create_task(consume())
            await asyncio.wait_for(runner.called.wait(), timeout=5)
            queued = await session.enqueue("queued prompt")
            await session.interrupt()

        events = turn.result()

        def decode_receipt(event: ServerWarning) -> dict[str, object]:
            details = event.params.warning.details
            assert isinstance(details, dict)
            receipt = details["receipt"]
            assert isinstance(receipt, str)
            return json.loads(receipt)

        async def receipt() -> dict[str, object]:
            for event in events:
                if (
                    isinstance(event, ServerWarning)
                    and event.params.warning.code == "turn_interruption_receipt"
                ):
                    return decode_receipt(event)
            async for event in session.events():
                if (
                    isinstance(event, ServerWarning)
                    and event.params.warning.code == "turn_interruption_receipt"
                ):
                    return decode_receipt(event)
            raise AssertionError("interruption receipt missing")

        observed = await asyncio.wait_for(receipt(), timeout=5)
        assert observed["tool_calls"] == {"call-1": "uncertain"}
        assert observed["queued_item_ids"] == [queued.id]
        assert [item.id for item in (await session.read_turn_queue()).items] == [
            queued.id
        ]
        assert backend_contract_mistral_api.call_count == 1
        await session.close()
    finally:
        await connection.host.close()

    backend_contract_mistral_api.mock(
        return_value=backend_contract_mistral_response("Recovered")
    )
    reopened = await connect_backend_contract_host(
        session_options=SessionOptions(),
        capabilities=ClientCapabilities(),
        process_services=process_services,
    )
    try:
        resumed = await reopened.host.resume_session(session_id)
        assert (await resumed.read_turn_queue()).items == []
        _ = [event async for event in resumed.act("Check what happened")]
        request = backend_contract_mistral_api.calls[-1].request.content.decode()
        assert "previous_process_queue" in request
        assert "uncertain_tool_call_ids" in request
    finally:
        await reopened.host.close()
