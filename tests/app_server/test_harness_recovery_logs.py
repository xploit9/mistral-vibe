from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, cast

import pytest

from mistralai_vibe_local_harness.vibe import _runtime
from mistralai_vibe_local_harness.vibe._runtime import DurableSessionRuntime


def test_an_orphaned_process_is_logged_at_info_with_its_ids(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """*Prepare*: A Runtime of session s-1 and its process p-7, left orphaned.
    *Do*: Log the process's terminal state.
    *Assert*: One INFO line names both IDs; nothing at WARNING.
    """
    # Prepare
    runtime = SimpleNamespace(
        _logged_terminal_processes=set(), _store=SimpleNamespace(session_id="s-1")
    )
    process = SimpleNamespace(process_id="p-7", status="orphaned")

    # Do
    with caplog.at_level("INFO"):
        DurableSessionRuntime._log_terminal_process(
            cast(Any, runtime), cast(Any, process)
        )

    # Assert
    assert [(r.levelname, r.getMessage()) for r in caplog.records] == [
        ("INFO", "background_process.orphaned session=s-1 process=p-7")
    ]


def test_an_abandoned_reservation_is_logged_at_info_with_its_ids(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """*Prepare*: An idle Runtime of session s-1 whose store holds reservation c-3, marked to abandon.
    *Do*: Settle the reservations marked for restart.
    *Assert*: The reservation is failed and one INFO line names the session and the command.
    """
    # Prepare
    failed: list[str] = []
    store = SimpleNamespace(
        session_id="s-1",
        reservations_to_abandon_on_restart=lambda: (
            SimpleNamespace(client_command_id="c-3", reason="nothing will re-send"),
        ),
        fail_command=lambda command_id, _reason: failed.append(command_id),
    )
    runtime = SimpleNamespace(
        inspection=SimpleNamespace(pending_actions=()),
        _in_flight_commands={},
        _unanswered_commands={},
        _unadmitted_commands={},
        _cancelled_commands=set(),
        _store=store,
    )
    monkeypatch.setattr(_runtime, "add_recovery_failure", lambda **_: None)

    # Do
    with caplog.at_level("INFO"):
        asyncio.run(
            DurableSessionRuntime._abandon_reservations_marked_for_restart_locked(
                cast(Any, runtime)
            )
        )

    # Assert
    assert failed == ["c-3"]
    assert [(r.levelname, r.getMessage()) for r in caplog.records] == [
        ("INFO", "Unified session s-1 abandoned reservation c-3 nothing will re-send")
    ]
