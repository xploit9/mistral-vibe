from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
import json
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any, cast

import pytest

from mistralai_vibe_local_harness.vibe._storage import SessionLease
from vibe.app_server import _session_lease_poll
from vibe.app_server._session_lease_poll import (
    LeaseHolder,
    SharedSessionLeases,
    watch_session_leases,
)
from vibe.core.session import session_lease

SESSION_ID = "11111111-2222-3333-4444-555555555555"
OTHER_SESSION_ID = "66666666-7777-8888-9999-000000000000"
HOLD_LEASE = """
import sys
import time
from pathlib import Path
from mistralai_vibe_local_harness.vibe._storage import SessionLease

lease = SessionLease(Path(sys.argv[1]), sys.argv[2]).acquire()
print("held", flush=True)
sys.stdin.read()
"""
CAN_AWAIT_PROCESS_EXIT = sys.platform in {"linux", "darwin"}
pytestmark = pytest.mark.usefixtures("host_platform")


@pytest.fixture(autouse=True)
def _fast_poll(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_session_lease_poll, "_LEASE_POLL_S", 0.1)


def _poll_rarely(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_session_lease_poll, "_LEASE_POLL_S", 30.0)


async def _hold_lease_in_another_process(
    root: Path, session_id: str = SESSION_ID
) -> tuple[asyncio.subprocess.Process, int]:
    holder = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        HOLD_LEASE,
        str(root),
        session_id,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
    )
    assert holder.stdout is not None
    assert (await holder.stdout.readline()).strip() == b"held"
    diagnostic = root / "active" / f"{session_id}.lock.json"
    return holder, cast(
        int, json.loads(diagnostic.read_text(encoding="utf-8"))["process_id"]
    )


def _kill_holder(holder: asyncio.subprocess.Process, process_id: int) -> None:
    if os.name == "nt" and process_id != holder.pid:
        os.kill(process_id, signal.SIGTERM)
        return
    holder.kill()


@pytest.mark.asyncio
async def test_reports_held_leases_then_each_change(tmp_path: Path) -> None:
    holder, holder_pid = await _hold_lease_in_another_process(tmp_path)
    updates = watch_session_leases(tmp_path)
    try:
        assert await anext(updates) == {SESSION_ID: LeaseHolder(holder_pid)}

        lease = SessionLease(tmp_path, OTHER_SESSION_ID).acquire()
        try:
            assert await asyncio.wait_for(anext(updates), 5) == {
                OTHER_SESSION_ID: LeaseHolder(os.getpid())
            }
        finally:
            lease.release()
        assert await asyncio.wait_for(anext(updates), 5) == {OTHER_SESSION_ID: None}

        assert holder.stdin is not None
        holder.stdin.close()
        await holder.wait()
        assert await asyncio.wait_for(anext(updates), 5) == {SESSION_ID: None}
    finally:
        await updates.aclose()
        if holder.returncode is None:
            _kill_holder(holder, holder_pid)
            await holder.wait()


@pytest.mark.asyncio
async def test_removes_unheld_lease_files_and_keeps_foreign_files(
    tmp_path: Path,
) -> None:
    lease_dir = tmp_path / "active"
    lease_dir.mkdir()
    stale = [lease_dir / f"{SESSION_ID}.lock", lease_dir / f"{SESSION_ID}.lock.json"]
    foreign = [lease_dir / "not a session.lock", lease_dir / ".registry"]
    for path in [*stale, *foreign]:
        path.touch()
    updates = watch_session_leases(tmp_path)
    try:
        assert await anext(updates) == {}
    finally:
        await updates.aclose()

    assert [path.exists() for path in stale] == [False, False]
    assert [path.exists() for path in foreign] == [True, True]


@pytest.mark.asyncio
@pytest.mark.skipif(not CAN_AWAIT_PROCESS_EXIT, reason="no process exit notifications")
async def test_reports_a_holder_killed_without_releasing_and_removes_its_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _poll_rarely(monkeypatch)
    holder, holder_pid = await _hold_lease_in_another_process(tmp_path)
    lease = SessionLease(tmp_path, SESSION_ID)
    updates = watch_session_leases(tmp_path)
    try:
        assert await anext(updates) == {SESSION_ID: LeaseHolder(holder_pid)}

        _kill_holder(holder, holder_pid)
        await holder.wait()

        assert await asyncio.wait_for(anext(updates), 5) == {SESSION_ID: None}
    finally:
        await updates.aclose()

    assert not lease.path.exists()
    assert not lease.diagnostic_path.exists()


@pytest.mark.asyncio
async def test_rechecks_a_holder_whose_process_cannot_be_read(tmp_path: Path) -> None:
    holder, holder_pid = await _hold_lease_in_another_process(tmp_path)
    diagnostic = tmp_path / "active" / f"{SESSION_ID}.lock.json"
    diagnostic.write_text("not json", encoding="utf-8")
    updates = watch_session_leases(tmp_path)
    try:
        assert await anext(updates) == {SESSION_ID: LeaseHolder(None)}

        _kill_holder(holder, holder_pid)
        await holder.wait()

        assert await asyncio.wait_for(anext(updates), 5) == {SESSION_ID: None}
    finally:
        await updates.aclose()


@pytest.mark.asyncio
async def test_reports_a_new_holder_process_of_a_held_lease(tmp_path: Path) -> None:
    holder, holder_pid = await _hold_lease_in_another_process(tmp_path)
    bystander = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import sys; sys.stdin.read()",
        stdin=asyncio.subprocess.PIPE,
    )
    diagnostic = tmp_path / "active" / f"{SESSION_ID}.lock.json"
    updates = watch_session_leases(tmp_path)
    try:
        assert await anext(updates) == {SESSION_ID: LeaseHolder(holder_pid)}

        replacement = diagnostic.with_suffix(".tmp")
        replacement.write_text(
            json.dumps({"process_id": bystander.pid}), encoding="utf-8"
        )
        replacement.replace(diagnostic)

        assert await asyncio.wait_for(anext(updates), 5) == {
            SESSION_ID: LeaseHolder(bystander.pid)
        }
    finally:
        await updates.aclose()
        if holder.returncode is None:
            _kill_holder(holder, holder_pid)
            await holder.wait()
        assert bystander.stdin is not None
        bystander.stdin.close()
        await bystander.wait()


@pytest.mark.asyncio
async def test_reports_a_lease_taken_after_starting_without_a_lease_directory(
    tmp_path: Path,
) -> None:
    updates = watch_session_leases(tmp_path)
    try:
        assert await anext(updates) == {}

        lease = SessionLease(tmp_path, SESSION_ID).acquire()
        try:
            assert await asyncio.wait_for(anext(updates), 5) == {
                SESSION_ID: LeaseHolder(os.getpid())
            }
        finally:
            lease.release()
    finally:
        await updates.aclose()


@pytest.mark.asyncio
async def test_keeps_watching_after_a_failed_poll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sweep = _session_lease_poll.sweep_session_leases
    sweeps = 0
    warnings: list[str] = []
    infos: list[str] = []

    def failing(root: Path, **_: bool) -> dict[str, int | None]:
        nonlocal sweeps
        sweeps += 1
        if sweeps in {2, 3}:
            # A busy lock is routine with many sessions: no warning.
            raise BlockingIOError("lease directory busy")
        if sweeps in {4, 5}:
            raise PermissionError("lease directory unreadable")
        return sweep(root)

    monkeypatch.setattr(_session_lease_poll, "sweep_session_leases", failing)
    monkeypatch.setattr(_session_lease_poll, "_LEASE_POLL_S", 0.05)
    monkeypatch.setattr(_session_lease_poll, "_busy_reported", False)
    monkeypatch.setattr(
        _session_lease_poll.logger,
        "warning",
        lambda message, *_args, **_kwargs: warnings.append(message),
    )
    monkeypatch.setattr(
        _session_lease_poll.logger,
        "info",
        lambda message, *_args, **_kwargs: infos.append(message),
    )
    updates = watch_session_leases(tmp_path)
    try:
        assert await anext(updates) == {}

        lease = SessionLease(tmp_path, SESSION_ID).acquire()
        try:
            assert await asyncio.wait_for(anext(updates), 5) == {
                SESSION_ID: LeaseHolder(os.getpid())
            }
        finally:
            lease.release()
    finally:
        await updates.aclose()

    assert sweeps > 5
    assert warnings == ["Session lease poll failed"]
    assert infos == ["Session lease registry busy; polls retry quietly"]


HOLD_REGISTRY = """
import sys
from pathlib import Path
from vibe.core.session.session_lease import lease_directory_lock

with lease_directory_lock(Path(sys.argv[1])):
    print("held", flush=True)
    sys.stdin.read()
"""


@pytest.mark.asyncio
async def test_a_sweep_that_must_not_wait_fails_at_once_on_a_busy_registry(
    tmp_path: Path,
) -> None:
    """*Prepare*: Another process holds the lease registry's lock.
    *Do*: Sweep without waiting, then with the default wait.
    *Assert*: The first fails at once as busy; the second waits it out and reads the leases.
    """
    # Prepare
    (tmp_path / "active").mkdir()
    holder = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        HOLD_REGISTRY,
        str(tmp_path / "active"),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
    )
    assert holder.stdout is not None and holder.stdin is not None
    assert (await holder.stdout.readline()).strip() == b"held"

    # Do
    started = asyncio.get_running_loop().time()
    with pytest.raises(BlockingIOError):
        session_lease.sweep_session_leases(tmp_path, wait=False)
    elapsed = asyncio.get_running_loop().time() - started
    waiting = asyncio.create_task(
        asyncio.to_thread(session_lease.sweep_session_leases, tmp_path)
    )
    await asyncio.sleep(0.3)
    holder.stdin.close()
    await holder.wait()

    # Assert
    assert elapsed < 0.5
    assert await asyncio.wait_for(waiting, 15) == {}


@pytest.mark.asyncio
async def test_only_the_first_read_waits_for_a_busy_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """*Prepare*: A sweep that records whether it was asked to wait, and whose
        holder changes each time so every poll reports.
    *Do*: Read the first snapshot and three polls.
    *Assert*: The first read waits; no poll does.
    """
    # Prepare
    waits: list[bool] = []

    def sweep(_root: Path, *, wait: bool = True) -> dict[str, int | None]:
        waits.append(wait)
        return {SESSION_ID: len(waits)}

    monkeypatch.setattr(_session_lease_poll, "sweep_session_leases", sweep)
    updates = watch_session_leases(tmp_path)

    # Do
    try:
        for _ in range(4):
            await asyncio.wait_for(anext(updates), 5)
    finally:
        await updates.aclose()

    # Assert
    assert waits == [True, False, False, False]


@pytest.mark.asyncio
async def test_a_skipped_poll_retries_before_a_full_period(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """*Prepare*: A sweep that finds the registry busy on the first poll only.
    *Do*: Read the first snapshot and the poll that reports a holder.
    *Assert*: The retry after the busy round came well inside a poll period.
    """
    # Prepare
    monkeypatch.setattr(_session_lease_poll, "_LEASE_POLL_S", 0.1)
    monkeypatch.setattr(_session_lease_poll, "_BUSY_RETRY_S", 0.05, raising=False)
    calls: list[float] = []

    def sweep(_root: Path, *, wait: bool = True) -> dict[str, int | None]:
        calls.append(time.monotonic())
        if len(calls) == 2:
            monkeypatch.setattr(_session_lease_poll, "_LEASE_POLL_S", 30.0)
            raise BlockingIOError("lease directory busy")
        return {SESSION_ID: 1} if len(calls) > 2 else {}

    monkeypatch.setattr(_session_lease_poll, "sweep_session_leases", sweep)
    updates = watch_session_leases(tmp_path)

    # Do
    try:
        for _ in range(2):
            await asyncio.wait_for(anext(updates), 5)
    finally:
        await updates.aclose()

    # Assert
    assert len(calls) == 3
    assert calls[2] - calls[1] < 5.0


HOLD_REGISTRY_BRIEFLY = """
import sys
import time
from pathlib import Path
from vibe.core.session.session_lease import lease_directory_lock

with lease_directory_lock(Path(sys.argv[1])):
    print("held", flush=True)
    time.sleep(0.2)
"""


@pytest.mark.asyncio
async def test_a_waiting_open_takes_the_registry_soon_after_it_is_freed(
    tmp_path: Path,
) -> None:
    """*Prepare*: Another process holds the lease registry's lock for 0.2 s.
    *Do*: Open a session lease meanwhile, waiting as an open does.
    *Assert*: The open finishes well before msvcrt's one-second retry.
    """
    # Prepare
    (tmp_path / "active").mkdir()
    holder = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        HOLD_REGISTRY_BRIEFLY,
        str(tmp_path / "active"),
        stdout=asyncio.subprocess.PIPE,
    )
    assert holder.stdout is not None
    assert (await holder.stdout.readline()).strip() == b"held"

    # Do
    started = asyncio.get_running_loop().time()
    lease = await asyncio.to_thread(
        session_lease.SessionLease(tmp_path, SESSION_ID).acquire
    )
    elapsed = asyncio.get_running_loop().time() - started
    lease.release()
    await holder.wait()

    # Assert
    assert elapsed < 0.8


@pytest.mark.asyncio
async def test_starts_empty_when_the_first_poll_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sweep = _session_lease_poll.sweep_session_leases
    sweeps = 0

    def failing_first(root: Path, **_: bool) -> dict[str, int | None]:
        nonlocal sweeps
        sweeps += 1
        if sweeps == 1:
            raise BlockingIOError("lease directory busy")
        return sweep(root)

    monkeypatch.setattr(_session_lease_poll, "sweep_session_leases", failing_first)
    lease = SessionLease(tmp_path, SESSION_ID).acquire()
    updates = watch_session_leases(tmp_path)
    try:
        assert await anext(updates) == {}
        assert await asyncio.wait_for(anext(updates), 5) == {
            SESSION_ID: LeaseHolder(os.getpid())
        }
    finally:
        await updates.aclose()
        lease.release()


@pytest.mark.asyncio
async def test_initial_busy_poll_retries_before_a_full_period(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sweep = _session_lease_poll.sweep_session_leases
    sweeps = 0

    def busy_first(root: Path, **_: bool) -> dict[str, int | None]:
        nonlocal sweeps
        sweeps += 1
        if sweeps == 1:
            raise BlockingIOError("lease directory busy")
        return sweep(root)

    monkeypatch.setattr(_session_lease_poll, "sweep_session_leases", busy_first)
    monkeypatch.setattr(_session_lease_poll, "_LEASE_POLL_S", 30.0)
    monkeypatch.setattr(_session_lease_poll, "_BUSY_RETRY_S", 0.05)
    monkeypatch.setattr(_session_lease_poll, "_busy_reported", False)
    lease = SessionLease(tmp_path, SESSION_ID).acquire()
    updates = watch_session_leases(tmp_path)
    try:
        assert await anext(updates) == {}
        assert await asyncio.wait_for(anext(updates), 5.0) == {
            SESSION_ID: LeaseHolder(os.getpid())
        }
    finally:
        await updates.aclose()
        lease.release()

    assert sweeps == 2


@pytest.mark.asyncio
async def test_lease_file_changes_do_not_trigger_a_recheck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _poll_rarely(monkeypatch)
    lease = SessionLease(tmp_path, SESSION_ID).acquire()
    updates = watch_session_leases(tmp_path)
    directory_locks = 0
    directory_lock = session_lease.lease_directory_lock

    def counted(directory: Path, **kwargs: bool) -> Any:
        nonlocal directory_locks
        directory_locks += 1
        return directory_lock(directory, **kwargs)

    try:
        assert await anext(updates) == {SESSION_ID: LeaseHolder(os.getpid())}
        monkeypatch.setattr(session_lease, "lease_directory_lock", counted)

        for _ in range(5):
            lease.diagnostic_path.write_bytes(lease.diagnostic_path.read_bytes())
            await asyncio.sleep(0.05)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(anext(updates), 0.5)
        rechecks = directory_locks
    finally:
        await updates.aclose()
        lease.release()

    assert rechecks == 0


@pytest.mark.asyncio
async def test_rechecks_a_holder_whose_diagnostic_names_another_live_process(
    tmp_path: Path,
) -> None:
    holder, holder_pid = await _hold_lease_in_another_process(tmp_path)
    bystander = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import sys; sys.stdin.read()",
        stdin=asyncio.subprocess.PIPE,
    )
    diagnostic = tmp_path / "active" / f"{SESSION_ID}.lock.json"
    diagnostic.write_text(json.dumps({"process_id": bystander.pid}), encoding="utf-8")
    updates = watch_session_leases(tmp_path)
    try:
        assert await anext(updates) == {SESSION_ID: LeaseHolder(bystander.pid)}

        _kill_holder(holder, holder_pid)
        await holder.wait()

        assert await asyncio.wait_for(anext(updates), 5) == {SESSION_ID: None}
    finally:
        await updates.aclose()
        assert bystander.stdin is not None
        bystander.stdin.close()
        await bystander.wait()


@pytest.mark.asyncio
async def test_does_not_spin_on_a_holder_this_process_cannot_see(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def invisible(_pid: int) -> None:
        raise ProcessLookupError

    _poll_rarely(monkeypatch)
    reads = 0
    read_holders = _session_lease_poll._read_held_leases

    def counted(*args: Any, **kwargs: Any) -> Any:
        nonlocal reads
        reads += 1
        return read_holders(*args, **kwargs)

    monkeypatch.setattr(_session_lease_poll, "_process_exit_descriptor", invisible)
    monkeypatch.setattr(_session_lease_poll, "_read_held_leases", counted)
    lease = SessionLease(tmp_path, SESSION_ID).acquire()
    updates = watch_session_leases(tmp_path)
    try:
        assert await anext(updates) == {SESSION_ID: LeaseHolder(os.getpid())}
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(anext(updates), 0.5)
    finally:
        await updates.aclose()
        lease.release()

    assert reads <= 3


@pytest.mark.skipif(sys.platform != "linux", reason="pidfd_open is Linux-only")
def test_process_exit_descriptor_falls_back_to_syscall(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Some python-build-standalone 3.14 builds ship no os.pidfd_open; the
    # ctypes syscall fallback must still yield a usable pidfd.
    monkeypatch.delattr(os, "pidfd_open", raising=False)
    watched = _session_lease_poll._process_exit_descriptor(os.getpid())
    assert watched is not None
    descriptor, close = watched
    try:
        os.fstat(descriptor)
    finally:
        close()
    with pytest.raises(ProcessLookupError):
        _session_lease_poll._process_exit_descriptor(1 << 30)


@pytest.mark.asyncio
async def test_channels_watching_one_root_share_one_poll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    polls: list[Path] = []
    watch = _session_lease_poll.watch_session_leases

    def counted_watch(root: Path) -> AsyncGenerator[dict[str, LeaseHolder | None]]:
        polls.append(root)
        return watch(root)

    monkeypatch.setattr(_session_lease_poll, "watch_session_leases", counted_watch)
    leases = SharedSessionLeases()
    first = leases.watch(tmp_path)
    second = leases.watch(tmp_path)
    try:
        assert await anext(first) == {}
        assert await anext(second) == {}

        lease = SessionLease(tmp_path, SESSION_ID).acquire()
        try:
            expected = {SESSION_ID: LeaseHolder(os.getpid())}
            assert await asyncio.wait_for(anext(first), 5) == expected
            assert await asyncio.wait_for(anext(second), 5) == expected
            late = leases.watch(tmp_path)
            try:
                assert await anext(late) == expected
            finally:
                await late.aclose()
        finally:
            lease.release()
    finally:
        await first.aclose()
        await second.aclose()
    assert polls == [tmp_path]

    again = leases.watch(tmp_path)
    try:
        assert await anext(again) == {}
    finally:
        await again.aclose()
        await leases.close()
    assert polls == [tmp_path, tmp_path]


@pytest.mark.asyncio
async def test_a_watcher_after_a_failed_poll_starts_a_new_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    polls: list[int] = []
    fail = asyncio.Event()

    async def failing_then_working(
        _root: Path,
    ) -> AsyncGenerator[dict[str, LeaseHolder | None]]:
        polls.append(len(polls))
        yield {}
        if len(polls) == 1:
            await fail.wait()
            raise RuntimeError("poll failed")

    monkeypatch.setattr(
        _session_lease_poll, "watch_session_leases", failing_then_working
    )
    leases = SharedSessionLeases()
    first, lingering = leases.watch(tmp_path), leases.watch(tmp_path)
    assert await anext(first) == {}
    assert await anext(lingering) == {}
    fail.set()
    with pytest.raises(RuntimeError, match="poll failed"):
        await asyncio.wait_for(anext(first), 5)
    # ``lingering`` has not read the failure yet, so the failed poll stays listed.
    fresh = leases.watch(tmp_path)
    try:
        assert await asyncio.wait_for(anext(fresh), 5) == {}
    finally:
        await fresh.aclose()
        await lingering.aclose()
        await leases.close()
    assert polls == [0, 1]


@pytest.mark.asyncio
async def test_closing_the_leases_ends_a_live_subscription(tmp_path: Path) -> None:
    leases = SharedSessionLeases()
    watcher = leases.watch(tmp_path)
    assert await anext(watcher) == {}
    pending = asyncio.ensure_future(anext(watcher))
    await asyncio.sleep(0)

    await leases.close()

    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(pending, 5)
