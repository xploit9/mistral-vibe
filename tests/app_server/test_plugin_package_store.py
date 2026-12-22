from __future__ import annotations

import os
from pathlib import Path
import time

from mistralai_vibe_local_harness.vibe.plugins import _store
from mistralai_vibe_local_harness.vibe.plugins._store import PluginPackageStore


def test_losing_a_publish_race_leaves_the_winner_and_no_leftover(
    tmp_path: Path,
) -> None:
    """*Prepare*: Another process publishes the same blob while this one writes it.
    *Do*: Publish it.
    *Assert*: No error, the winner's bytes stay, and ``tmp/`` is empty. Windows
        refuses to delete the loser's file while it is read-only.
    """
    store = PluginPackageStore(tmp_path)
    blob = tmp_path / "blobs" / "aa" / "aa11"

    def write(temporary: Path) -> None:
        temporary.write_bytes(b"same bytes")
        blob.write_bytes(b"same bytes")

    store._publish(blob, write, _store._BLOB_MODE)

    assert blob.read_bytes() == b"same bytes"
    assert list(store._tmp.iterdir()) == []


def test_a_stale_read_only_leftover_is_swept(tmp_path: Path) -> None:
    store = PluginPackageStore(tmp_path)
    store._tmp.mkdir(parents=True, exist_ok=True)
    leftover = store._tmp / "blob-left"
    leftover.write_bytes(b"x")
    stale = time.time() - _store.TEMPORARY_TTL_SECONDS - 60
    os.utime(leftover, (stale, stale))
    leftover.chmod(_store._BLOB_MODE)

    store._sweep_temporaries()

    assert not leftover.exists()
