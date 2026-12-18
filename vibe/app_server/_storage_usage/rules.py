"""Rules the storage estimates, the scan's offer and the removals share, so
a number or an offer never promises a removal that will not happen.

The estimates and the offer read the last scan; the removals apply the same
rule again to the disk at removal time.
"""

from __future__ import annotations

import os
from pathlib import Path
import re

from vibe.app_server._worktree_finished import (
    META_FILENAME,
    UNIFIED_DIR,
    meta_cwd,
    meta_worktree_paths,
    points_into,
    resolved,
)
from vibe.core.git.linked_worktree import (
    LinkedWorktreeInfo,
    inspect_linked_worktree,
    parse_gitdir_target,
)
from vibe.core.git.worktree.record import RESERVATION_GRACE_S, unattached_and_young
from vibe.core.trusted_folders import TrustedFoldersManager, TrustFileError

# A worktree bucket: ``<repo name>-<12 hex>``.
BUCKET_PATTERN = re.compile(r"^.+-[0-9a-f]{12}$")


def worktree_locked(admin_dir: Path) -> bool:
    return os.path.lexists(admin_dir / "locked")


def persisted_trust() -> TrustedFoldersManager:
    try:
        return TrustedFoldersManager.read_file()
    except (OSError, TrustFileError):
        return TrustedFoldersManager.from_decisions({"trusted": [], "untrusted": []})


__all__ = [
    "BUCKET_PATTERN",
    "META_FILENAME",
    "RESERVATION_GRACE_S",
    "UNIFIED_DIR",
    "LinkedWorktreeInfo",
    "inspect_linked_worktree",
    "meta_cwd",
    "meta_worktree_paths",
    "parse_gitdir_target",
    "persisted_trust",
    "points_into",
    "resolved",
    "unattached_and_young",
    "worktree_locked",
]
