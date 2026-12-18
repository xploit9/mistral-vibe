---
name: vibe-worker-verification
description: Verify a Vibe worker's changes and prepare an auditable handoff to its coordinator.
---

# Worker verification

Read the dispatch brief and its acceptance checks. If a session resumes or
compacts, read the brief and latest gate ledger again before continuing.

1. Inspect each check before running it and keep its working directory fixed.
2. Run the checks against the final changes and review the diff for regressions.
3. Record each exit status, the checked tree fingerprint when available, and
   any result the coordinator must verify separately.
4. Hand back the branch or artifact, check results, and the remaining blockers.

For an automated worker, use a deadline and `--output events --output-dir DIR`.
Settle the run from `run.finished` and the process exit code. Retain `export.json`
and any verification receipts alongside the delivered change.
