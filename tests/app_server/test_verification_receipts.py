from __future__ import annotations

from datetime import UTC, datetime

from pydantic import ValidationError
import pytest

from vibe.app_server._verification_receipts import VerificationReceipt
from vibe.app_server.run_export import RunExport, RunLimits, RunOutcome


def test_old_exports_omit_optional_evidence_fields() -> None:
    now = datetime.now(UTC)
    export = RunExport(
        outcome=RunOutcome.FINISHED,
        vibe_version="0",
        started_at=now,
        ended_at=now,
        limits=RunLimits(),
    )

    saved = export.model_dump(mode="json")
    assert "verification_receipts" not in saved
    assert "approval_provenance" not in saved
    assert RunExport.model_validate(saved).verification_receipts is None


def _receipt() -> dict[str, object]:
    return {
        "gate_id": "leaf-1:G2",
        "exit_status": 0,
        "command_definition_digest": "a" * 64,
        "checked_tree_fingerprint": "b" * 64,
        "checked_at": "2026-12-03T07:00:00Z",
        "freshness": "matches",
    }


@pytest.mark.parametrize(
    ("status", "freshness"),
    [(0, "matches"), (1, "matches"), (None, "unknown"), (0, "stale")],
)
def test_receipt_keeps_freshness_separate_from_exit_status(
    status: int | None, freshness: str
) -> None:
    receipt = VerificationReceipt.model_validate({
        **_receipt(),
        "exit_status": status,
        "freshness": freshness,
    })

    assert receipt.exit_status == status
    assert receipt.freshness == freshness


@pytest.mark.parametrize(
    "field",
    [
        {"command": "sensitive command"},
        {"command_definition_digest": "raw command"},
        {"checked_tree_fingerprint": "not a digest"},
        {"checked_at": "2026-12-03T07:00:00"},
        {"exit_status": True},
        {"gate_id": "raw command"},
    ],
)
def test_receipt_refuses_malformed_and_freeform_fields(
    field: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        VerificationReceipt.model_validate({**_receipt(), **field})
