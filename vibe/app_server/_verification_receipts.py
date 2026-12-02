"""Typed evidence supplied by an opt-in verification producer."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictInt

type EvidenceDigest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
type GateId = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")]


class VerificationReceipt(BaseModel):
    """A producer's claim about a check, including interrupted checks."""

    model_config = ConfigDict(extra="forbid")

    gate_id: GateId
    exit_status: Annotated[StrictInt, Field(ge=-(2**31), le=2**31 - 1)] | None
    command_definition_digest: EvidenceDigest
    checked_tree_fingerprint: EvidenceDigest
    checked_at: AwareDatetime
    freshness: Literal["matches", "stale", "unknown"]


__all__ = ["VerificationReceipt"]
