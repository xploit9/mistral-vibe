"""Bounded approval counts containing only decision and source enums."""

from __future__ import annotations

from enum import StrEnum, auto
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt


class ApprovalSource(StrEnum):
    CONFIG = auto()
    USER = auto()
    BYPASS = auto()
    SMART = auto()
    NEVER = auto()
    HEADLESS = auto()


class ApprovalProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy_at_snapshot: Literal["ask", "accept_edits", "smart", "bypass"]
    execute: dict[ApprovalSource, NonNegativeInt] = Field(default_factory=dict)
    skip: dict[ApprovalSource, NonNegativeInt] = Field(default_factory=dict)
    filesystem_enforcement: bool | None = None
    network_enforcement: bool | None = None


__all__ = ["ApprovalProvenance", "ApprovalSource"]
