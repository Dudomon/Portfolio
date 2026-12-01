"""Matching tolerances, approval limits and agent budgets, loaded from a TOML file.

The policy is deliberately a file rather than code: finance owns these numbers, and a change
to them should be a reviewed diff that the evaluation suite runs against.
"""

from __future__ import annotations

import tomllib
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class MatchingPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    price_tolerance_pct: Decimal = Field(ge=0)
    """Maximum unit-price overcharge per line, as a percentage of the PO price."""
    price_tolerance_abs_per_line: Decimal = Field(ge=0)
    """Maximum overcharge amount per line (unit variance x quantity), in invoice currency."""
    quantity_tolerance_units: Decimal = Field(ge=0)
    """Units a line may be invoiced above the received-and-not-yet-invoiced quantity."""
    total_tolerance_abs: Decimal = Field(ge=0)
    """Rounding allowance when checking invoice arithmetic (lines vs subtotal vs total)."""
    description_min_confidence: float = Field(ge=0, le=1)
    """Minimum model confidence to accept a line pairing proposed by the LLM."""


class ApprovalPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    auto_approve_limit: Decimal = Field(ge=0)
    """Gross invoice total above which payment release always needs a human approval."""


class DuplicatePolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    suspect_same_amount_and_date: bool = True
    """Flag invoices from the same supplier with the same total and date but another number."""


class AgentPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_steps: int = Field(ge=1)
    """Node executions allowed per reconciliation, across all resumes."""
    max_review_rounds: int = Field(ge=1)
    """Human review rounds (edit -> re-match -> review) before the run is escalated."""


class Policy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    matching: MatchingPolicy
    approval: ApprovalPolicy
    duplicates: DuplicatePolicy
    agent: AgentPolicy


def load_policy(path: Path) -> Policy:
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    return Policy.model_validate(raw)
