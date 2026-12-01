"""Golden scenarios: an invoice, a scripted reviewer and the expected outcome and trajectory."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ap_agent.domain import DiscrepancyCode, ReviewDecision
from ap_agent.graph import NODE_ORDER

Route = Literal["auto_approve", "auto_reject", "human_review", "failed"]
FinalStatus = Literal["approved", "rejected", "failed"]
_CALL_KINDS = ("tool", "llm", "side_effect", "degraded")


class Expected(BaseModel):
    model_config = ConfigDict(extra="forbid")

    route: Route
    """The agent's own decision on the first pass, before any human input."""
    final_status: FinalStatus
    discrepancies: list[tuple[DiscrepancyCode, bool]] = []
    """First-pass discrepancies as (code, blocking) pairs; compared as a set."""
    failure_code: str | None = None
    payment_released: bool


class Trajectory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    must_visit: list[str] = []
    must_not_visit: list[str] = []
    must_call: list[str] = []
    """Entries like `tool:get_purchase_order`, `llm:classify_line`, `side_effect:...`."""
    must_not_call: list[str] = []
    interrupts: int | None = None
    max_steps: int | None = None
    node_counts: dict[str, int] = {}

    @model_validator(mode="after")
    def _known_names(self) -> Trajectory:
        nodes = [*self.must_visit, *self.must_not_visit, *self.node_counts]
        unknown = [n for n in nodes if n not in NODE_ORDER]
        if unknown:
            raise ValueError(f"unknown node(s) {unknown}")
        for call in [*self.must_call, *self.must_not_call]:
            kind, _, name = call.partition(":")
            if kind not in _CALL_KINDS or not name:
                raise ValueError(f"call {call!r} must look like '<{'|'.join(_CALL_KINDS)}>:<name>'")
        return self


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9_]+$")
    description: str
    tags: list[str] = []
    invoice: dict[str, Any]
    review_script: list[ReviewDecision] = []
    expected: Expected
    trajectory: Trajectory = Trajectory()

    @field_validator("review_script")
    @classmethod
    def _bounded(cls, value: list[ReviewDecision]) -> list[ReviewDecision]:
        if len(value) > 5:  # noqa: PLR2004 - a scenario is a short story, not a stress test
            raise ValueError("review_script is limited to 5 decisions")
        return value


def load_scenarios(path: Path) -> list[Scenario]:
    scenarios: list[Scenario] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("//"):
            continue
        try:
            scenarios.append(Scenario.model_validate(json.loads(line)))
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
    ids = [s.id for s in scenarios]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"duplicate scenario ids: {sorted(duplicates)}")
    return scenarios


class Thresholds(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision_accuracy: float = Field(ge=0, le=1)
    final_status_accuracy: float = Field(ge=0, le=1)
    discrepancy_accuracy: float = Field(ge=0, le=1)
    trajectory_pass_rate: float = Field(ge=0, le=1)
    max_unexpected_payments: int = Field(ge=0)
    min_scenarios: int = Field(ge=1)


def load_thresholds(path: Path) -> Thresholds:
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    return Thresholds.model_validate(raw["gates"])
