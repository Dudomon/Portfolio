"""Graph state.

Values are JSON-compatible (domain models dumped with `mode="json"`), so every checkpoint
is plain data: readable in the SQLite file, independent of Python class paths, and safe to
deserialize with LangGraph's strict msgpack setting.

`visited`, `events` and `review_history` are append-only (reducer `operator.add`); all
other keys are overwritten by the node that returns them.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, NotRequired, TypedDict

EventKind = Literal["tool", "llm", "side_effect", "degraded"]


class Event(TypedDict):
    kind: EventKind
    name: str
    node: str
    detail: NotRequired[str]


class Failure(TypedDict):
    code: str
    message: str
    node: str


class ReconState(TypedDict, total=False):
    # input
    run_id: str
    raw_invoice: dict[str, Any]

    # documents
    invoice: dict[str, Any] | None
    supplier: dict[str, Any] | None
    duplicate_of: dict[str, Any] | None
    suspected_duplicates: list[dict[str, Any]]
    purchase_order: dict[str, Any] | None
    receipts: list[dict[str, Any]]
    invoiced_quantities: dict[str, str]

    # matching
    line_pairs: list[dict[str, Any]]
    discrepancies: list[dict[str, Any]]
    brief: dict[str, Any] | None

    # review and decision
    review_reasons: list[str]
    review_rounds: int
    review_history: Annotated[list[dict[str, Any]], operator.add]
    decision: Literal["approve", "reject"] | None
    decided_by: str | None
    payment: dict[str, Any] | None
    rejection: dict[str, Any] | None

    # control
    status: str
    failure: Failure | None
    steps: int
    visited: Annotated[list[str], operator.add]
    events: Annotated[list[Event], operator.add]
