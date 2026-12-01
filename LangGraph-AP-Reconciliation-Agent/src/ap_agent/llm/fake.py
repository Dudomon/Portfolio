"""A deterministic, offline stand-in for a model.

It answers from `LLMRequest.payload` with simple scripted logic: token overlap for line
classification and templates for the reviewer brief. It exists so tests, the evaluation
suite and the demo run without a network or an API key. It is not a quality baseline:
scores obtained with it measure the graph and the rules, not a model.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any, Literal

from pydantic import BaseModel

from ap_agent.llm.base import Generation, LLMError, LLMRequest
from ap_agent.llm.tasks import (
    CLASSIFY_LINE,
    EXPLAIN_DISCREPANCIES,
    DiscrepancyNote,
    LineClassification,
    ReviewBrief,
    SupplierQuery,
)

_STOPWORDS = frozenset({"a", "an", "and", "the", "for", "of", "with", "x", "pcs", "pc", "per"})
_REJECT_CODES = frozenset(
    {
        "duplicate_invoice",
        "suspected_duplicate",
        "unknown_supplier",
        "supplier_blocked",
        "supplier_mismatch",
    }
)


def _tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[^0-9a-z]+", text.lower()) if t and t not in _STOPWORDS}


def _classify(payload: Mapping[str, Any]) -> LineClassification:
    wanted = _tokens(str(payload["description"]))
    scored: list[tuple[float, int]] = []
    for cand in payload["candidates"]:
        have = _tokens(f"{cand['description']} {cand.get('sku') or ''}")
        if not wanted or not have:
            continue
        overlap = len(wanted & have) / min(len(wanted), len(have))
        scored.append((overlap, int(cand["line_no"])))
    scored.sort(reverse=True)
    if not scored or scored[0][0] == 0:
        return LineClassification(
            po_line_no=None, confidence=0.9, rationale="No purchase-order line shares terms."
        )
    best, line_no = scored[0]
    runner_up = scored[1][0] if len(scored) > 1 else 0.0
    # A tie between two candidates makes the answer uncertain, as it would for a person.
    confidence = best / 2 if runner_up >= best else best
    return LineClassification(
        po_line_no=line_no,
        confidence=round(min(confidence, 0.99), 2),
        rationale=f"Shared terms with PO line {line_no} (overlap {best:.2f}).",
    )


def _explain(payload: Mapping[str, Any]) -> ReviewBrief:
    items = [d for d in payload["discrepancies"] if d["blocking"]] or payload["discrepancies"]
    codes = {d["code"] for d in items}
    if codes & _REJECT_CODES:
        action: Literal["approve", "reject", "query_supplier"] = "reject"
    elif codes:
        action = "query_supplier"
    else:
        action = "approve"
    notes = [DiscrepancyNote(code=d["code"], explanation=d["message"]) for d in items]
    summary = (
        f"Invoice {payload['invoice_number']} from {payload['supplier_name']} "
        f"({payload['total']} {payload['currency']}) has {len(items)} issue(s) that block "
        f"automatic approval: {', '.join(sorted(codes)) or 'none'}."
    )
    query = None
    if action != "approve":
        facts = "\n".join(f"- {d['message']}" for d in items)
        query = SupplierQuery(
            subject=f"Invoice {payload['invoice_number']}: clarification needed",
            body=(
                f"Dear {payload['supplier_name']},\n\n"
                f"we could not match invoice {payload['invoice_number']} against purchase "
                f"order {payload['po_number'] or '(none referenced)'}:\n{facts}\n\n"
                "Please confirm the figures or send a corrected invoice or credit note.\n\n"
                "Kind regards,\nAccounts Payable"
            ),
        )
    return ReviewBrief(
        summary=summary, notes=notes, recommended_action=action, supplier_query=query
    )


class FakeLLM:
    """Scripted model. `overrides` maps a task name to a function, for tests."""

    def __init__(
        self,
        overrides: Mapping[str, Callable[[LLMRequest], BaseModel]] | None = None,
    ) -> None:
        self._overrides = dict(overrides or {})
        self.calls: list[str] = []

    @property
    def model(self) -> str:
        return "fake-deterministic"

    def generate[T: BaseModel](self, request: LLMRequest, schema: type[T]) -> Generation[T]:
        self.calls.append(request.task)
        if request.task in self._overrides:
            raw: BaseModel = self._overrides[request.task](request)
        elif request.task == CLASSIFY_LINE:
            raw = _classify(request.payload)
        elif request.task == EXPLAIN_DISCREPANCIES:
            raw = _explain(request.payload)
        else:
            raise LLMError(f"FakeLLM has no script for task {request.task!r}")
        if not isinstance(raw, schema):
            raise LLMError(f"Scripted output for {request.task!r} is not a {schema.__name__}")
        return Generation(output=raw, model=self.model)


def failing_llm(message: str = "simulated provider outage") -> FakeLLM:
    """A fake whose every call fails, for testing degradation paths."""

    def _raise(_: LLMRequest) -> BaseModel:
        raise LLMError(message)

    return FakeLLM({CLASSIFY_LINE: _raise, EXPLAIN_DISCREPANCIES: _raise})
