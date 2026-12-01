"""Node implementations and the wrapper that gives every node the same guarantees.

The wrapper (`make_node`) adds, uniformly:

- a step budget that survives resumes (`steps` is in the checkpointed state, unlike
  LangGraph's per-invocation `recursion_limit`, which is kept only as a backstop);
- `visited` and `events` bookkeeping, which the trajectory evaluation reads;
- a tracing span and a structured log line per node;
- conversion of exceptions into an explicit `failed` state, so a run never ends in an
  unknown condition. LangGraph's interrupt exception is re-raised untouched.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Protocol

from langgraph.errors import GraphBubbleUp, is_invalid_resume
from langgraph.types import interrupt
from pydantic import BaseModel

from ap_agent.domain import (
    Discrepancy,
    DiscrepancyCode,
    GoodsReceipt,
    Invoice,
    InvoiceEdits,
    InvoiceLine,
    LinePair,
    PurchaseOrder,
    RegisteredInvoice,
    ReviewAction,
    ReviewDecision,
    RunStatus,
    Supplier,
)
from ap_agent.graph.state import Event, EventKind, Failure, ReconState
from ap_agent.llm.base import LLMError, LLMProvider, LLMRequest
from ap_agent.llm.tasks import (
    LineClassification,
    ReviewBrief,
    classify_line_request,
    explain_request,
)
from ap_agent.matching import (
    accept_llm_pairing,
    check_arithmetic,
    check_documents,
    find_duplicates,
    has_blocking,
    match_lines,
    pair_by_rules,
    received_quantities,
)
from ap_agent.normalize import InvoiceFormatError, normalize_invoice
from ap_agent.policy import Policy
from ap_agent.repository import DuplicatePaymentError, Repository
from ap_agent.tracing import Tracer

logger = logging.getLogger("ap_agent.graph")

Update = dict[str, Any]
AUTO = "auto"


@dataclass(frozen=True)
class Deps:
    repo: Repository
    llm: LLMProvider
    policy: Policy
    tracer: Tracer


class NodeFailedError(Exception):
    """Raised inside a node to end the run in a `failed` state with a specific code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class NodeContext:
    deps: Deps
    run_id: str
    node: str
    events: list[Event] = field(default_factory=list)

    def _record(self, kind: EventKind, name: str, detail: str | None = None) -> None:
        event: Event = {"kind": kind, "name": name, "node": self.node}
        if detail:
            event["detail"] = detail
        self.events.append(event)

    def tool[R](self, name: str, fn: Callable[..., R], /, **kwargs: Any) -> R:
        """Run a read-only repository tool, traced and recorded for trajectory checks."""
        with self.deps.tracer.observe("tool", name, input=_jsonable(kwargs)) as obs:
            result = fn(**kwargs)
            obs.update(output=_jsonable(result))
        self._record("tool", name)
        logger.info("tool.call", extra={"run_id": self.run_id, "node": self.node, "tool": name})
        return result

    def side_effect[R](self, name: str, fn: Callable[..., R], /, **kwargs: Any) -> R:
        with self.deps.tracer.observe("tool", name, input=_jsonable(kwargs)) as obs:
            result = fn(**kwargs)
            obs.update(output=_jsonable(result))
        self._record("side_effect", name)
        logger.info("side_effect", extra={"run_id": self.run_id, "node": self.node, "effect": name})
        return result

    def llm[T: BaseModel](self, request: LLMRequest, schema: type[T]) -> T:
        llm = self.deps.llm
        with self.deps.tracer.observe(
            "generation",
            f"llm.{request.task}",
            input=[
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
            model=llm.model,
        ) as obs:
            try:
                generation = llm.generate(request, schema)
            except LLMError as exc:
                obs.update(level="ERROR", status_message=str(exc))
                self._record("degraded", request.task, str(exc))
                logger.warning(
                    "llm.error",
                    extra={"run_id": self.run_id, "node": self.node, "task": request.task},
                )
                raise
            usage = {
                k: v
                for k, v in (
                    ("input", generation.input_tokens),
                    ("output", generation.output_tokens),
                )
                if v is not None
            }
            obs.update(
                output=generation.output.model_dump(mode="json"),
                model=generation.model,
                usage_details=usage or None,
            )
        self._record("llm", request.task)
        logger.info(
            "llm.call", extra={"run_id": self.run_id, "node": self.node, "task": request.task}
        )
        return generation.output


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, Decimal):
        return str(value)
    return value


def _dump(model: BaseModel | None) -> dict[str, Any] | None:
    return model.model_dump(mode="json") if model is not None else None


def _failure(code: str, message: str, node: str) -> Update:
    failure: Failure = {"code": code, "message": message, "node": node}
    return {"status": RunStatus.FAILED.value, "failure": failure}


NodeFn = Callable[[ReconState, NodeContext], Update]


class GraphNode(Protocol):
    """What LangGraph calls: a function of the state, with the parameter named `state`."""

    def __call__(self, state: ReconState) -> Update: ...


def make_node(name: str, fn: NodeFn, deps: Deps) -> GraphNode:
    def run(state: ReconState) -> Update:
        run_id = state["run_id"]
        steps = state.get("steps", 0) + 1
        base: Update = {"steps": steps, "visited": [name]}
        if steps > deps.policy.agent.max_steps and name != "finalize":
            logger.error("node.budget_exceeded", extra={"run_id": run_id, "node": name})
            return base | _failure(
                "step_budget_exceeded",
                f"Step budget of {deps.policy.agent.max_steps} node executions exhausted.",
                name,
            )

        ctx = NodeContext(deps=deps, run_id=run_id, node=name)
        started = time.perf_counter()
        bubble: GraphBubbleUp | None = None
        with deps.tracer.observe("span", f"node.{name}", metadata={"run_id": run_id}) as obs:
            try:
                update = fn(state, ctx)
            except GraphBubbleUp as exc:
                # An interrupt: not an error. Close the span cleanly and re-raise outside it.
                obs.update(status_message="interrupted for human review")
                bubble = exc
                update = {}
            except NodeFailedError as exc:
                update = _failure(exc.code, str(exc), name)
            except Exception as exc:
                if is_invalid_resume(exc):
                    # A malformed review decision must not end the run: LangGraph saves
                    # nothing, so the interrupt stays pending and can be answered again.
                    raise
                logger.exception("node.error", extra={"run_id": run_id, "node": name})
                update = _failure("internal_error", f"{type(exc).__name__}: {exc}", name)
            if update.get("status") == RunStatus.FAILED.value:
                obs.update(level="ERROR", status_message=str(update.get("failure")))
        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        if bubble is not None:
            logger.info(
                "node.interrupted",
                extra={"run_id": run_id, "node": name, "duration_ms": duration_ms},
            )
            raise bubble
        logger.info(
            "node.completed",
            extra={
                "run_id": run_id,
                "node": name,
                "step": steps,
                "duration_ms": duration_ms,
                "status": update.get("status", RunStatus.RUNNING.value),
            },
        )
        return base | update | {"events": ctx.events}

    run.__name__ = name
    return run


# ----------------------------------------------------------------------------- state access


def _invoice(state: ReconState) -> Invoice:
    raw = state.get("invoice")
    if raw is None:
        raise NodeFailedError("invalid_state", "No normalised invoice in state.")
    return Invoice.model_validate(raw)


def _supplier(state: ReconState) -> Supplier | None:
    raw = state.get("supplier")
    return Supplier.model_validate(raw) if raw else None


def _po(state: ReconState) -> PurchaseOrder | None:
    raw = state.get("purchase_order")
    return PurchaseOrder.model_validate(raw) if raw else None


def _discrepancies(state: ReconState) -> list[Discrepancy]:
    return [Discrepancy.model_validate(d) for d in state.get("discrepancies", [])]


def _pairs(state: ReconState) -> list[LinePair]:
    return [LinePair.model_validate(p) for p in state.get("line_pairs", [])]


# ----------------------------------------------------------------------------- nodes


def ingest(state: ReconState, ctx: NodeContext) -> Update:
    try:
        invoice = normalize_invoice(state["raw_invoice"])
    except InvoiceFormatError as exc:
        raise NodeFailedError("invalid_invoice", str(exc)) from exc
    return {
        "invoice": _dump(invoice),
        "status": RunStatus.RUNNING.value,
        "review_rounds": state.get("review_rounds", 0),
    }


def resolve_supplier(state: ReconState, ctx: NodeContext) -> Update:
    invoice = _invoice(state)
    supplier = ctx.tool(
        "get_supplier_by_vat", ctx.deps.repo.get_supplier_by_vat, vat_id=invoice.supplier_vat_id
    )
    return {"supplier": _dump(supplier)}


def check_duplicate(state: ReconState, ctx: NodeContext) -> Update:
    invoice = _invoice(state)
    supplier = _supplier(state)
    if supplier is None:
        # Unknown supplier: there is no history to compare against. Flagged in `match`.
        return {"duplicate_of": None, "suspected_duplicates": []}
    registered: list[RegisteredInvoice] = ctx.tool(
        "find_registered_invoices",
        ctx.deps.repo.find_registered_invoices,
        supplier_id=supplier.supplier_id,
    )
    exact, suspects = find_duplicates(
        invoice,
        supplier.supplier_id,
        registered,
        suspect_same_amount_and_date=ctx.deps.policy.duplicates.suspect_same_amount_and_date,
    )
    update: Update = {
        "duplicate_of": _dump(exact),
        "suspected_duplicates": [s.model_dump(mode="json") for s in suspects],
    }
    if exact is not None:
        update["discrepancies"] = [
            Discrepancy(
                code=DiscrepancyCode.DUPLICATE_INVOICE,
                blocking=True,
                message=f"Invoice {exact.invoice_number} from this supplier was already "
                f"approved (run {exact.run_id}).",
                expected=exact.invoice_number,
                actual=invoice.invoice_number,
            ).model_dump(mode="json")
        ]
    return update


def fetch_documents(state: ReconState, ctx: NodeContext) -> Update:
    invoice = _invoice(state)
    repo = ctx.deps.repo
    po: PurchaseOrder | None = None
    receipts: list[GoodsReceipt] = []
    invoiced: dict[int, Decimal] = {}
    if invoice.po_number:
        po = ctx.tool("get_purchase_order", repo.get_purchase_order, po_number=invoice.po_number)
    if po is not None:
        receipts = ctx.tool("get_goods_receipts", repo.get_goods_receipts, po_number=po.po_number)
        invoiced = ctx.tool(
            "get_invoiced_quantities",
            repo.get_invoiced_quantities,
            po_number=po.po_number,
            exclude_run_id=ctx.run_id,
        )
    return {
        "purchase_order": _dump(po),
        "receipts": [r.model_dump(mode="json") for r in receipts],
        "invoiced_quantities": {str(k): str(v) for k, v in invoiced.items()},
        "line_pairs": [],
    }


def pair_lines(state: ReconState, ctx: NodeContext) -> Update:
    invoice = _invoice(state)
    po = _po(state)
    if po is None:
        raise NodeFailedError("invalid_state", "pair_lines reached without a purchase order.")
    pairs, unresolved = pair_by_rules(invoice, po)
    for index in unresolved:
        line = invoice.lines[index - 1]
        try:
            proposal = ctx.llm(classify_line_request(line, po), LineClassification)
        except LLMError:
            # Degrade safely: an unpaired line is a blocking discrepancy -> human review.
            pairs.append(
                LinePair(
                    invoice_line=index,
                    po_line_no=None,
                    method="none",
                    rationale="model unavailable",
                )
            )
            continue
        accepted = accept_llm_pairing(
            po, proposal.po_line_no, proposal.confidence, ctx.deps.policy.matching
        )
        pairs.append(
            LinePair(
                invoice_line=index,
                po_line_no=proposal.po_line_no if accepted else None,
                method="llm" if accepted else "none",
                confidence=proposal.confidence,
                rationale=proposal.rationale,
            )
        )
    pairs.sort(key=lambda p: p.invoice_line)
    return {"line_pairs": [p.model_dump(mode="json") for p in pairs]}


def match(state: ReconState, ctx: NodeContext) -> Update:
    invoice = _invoice(state)
    supplier = _supplier(state)
    po = _po(state)
    receipts = [GoodsReceipt.model_validate(r) for r in state.get("receipts", [])]
    policy = ctx.deps.policy.matching

    found: list[Discrepancy] = check_arithmetic(invoice, policy)
    found.extend(
        Discrepancy(
            code=DiscrepancyCode.SUSPECTED_DUPLICATE,
            blocking=True,
            message=f"Invoice {prior['invoice_number']} from the same supplier has the same "
            f"date and total ({prior['total']} {prior['currency']}).",
            expected=prior["invoice_number"],
            actual=invoice.invoice_number,
        )
        for prior in state.get("suspected_duplicates", [])
    )
    found.extend(check_documents(invoice, supplier, po, receipts))
    if po is not None:
        invoiced = {int(k): Decimal(v) for k, v in state.get("invoiced_quantities", {}).items()}
        found.extend(
            match_lines(invoice, po, _pairs(state), received_quantities(receipts), invoiced, policy)
        )

    blocking = sorted({d.code.value for d in found if d.blocking})
    reasons = list(blocking)
    if invoice.total > ctx.deps.policy.approval.auto_approve_limit:
        reasons.append("approval_limit")
    return {
        "discrepancies": [d.model_dump(mode="json") for d in found],
        "review_reasons": reasons,
    }


def explain(state: ReconState, ctx: NodeContext) -> Update:
    invoice = _invoice(state)
    discrepancies = _discrepancies(state)
    try:
        brief = ctx.llm(explain_request(invoice, invoice.po_number, discrepancies), ReviewBrief)
    except LLMError:
        # The brief is a convenience for the reviewer; the review happens without it.
        return {"brief": None}
    return {"brief": _dump(brief)}


def human_review(state: ReconState, ctx: NodeContext) -> Update:
    """Pause for a reviewer. Nothing before `interrupt` has side effects: on resume
    LangGraph re-executes this node from the top."""
    invoice = _invoice(state)
    supplier = _supplier(state)
    rounds = state.get("review_rounds", 0)
    payload = {
        "run_id": ctx.run_id,
        "invoice_number": invoice.invoice_number,
        "supplier": supplier.name if supplier else invoice.supplier_name,
        "po_number": invoice.po_number,
        "total": str(invoice.total),
        "currency": invoice.currency,
        "reasons": state.get("review_reasons", []),
        "discrepancies": [d for d in state.get("discrepancies", []) if d["blocking"]],
        "brief": state.get("brief"),
        "review_round": rounds + 1,
        "max_review_rounds": ctx.deps.policy.agent.max_review_rounds,
        "allowed_actions": [a.value for a in ReviewAction],
    }
    decision: ReviewDecision = interrupt(payload, response_schema=ReviewDecision)

    record = {
        "round": rounds + 1,
        "action": decision.action.value,
        "reviewer": decision.reviewer,
        "comment": decision.comment,
        "reasons": payload["reasons"],
    }
    base: Update = {"review_history": [record], "review_rounds": rounds + 1}
    if decision.action == ReviewAction.APPROVE:
        return base | {"decision": "approve", "decided_by": decision.reviewer}
    if decision.action == ReviewAction.REJECT:
        return base | {"decision": "reject", "decided_by": decision.reviewer}

    if rounds + 1 >= ctx.deps.policy.agent.max_review_rounds:
        raise NodeFailedError(
            "review_limit_exceeded",
            f"{rounds + 1} review rounds without approval or rejection; escalate manually.",
        )
    edited = apply_edits(invoice, decision.edits or InvoiceEdits())
    return base | {
        "invoice": _dump(edited),
        "decision": None,
        "decided_by": None,
        "brief": None,
    }


def apply_edits(invoice: Invoice, edits: InvoiceEdits) -> Invoice:
    lines = list(invoice.lines)
    for edit in edits.lines:
        if not 1 <= edit.invoice_line <= len(lines):
            raise NodeFailedError("invalid_edit", f"Invoice has no line {edit.invoice_line}.")
        old = lines[edit.invoice_line - 1]
        quantity = edit.quantity if edit.quantity is not None else old.quantity
        unit_price = edit.unit_price if edit.unit_price is not None else old.unit_price
        lines[edit.invoice_line - 1] = InvoiceLine(
            description=old.description,
            sku=old.sku,
            quantity=quantity,
            unit_price=unit_price,
            amount=(quantity * unit_price).quantize(Decimal("0.01")),
            po_line_no=edit.po_line_no if edit.po_line_no is not None else old.po_line_no,
        )
    subtotal = sum((ln.amount for ln in lines), Decimal(0))
    # Tax is scaled with the subtotal: a reviewer edit models an agreed credit note.
    tax = (
        (invoice.tax * subtotal / invoice.subtotal).quantize(Decimal("0.01"))
        if invoice.subtotal
        else invoice.tax
    )
    changed_lines = bool(edits.lines)
    return invoice.model_copy(
        update={
            "po_number": edits.po_number.upper() if edits.po_number else invoice.po_number,
            "lines": tuple(lines),
            "subtotal": subtotal if changed_lines else invoice.subtotal,
            "tax": tax if changed_lines else invoice.tax,
            "total": subtotal + tax if changed_lines else invoice.total,
        }
    )


def release_payment(state: ReconState, ctx: NodeContext) -> Update:
    invoice = _invoice(state)
    supplier = _supplier(state)
    decided_by = state.get("decided_by") or AUTO
    discrepancies = _discrepancies(state)
    limit = ctx.deps.policy.approval.auto_approve_limit

    # Defence in depth: routing already enforces these, the side effect enforces them again.
    if decided_by == AUTO and (invoice.total > limit or has_blocking(discrepancies)):
        raise NodeFailedError(
            "approval_required",
            "Payment release without human approval is not allowed for this invoice.",
        )
    if supplier is None or supplier.status != "active":
        raise NodeFailedError("supplier_not_payable", "Supplier is unknown or blocked; cannot pay.")

    try:
        record = ctx.side_effect(
            "release_payment",
            ctx.deps.repo.release_payment,
            idempotency_key=f"pay:{ctx.run_id}",
            run_id=ctx.run_id,
            supplier_id=supplier.supplier_id,
            invoice=invoice,
            line_pairs=_pairs(state),
            approved_by=decided_by,
        )
    except DuplicatePaymentError as exc:
        raise NodeFailedError("duplicate_payment_blocked", str(exc)) from exc
    return {
        "payment": _dump(record),
        "decision": "approve",
        "decided_by": decided_by,
        "status": RunStatus.APPROVED.value,
    }


def reject_invoice(state: ReconState, ctx: NodeContext) -> Update:
    invoice = _invoice(state)
    supplier = _supplier(state)
    duplicate_of = state.get("duplicate_of")
    history = state.get("review_history", [])
    if duplicate_of and not history:
        decided_by = AUTO
        reason = f"duplicate of approved invoice {duplicate_of['invoice_number']}"
    else:
        last = history[-1] if history else {}
        decided_by = state.get("decided_by") or str(last.get("reviewer", AUTO))
        codes = ", ".join(state.get("review_reasons", [])) or "rejected by reviewer"
        reason = f"{codes}" + (f" - {last['comment']}" if last.get("comment") else "")

    brief = state.get("brief")
    query = brief["supplier_query"]["body"] if brief and brief.get("supplier_query") else None
    record = ctx.side_effect(
        "record_rejection",
        ctx.deps.repo.record_rejection,
        idempotency_key=f"reject:{ctx.run_id}",
        run_id=ctx.run_id,
        supplier_id=supplier.supplier_id if supplier else None,
        invoice=invoice,
        reason=reason,
        rejected_by=decided_by,
        supplier_query=query,
    )
    return {
        "rejection": _dump(record),
        "decision": "reject",
        "decided_by": decided_by,
        "status": RunStatus.REJECTED.value,
    }


def finalize(state: ReconState, ctx: NodeContext) -> Update:
    status = state.get("status", RunStatus.RUNNING.value)
    if status not in {s.value for s in (RunStatus.APPROVED, RunStatus.REJECTED, RunStatus.FAILED)}:
        return _failure("no_decision", "Run reached the end without a decision.", "finalize")
    return {"status": status}
