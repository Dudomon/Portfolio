"""Behaviour of the compiled graph: routing, interrupts, durability, idempotency, budgets."""

from __future__ import annotations

import sqlite3
from decimal import Decimal
from pathlib import Path

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from pydantic import ValidationError

from ap_agent.domain import (
    InvoiceEdits,
    LineEdit,
    ReviewAction,
    ReviewDecision,
    RunStatus,
)
from ap_agent.graph import Deps, build_graph
from ap_agent.graph.nodes import NodeContext, release_payment
from ap_agent.graph.state import ReconState
from ap_agent.llm.fake import FakeLLM, failing_llm
from ap_agent.normalize import normalize_invoice
from ap_agent.policy import Policy
from ap_agent.repository import Repository
from ap_agent.service import RunConflictError
from ap_agent.tracing import NoopTracer

from conftest import SEED, ServiceFactory, golden_invoice, sample

APPROVE = ReviewDecision(action=ReviewAction.APPROVE, reviewer="jane")
REJECT = ReviewDecision(action=ReviewAction.REJECT, reviewer="jane", comment="wrong price")


def test_clean_invoice_is_auto_approved_without_llm(make_service: ServiceFactory) -> None:
    llm = FakeLLM()
    service = make_service(llm=llm)
    view = service.start(sample("clean_match"), run_id="r1")
    assert view.status == RunStatus.APPROVED
    assert view.decided_by == "auto"
    assert view.visited == [
        "ingest",
        "resolve_supplier",
        "check_duplicate",
        "fetch_documents",
        "pair_lines",
        "match",
        "release_payment",
        "finalize",
    ]
    assert llm.calls == []
    assert [p.run_id for p in service.repo.payments()] == ["r1"]


def test_discrepancy_pauses_with_review_payload(make_service: ServiceFactory) -> None:
    service = make_service()
    view = service.start(sample("price_variance"), run_id="r1")
    assert view.status == RunStatus.AWAITING_REVIEW
    assert view.pending_review is not None
    assert view.pending_review["reasons"] == ["price_variance"]
    assert view.pending_review["brief"]["supplier_query"] is not None
    assert view.visited[-1] == "explain"  # human_review has not completed
    assert service.repo.payments() == []
    assert [r.run_id for r in service.pending_reviews()] == ["r1"]


def test_pause_survives_restart_and_resumes_from_disk(
    tmp_path: Path, make_service: ServiceFactory, policy: Policy
) -> None:
    first = make_service()
    first.start(sample("price_variance"), run_id="r1")
    first.close()  # the "process" is gone; only the SQLite files remain

    # Rebuild the graph from scratch on the on-disk checkpoint, without the service.
    conn = sqlite3.connect(str(tmp_path / "checkpoints.sqlite"), check_same_thread=False)
    repo = Repository(tmp_path / "ap.sqlite")
    try:
        graph = build_graph(
            Deps(repo=repo, llm=FakeLLM(), policy=policy, tracer=NoopTracer()),
            SqliteSaver(conn),
        )
        config: RunnableConfig = {"configurable": {"thread_id": "r1"}}
        snapshot = graph.get_state(config)
        assert snapshot.next == ("human_review",)
        assert snapshot.interrupts
        assert snapshot.interrupts[0].value["invoice_number"] == "BL-2026-0102"

        output = graph.invoke(
            Command(resume=APPROVE.model_dump(mode="json")),
            config,
            version="v2",
        )
        assert output.value["status"] == "approved"
        assert output.value["visited"][-3:] == ["human_review", "release_payment", "finalize"]
        assert output.interrupts == ()
        assert len(repo.payments("r1")) == 1
        assert repo.payments("r1")[0].approved_by == "jane"
    finally:
        repo.close()
        conn.close()


def test_restarted_service_resumes_by_thread_id(make_service: ServiceFactory) -> None:
    make_service().start(sample("price_variance"), run_id="r1")
    restarted = make_service()  # second instance over the same files
    assert restarted.get("r1").status == RunStatus.AWAITING_REVIEW
    view = restarted.resume("r1", APPROVE)
    assert view.status == RunStatus.APPROVED
    assert view.review_history[0]["reviewer"] == "jane"


def test_reject_records_rejection_and_supplier_query(make_service: ServiceFactory) -> None:
    service = make_service()
    service.start(sample("short_receipt"), run_id="r1")
    view = service.resume("r1", REJECT)
    assert view.status == RunStatus.REJECTED
    assert service.repo.payments() == []
    (rejection,) = service.repo.rejections("r1")
    assert "quantity_exceeds_receipt" in rejection.reason
    assert rejection.supplier_query is not None
    assert "received and not yet invoiced 8" in rejection.supplier_query


def test_edit_rematches_and_can_auto_approve(make_service: ServiceFactory) -> None:
    service = make_service()
    service.start(sample("short_receipt"), run_id="r1")
    edit = ReviewDecision(
        action=ReviewAction.EDIT,
        reviewer="jane",
        edits=InvoiceEdits(lines=(LineEdit(invoice_line=1, quantity=Decimal(8)),)),
    )
    view = service.resume("r1", edit)
    assert view.status == RunStatus.APPROVED
    assert view.total == Decimal("2995.20")
    assert view.visited.count("match") == 2
    assert view.discrepancies == []


def test_resume_is_rejected_unless_awaiting_review(make_service: ServiceFactory) -> None:
    service = make_service()
    service.start(sample("price_variance"), run_id="r1")
    service.resume("r1", APPROVE)
    with pytest.raises(RunConflictError):
        service.resume("r1", APPROVE)
    assert len(service.repo.payments()) == 1
    with pytest.raises(RunConflictError):
        service.start(sample("price_variance"), run_id="r1")


def test_invalid_resume_value_is_refused_and_interrupt_stays_pending(
    make_service: ServiceFactory,
) -> None:
    service = make_service()
    service.start(sample("price_variance"), run_id="r1")
    config: RunnableConfig = {"configurable": {"thread_id": "r1"}}
    with pytest.raises(ValidationError):
        service.graph.invoke(
            Command(resume={"action": "pay_twice", "reviewer": ""}),
            config,
        )
    assert service.get("r1").status == RunStatus.AWAITING_REVIEW
    assert service.resume("r1", APPROVE).status == RunStatus.APPROVED


def test_payment_release_is_idempotent(tmp_path: Path) -> None:
    repo = Repository(tmp_path / "ap.sqlite")
    repo.seed_from_file(SEED)
    invoice = normalize_invoice(sample("clean_match"))
    kwargs = {
        "idempotency_key": "pay:r1",
        "run_id": "r1",
        "supplier_id": "SUP-001",
        "invoice": invoice,
        "line_pairs": [],
        "approved_by": "auto",
    }
    first = repo.release_payment(**kwargs)  # type: ignore[arg-type]
    second = repo.release_payment(**kwargs)  # type: ignore[arg-type]
    assert first == second
    assert len(repo.payments()) == 1
    repo.close()


def test_release_node_reexecution_does_not_pay_twice(
    make_service: ServiceFactory, policy: Policy
) -> None:
    """Simulates a crash after the side effect but before the checkpoint was written."""
    service = make_service()
    view = service.start(sample("clean_match"), run_id="r1")
    assert view.status == RunStatus.APPROVED
    state: ReconState = service.graph.get_state({"configurable": {"thread_id": "r1"}}).values  # type: ignore[assignment]
    deps = Deps(repo=service.repo, llm=FakeLLM(), policy=policy, tracer=NoopTracer())
    update = release_payment(state, NodeContext(deps=deps, run_id="r1", node="release_payment"))
    assert update["status"] == "approved"
    assert len(service.repo.payments()) == 1


def test_same_invoice_in_two_runs_is_paid_once(make_service: ServiceFactory) -> None:
    service = make_service()
    service.start(sample("price_variance"), run_id="a")
    service.start(sample("price_variance"), run_id="b")  # both paused before either is approved
    assert service.resume("a", APPROVE).status == RunStatus.APPROVED
    second = service.resume("b", APPROVE)
    assert second.status == RunStatus.FAILED
    assert second.failure is not None
    assert second.failure["code"] == "duplicate_payment_blocked"
    assert len(service.repo.payments()) == 1


def test_payment_guard_refuses_auto_release_above_limit(
    make_service: ServiceFactory, policy: Policy
) -> None:
    service = make_service()
    invoice = normalize_invoice(golden_invoice("over_limit_clean_approved"))
    state: ReconState = {
        "run_id": "r1",
        "invoice": invoice.model_dump(mode="json"),
        "supplier": service.repo.get_supplier_by_vat("GB100000001").model_dump(mode="json"),  # type: ignore[union-attr]
        "discrepancies": [],
    }
    deps = Deps(repo=service.repo, llm=FakeLLM(), policy=policy, tracer=NoopTracer())
    node = build_graph(deps, None).nodes["release_payment"].bound
    update = node.invoke(state)
    assert update["status"] == "failed"
    assert update["failure"]["code"] == "approval_required"
    assert service.repo.payments() == []


def test_over_limit_clean_invoice_needs_review_but_no_llm(make_service: ServiceFactory) -> None:
    llm = FakeLLM()
    service = make_service(llm=llm)
    view = service.start(golden_invoice("over_limit_clean_approved"), run_id="r1")
    assert view.status == RunStatus.AWAITING_REVIEW
    assert view.pending_review is not None
    assert view.pending_review["reasons"] == ["approval_limit"]
    assert llm.calls == []


def test_step_budget_ends_run_in_failed_state(make_service: ServiceFactory, policy: Policy) -> None:
    tight = policy.model_copy(update={"agent": policy.agent.model_copy(update={"max_steps": 3})})
    service = make_service(policy_override=tight)
    view = service.start(sample("clean_match"), run_id="r1")
    assert view.status == RunStatus.FAILED
    assert view.failure is not None
    assert view.failure["code"] == "step_budget_exceeded"
    assert view.visited == [
        "ingest",
        "resolve_supplier",
        "check_duplicate",
        "fetch_documents",
        "finalize",
    ]
    assert service.repo.payments() == []


def test_step_budget_counts_across_resumes(make_service: ServiceFactory, policy: Policy) -> None:
    # The first pass completes 7 nodes before pausing; on resume human_review is step 8 and
    # release_payment would be step 9. LangGraph's recursion limit restarts per invocation;
    # this budget does not.
    tight = policy.model_copy(update={"agent": policy.agent.model_copy(update={"max_steps": 8})})
    service = make_service(policy_override=tight)
    service.start(sample("price_variance"), run_id="r1")
    view = service.resume("r1", APPROVE)
    assert view.status == RunStatus.FAILED
    assert view.failure is not None
    assert view.failure["code"] == "step_budget_exceeded"
    assert view.failure["node"] == "release_payment"
    assert service.repo.payments() == []


def test_llm_outage_degrades_to_human_review(make_service: ServiceFactory) -> None:
    service = make_service(llm=failing_llm())
    view = service.start(golden_invoice("ambiguous_descriptions"), run_id="r1")
    # Without the model the lines cannot be paired: never auto-approved, review instead.
    assert view.status == RunStatus.AWAITING_REVIEW
    assert {d["code"] for d in view.discrepancies} == {"unmatched_line"}
    assert view.pending_review is not None
    assert view.pending_review["brief"] is None
    degraded = [e for e in view.events if e["kind"] == "degraded"]
    assert {e["name"] for e in degraded} == {"classify_line", "explain_discrepancies"}


def test_ambiguous_lines_are_paired_by_llm(make_service: ServiceFactory) -> None:
    llm = FakeLLM()
    service = make_service(llm=llm)
    view = service.start(golden_invoice("ambiguous_descriptions"), run_id="r1")
    assert view.status == RunStatus.APPROVED
    assert llm.calls == ["classify_line", "classify_line"]


def test_malformed_invoice_fails_fast(make_service: ServiceFactory) -> None:
    service = make_service()
    view = service.start(golden_invoice("malformed_invoice"), run_id="r1")
    assert view.status == RunStatus.FAILED
    assert view.failure is not None
    assert view.failure["code"] == "invalid_invoice"
    assert view.visited == ["ingest", "finalize"]


def test_unexpected_exception_becomes_failed_state(
    make_service: ServiceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = make_service()

    def boom(**_: object) -> None:
        raise RuntimeError("database is on fire")

    monkeypatch.setattr(service.repo, "get_purchase_order", boom)
    view = service.start(sample("clean_match"), run_id="r1")
    assert view.status == RunStatus.FAILED
    assert view.failure is not None
    assert view.failure["code"] == "internal_error"
    assert view.failure["node"] == "fetch_documents"
