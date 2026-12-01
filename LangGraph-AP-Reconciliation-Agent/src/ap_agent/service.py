"""Application service: start, inspect and resume reconciliations.

Owns the SQLite checkpointer, the business repository and the compiled graph. Both the
FastAPI app and the CLI go through this class, so they behave identically.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import uuid
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict

from ap_agent.domain import ReviewAction, ReviewDecision, RunStatus
from ap_agent.graph import Deps, ReconGraph, build_graph
from ap_agent.llm import LLMProvider, build_llm
from ap_agent.policy import Policy, load_policy
from ap_agent.repository import PaymentRecord, Repository
from ap_agent.settings import Settings
from ap_agent.tracing import NoopTracer, Tracer, build_tracer

logger = logging.getLogger("ap_agent.service")


class RunNotFoundError(LookupError):
    pass


class RunConflictError(RuntimeError):
    """The requested transition is not valid for the run's current status."""


class InvalidReviewError(ValueError):
    pass


class RunView(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_id: str
    status: RunStatus
    decision: str | None = None
    decided_by: str | None = None
    invoice_number: str | None = None
    total: Decimal | None = None
    currency: str | None = None
    pending_review: dict[str, Any] | None = None
    discrepancies: list[dict[str, Any]] = []
    review_history: list[dict[str, Any]] = []
    failure: dict[str, Any] | None = None
    payment: dict[str, Any] | None = None
    rejection: dict[str, Any] | None = None
    steps: int = 0
    visited: list[str] = []
    events: list[dict[str, Any]] = []


class ReconciliationService:
    def __init__(
        self,
        *,
        business_db: Path,
        checkpoint_db: Path,
        policy: Policy,
        llm: LLMProvider,
        tracer: Tracer | None = None,
    ) -> None:
        business_db.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
        self.policy = policy
        self.repo = Repository(business_db)
        self.tracer = tracer or NoopTracer()
        # check_same_thread=False is safe: SqliteSaver serialises access with its own lock.
        self._checkpoint_conn = sqlite3.connect(str(checkpoint_db), check_same_thread=False)
        self.checkpointer = SqliteSaver(self._checkpoint_conn)
        self.checkpointer.setup()
        self.graph: ReconGraph = build_graph(
            Deps(repo=self.repo, llm=llm, policy=policy, tracer=self.tracer), self.checkpointer
        )
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    @classmethod
    def from_settings(cls, settings: Settings) -> ReconciliationService:
        service = cls(
            business_db=settings.business_db_path,
            checkpoint_db=settings.checkpoint_db_path,
            policy=load_policy(settings.policy_path),
            llm=build_llm(settings),
            tracer=build_tracer(settings),
        )
        if not service.repo.is_seeded() and settings.seed_path.exists():
            service.repo.seed_from_file(settings.seed_path)
            logger.info("repository.seeded", extra={"seed": str(settings.seed_path)})
        return service

    def close(self) -> None:
        self.tracer.flush()
        self.repo.close()
        self._checkpoint_conn.close()

    # ------------------------------------------------------------------------- commands

    def start(self, raw_invoice: Mapping[str, Any], run_id: str | None = None) -> RunView:
        run_id = run_id or f"run-{uuid.uuid4().hex[:12]}"
        with self._lock(run_id):
            if self.repo.get_run(run_id) is not None or self._snapshot_exists(run_id):
                raise RunConflictError(f"Run {run_id} already exists.")
            self.repo.upsert_run(
                run_id,
                RunStatus.RUNNING.value,
                invoice_number=_opt_str(raw_invoice.get("invoice_number")),
                supplier_vat_id=_opt_str(raw_invoice.get("supplier_vat_id")),
            )
            initial = {"run_id": run_id, "raw_invoice": dict(raw_invoice), "steps": 0}
            return self._invoke(run_id, initial, "reconcile.start")

    def resume(self, run_id: str, decision: ReviewDecision) -> RunView:
        with self._lock(run_id):
            current = self.get(run_id)
            if current.status != RunStatus.AWAITING_REVIEW:
                raise RunConflictError(
                    f"Run {run_id} is {current.status.value}, not awaiting review."
                )
            self._validate_review(current, decision)
            logger.info(
                "review.submitted",
                extra={
                    "run_id": run_id,
                    "action": decision.action.value,
                    "reviewer": decision.reviewer,
                },
            )
            return self._invoke(
                run_id, Command(resume=decision.model_dump(mode="json")), "reconcile.resume"
            )

    # ------------------------------------------------------------------------- queries

    def get(self, run_id: str) -> RunView:
        record = self.repo.get_run(run_id)
        if not self._snapshot_exists(run_id):
            if record is None:
                raise RunNotFoundError(run_id)
            return RunView(run_id=run_id, status=RunStatus(record.status))
        return self._view(run_id)

    def pending_reviews(self) -> list[RunView]:
        return [self.get(r.run_id) for r in self.repo.list_runs("awaiting_review")]

    def payments(self) -> list[PaymentRecord]:
        return self.repo.payments()

    # ------------------------------------------------------------------------- internals

    def _lock(self, run_id: str) -> threading.Lock:
        with self._locks_guard:
            return self._locks.setdefault(run_id, threading.Lock())

    def _config(self, run_id: str) -> RunnableConfig:
        return {
            "configurable": {"thread_id": run_id},
            # Backstop only: the real budget is `steps` in state, which survives resumes.
            "recursion_limit": self.policy.agent.max_steps + 10,
        }

    def _snapshot_exists(self, run_id: str) -> bool:
        return self.graph.get_state(self._config(run_id)).created_at is not None

    def _invoke(self, run_id: str, graph_input: Any, name: str) -> RunView:
        with self.tracer.invocation(thread_id=run_id, name=name, input={"run_id": run_id}) as obs:
            try:
                self.graph.invoke(
                    graph_input,
                    self._config(run_id),
                    version="v2",
                    durability="sync",
                )
            except GraphRecursionError:
                logger.exception("run.recursion_limit", extra={"run_id": run_id})
                self.repo.upsert_run(run_id, RunStatus.FAILED.value)
                view = self._view(run_id)
                return view.model_copy(
                    update={
                        "status": RunStatus.FAILED,
                        "failure": {
                            "code": "recursion_limit",
                            "message": "LangGraph recursion limit reached.",
                            "node": None,
                        },
                    }
                )
            view = self._view(run_id)
            obs.update(
                output={"status": view.status.value, "decision": view.decision},
                metadata={"invoice_number": view.invoice_number},
            )
        self.repo.upsert_run(
            run_id,
            view.status.value,
            invoice_number=view.invoice_number,
            total=view.total,
            currency=view.currency,
        )
        logger.info(
            "run.status",
            extra={"run_id": run_id, "status": view.status.value, "steps": view.steps},
        )
        return view

    def _view(self, run_id: str) -> RunView:
        snapshot = self.graph.get_state(self._config(run_id))
        values: dict[str, Any] = dict(snapshot.values or {})
        invoice = values.get("invoice") or {}
        pending = snapshot.interrupts[0].value if snapshot.interrupts else None
        if pending is not None:
            status = RunStatus.AWAITING_REVIEW
        else:
            raw_status = values.get("status", RunStatus.RUNNING.value)
            status = RunStatus(raw_status)
        return RunView(
            run_id=run_id,
            status=status,
            decision=values.get("decision"),
            decided_by=values.get("decided_by"),
            invoice_number=invoice.get("invoice_number"),
            total=Decimal(invoice["total"]) if invoice.get("total") is not None else None,
            currency=invoice.get("currency"),
            pending_review=pending,
            discrepancies=values.get("discrepancies", []),
            review_history=values.get("review_history", []),
            failure=values.get("failure"),
            payment=values.get("payment"),
            rejection=values.get("rejection"),
            steps=values.get("steps", 0),
            visited=values.get("visited", []),
            events=list(values.get("events", [])),
        )

    def _validate_review(self, current: RunView, decision: ReviewDecision) -> None:
        if decision.action != ReviewAction.EDIT:
            return
        if decision.edits is None or (not decision.edits.lines and not decision.edits.po_number):
            raise InvalidReviewError("An edit decision needs at least one change.")
        snapshot = self.graph.get_state(self._config(current.run_id))
        n_lines = len((snapshot.values.get("invoice") or {}).get("lines", []))
        for edit in decision.edits.lines:
            if not 1 <= edit.invoice_line <= n_lines:
                raise InvalidReviewError(f"Invoice has no line {edit.invoice_line}.")


def _opt_str(value: Any) -> str | None:
    return str(value) if value not in (None, "") else None
