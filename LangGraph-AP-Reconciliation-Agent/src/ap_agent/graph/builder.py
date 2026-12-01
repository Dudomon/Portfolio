"""Graph wiring: nodes, deterministic routers and compilation with a checkpointer."""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal
from typing import Any, Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from ap_agent.domain import RunStatus
from ap_agent.graph import nodes
from ap_agent.graph.nodes import Deps, make_node
from ap_agent.graph.state import ReconState

NODE_ORDER = (
    "ingest",
    "resolve_supplier",
    "check_duplicate",
    "fetch_documents",
    "pair_lines",
    "match",
    "explain",
    "human_review",
    "release_payment",
    "reject_invoice",
    "finalize",
)

ReconGraph = CompiledStateGraph[ReconState, None, ReconState, ReconState]


def _failed(state: ReconState) -> bool:
    return state.get("status") == RunStatus.FAILED.value


def after_ingest(state: ReconState) -> Literal["resolve_supplier", "finalize"]:
    return "finalize" if _failed(state) else "resolve_supplier"


def after_resolve_supplier(state: ReconState) -> Literal["check_duplicate", "finalize"]:
    return "finalize" if _failed(state) else "check_duplicate"


def after_duplicate_check(
    state: ReconState,
) -> Literal["reject_invoice", "fetch_documents", "finalize"]:
    if _failed(state):
        return "finalize"
    # An exact duplicate of an approved invoice is rejected without review: paying it
    # twice is the risk, and rejecting it is safe and reversible.
    return "reject_invoice" if state.get("duplicate_of") else "fetch_documents"


def after_fetch(state: ReconState) -> Literal["pair_lines", "match", "finalize"]:
    if _failed(state):
        return "finalize"
    return "pair_lines" if state.get("purchase_order") else "match"


def after_pair_lines(state: ReconState) -> Literal["match", "finalize"]:
    return "finalize" if _failed(state) else "match"


AfterMatch = Literal["explain", "human_review", "release_payment", "finalize"]


def make_after_match(auto_approve_limit: Decimal) -> Callable[[ReconState], AfterMatch]:
    def after_match(state: ReconState) -> AfterMatch:
        if _failed(state):
            return "finalize"
        if any(d["blocking"] for d in state.get("discrepancies", [])):
            return "explain"
        invoice = state.get("invoice") or {}
        if Decimal(str(invoice.get("total", "0"))) > auto_approve_limit:
            return "human_review"  # clean match, but above the auto-approval limit
        return "release_payment"

    return after_match


def after_explain(state: ReconState) -> Literal["human_review", "finalize"]:
    return "finalize" if _failed(state) else "human_review"


def after_review(
    state: ReconState,
) -> Literal["release_payment", "reject_invoice", "fetch_documents", "finalize"]:
    if _failed(state):
        return "finalize"
    decision = state.get("decision")
    if decision == "approve":
        return "release_payment"
    if decision == "reject":
        return "reject_invoice"
    return "fetch_documents"  # edited: fetch, pair and match again


def after_side_effect(state: ReconState) -> Literal["finalize"]:
    return "finalize"


def build_graph(deps: Deps, checkpointer: BaseCheckpointSaver[Any] | None) -> ReconGraph:
    builder: StateGraph[ReconState, None, ReconState, ReconState] = StateGraph(ReconState)
    for name in NODE_ORDER:
        builder.add_node(name, make_node(name, getattr(nodes, name), deps))

    builder.add_edge(START, "ingest")
    builder.add_conditional_edges("ingest", after_ingest)
    builder.add_conditional_edges("resolve_supplier", after_resolve_supplier)
    builder.add_conditional_edges("check_duplicate", after_duplicate_check)
    builder.add_conditional_edges("fetch_documents", after_fetch)
    builder.add_conditional_edges("pair_lines", after_pair_lines)
    builder.add_conditional_edges(
        "match",
        make_after_match(deps.policy.approval.auto_approve_limit),
        ["explain", "human_review", "release_payment", "finalize"],
    )
    builder.add_conditional_edges("explain", after_explain)
    builder.add_conditional_edges("human_review", after_review)
    builder.add_edge("release_payment", "finalize")
    builder.add_edge("reject_invoice", "finalize")
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=checkpointer, name="ap_reconciliation")
