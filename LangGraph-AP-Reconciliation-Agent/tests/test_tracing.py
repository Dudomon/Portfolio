"""Langfuse integration, exercised offline: spans go to an in-memory OpenTelemetry exporter
instead of the Langfuse API. This checks what would be sent, not that a server accepts it."""

from __future__ import annotations

import logging

import pytest
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from ap_agent.domain import ReviewAction, ReviewDecision
from ap_agent.logging_setup import JsonFormatter
from ap_agent.settings import Settings
from ap_agent.tracing import LangfuseTracer, NoopTracer, build_langfuse_tracer, build_tracer

from conftest import ServiceFactory, sample


def _attr(span: ReadableSpan, key: str) -> object:
    return (span.attributes or {}).get(key)


def test_noop_unless_both_langfuse_keys_are_set(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.delenv(var, raising=False)
    assert isinstance(build_tracer(Settings(_env_file=None)), NoopTracer)
    only_public = Settings(_env_file=None, LANGFUSE_PUBLIC_KEY="pk-lf-x")
    assert isinstance(build_tracer(only_public), NoopTracer)


def test_langfuse_spans_for_pause_and_resume(make_service: ServiceFactory) -> None:
    exporter = InMemorySpanExporter()
    tracer = build_langfuse_tracer(
        public_key="pk-lf-test", secret_key="sk-lf-test", span_exporter=exporter
    )
    assert isinstance(tracer, LangfuseTracer)
    service = make_service(tracer=tracer)

    service.start(sample("price_variance"), run_id="trace-1")
    service.resume("trace-1", ReviewDecision(action=ReviewAction.APPROVE, reviewer="jane"))
    tracer.flush()
    spans = exporter.get_finished_spans()
    by_name = {s.name: s for s in spans}

    roots = [s for s in spans if s.name in {"reconcile.start", "reconcile.resume"}]
    assert {s.name for s in roots} == {"reconcile.start", "reconcile.resume"}
    # Two traces (one per invocation), one Langfuse session (the thread id).
    assert len({s.context.trace_id for s in roots}) == 2
    assert {_attr(s, "session.id") for s in roots} == {"trace-1"}
    assert all(_attr(s, "session.id") == "trace-1" for s in spans)

    for name in ("node.ingest", "node.match", "node.explain", "node.human_review"):
        assert name in by_name, name
    generation = by_name["llm.explain_discrepancies"]
    assert _attr(generation, "langfuse.observation.type") == "generation"
    assert _attr(generation, "langfuse.observation.model.name") == "fake-deterministic"
    # The generation nests under the node that made the call.
    assert generation.parent is not None
    assert generation.parent.span_id == by_name["node.explain"].context.span_id
    tool = by_name["get_purchase_order"]
    assert _attr(tool, "langfuse.observation.type") == "tool"
    assert tool.parent is not None
    assert tool.parent.span_id == by_name["node.fetch_documents"].context.span_id
    payment = by_name["release_payment"]
    assert payment.context.trace_id == by_name["reconcile.resume"].context.trace_id


def test_json_log_lines_carry_context() -> None:
    record = logging.makeLogRecord(
        {"msg": "node.completed", "levelname": "INFO", "name": "ap_agent.graph"}
    )
    record.run_id = "r1"
    record.node = "match"
    line = JsonFormatter().format(record)
    assert '"event": "node.completed"' in line
    assert '"run_id": "r1"' in line
    assert '"node": "match"' in line
