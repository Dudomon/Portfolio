"""Tracing through Langfuse when configured, a no-op otherwise.

One Langfuse trace per graph invocation (start or resume), grouped into a Langfuse session
per reconciliation thread, so a run that paused for a day and resumed after a restart shows
up as one session with two traces. Inside a trace: one span per node, and nested `tool` and
`generation` observations for repository calls and model calls.

Spans are created explicitly in the node wrapper rather than through Langfuse's LangChain
callback handler, so that tool and model observations nest under the node that issued them
and carry domain attributes (invoice number, discrepancy codes, decision).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import Any, Literal, Protocol

from langfuse import Langfuse, propagate_attributes
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter

from ap_agent.settings import Settings

logger = logging.getLogger(__name__)

ObservationKind = Literal["agent", "span", "tool", "generation"]


class Observation(Protocol):
    def update(self, **fields: Any) -> None: ...


class _NoopObservation:
    def update(self, **fields: Any) -> None:
        return None


class Tracer(Protocol):
    @property
    def enabled(self) -> bool: ...

    def invocation(
        self, *, thread_id: str, name: str, input: Any
    ) -> AbstractContextManager[Observation]: ...

    def observe(
        self,
        kind: ObservationKind,
        name: str,
        *,
        input: Any = None,
        model: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> AbstractContextManager[Observation]: ...

    def flush(self) -> None: ...


class NoopTracer:
    @property
    def enabled(self) -> bool:
        return False

    def invocation(
        self, *, thread_id: str, name: str, input: Any
    ) -> AbstractContextManager[Observation]:
        return nullcontext(_NoopObservation())

    def observe(
        self,
        kind: ObservationKind,
        name: str,
        *,
        input: Any = None,
        model: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> AbstractContextManager[Observation]:
        return nullcontext(_NoopObservation())

    def flush(self) -> None:
        return None


class _LangfuseObservation:
    def __init__(self, wrapped: Any) -> None:
        self._wrapped = wrapped

    def update(self, **fields: Any) -> None:
        self._wrapped.update(**fields)


class LangfuseTracer:
    def __init__(self, client: Langfuse, *, environment: str | None = None) -> None:
        self._client = client
        self._environment = environment

    @property
    def enabled(self) -> bool:
        return True

    @contextmanager
    def invocation(self, *, thread_id: str, name: str, input: Any) -> Iterator[Observation]:
        with (
            self._client.start_as_current_observation(
                as_type="agent", name=name, input=input
            ) as obs,
            propagate_attributes(
                session_id=thread_id,
                trace_name="ap-reconciliation",
                tags=["ap-reconciliation", name],
            ),
        ):
            yield _LangfuseObservation(obs)

    @contextmanager
    def observe(
        self,
        kind: ObservationKind,
        name: str,
        *,
        input: Any = None,
        model: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[Observation]:
        meta = dict(metadata) if metadata else None
        if kind == "generation":
            with self._client.start_as_current_observation(
                as_type="generation", name=name, input=input, model=model, metadata=meta
            ) as gen:
                yield _LangfuseObservation(gen)
        elif kind == "tool":
            with self._client.start_as_current_observation(
                as_type="tool", name=name, input=input, metadata=meta
            ) as tool:
                yield _LangfuseObservation(tool)
        elif kind == "agent":
            with self._client.start_as_current_observation(
                as_type="agent", name=name, input=input, metadata=meta
            ) as agent:
                yield _LangfuseObservation(agent)
        else:
            with self._client.start_as_current_observation(
                as_type="span", name=name, input=input, metadata=meta
            ) as span:
                yield _LangfuseObservation(span)

    def flush(self) -> None:
        self._client.flush()


def build_langfuse_tracer(
    *,
    public_key: str,
    secret_key: str,
    base_url: str | None = None,
    span_exporter: SpanExporter | None = None,
) -> LangfuseTracer:
    """Create a dedicated Langfuse client (with its own tracer provider)."""
    client = Langfuse(
        public_key=public_key,
        secret_key=secret_key,
        base_url=base_url,
        tracer_provider=TracerProvider(),
        span_exporter=span_exporter,
    )
    return LangfuseTracer(client)


def build_tracer(settings: Settings) -> Tracer:
    if not settings.langfuse_enabled:
        logger.info("tracing.disabled", extra={"reason": "LANGFUSE_* keys not set"})
        return NoopTracer()
    assert settings.langfuse_public_key is not None  # noqa: S101 - checked by langfuse_enabled
    assert settings.langfuse_secret_key is not None  # noqa: S101
    logger.info("tracing.enabled", extra={"backend": "langfuse"})
    return build_langfuse_tracer(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key.get_secret_value(),
        base_url=settings.langfuse_base_url,
    )
