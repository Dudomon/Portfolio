"""Thin HTTP surface over `ReconciliationService`.

Endpoints are synchronous (`def`): the SQLite checkpointer is synchronous, and FastAPI runs
sync endpoints in its thread pool. The service serialises work per run id.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from pydantic import BaseModel, Field

from ap_agent.domain import ReviewDecision
from ap_agent.logging_setup import configure_logging
from ap_agent.service import (
    InvalidReviewError,
    ReconciliationService,
    RunConflictError,
    RunNotFoundError,
    RunView,
)
from ap_agent.settings import Settings


class StartRequest(BaseModel):
    invoice: dict[str, Any] = Field(description="Extracted supplier invoice (see README).")
    run_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9._:-]{1,64}$")


def create_app(
    service_factory: Callable[[], ReconciliationService] | None = None,
) -> FastAPI:
    """App factory. Tests inject a service factory; by default it is built from settings."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if service_factory is None:
            settings = Settings()
            configure_logging(settings.log_level, settings.log_format)
            service = ReconciliationService.from_settings(settings)
        else:
            service = service_factory()
        app.state.service = service
        try:
            yield
        finally:
            service.close()

    app = FastAPI(
        title="AP Reconciliation Agent",
        version="0.1.0",
        summary="Three-way match with human review, on LangGraph.",
        lifespan=lifespan,
    )

    def svc(request: Request) -> ReconciliationService:
        service: ReconciliationService = request.app.state.service
        return service

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/reconciliations", status_code=status.HTTP_201_CREATED, response_model=RunView)
    def start(body: StartRequest, request: Request) -> RunView:
        try:
            return svc(request).start(body.invoice, run_id=body.run_id)
        except RunConflictError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc

    @app.get("/v1/reconciliations/{run_id}", response_model=RunView)
    def get_run(run_id: str, request: Request) -> RunView:
        try:
            return svc(request).get(run_id)
        except RunNotFoundError as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"Run {run_id} not found") from exc

    @app.get("/v1/reviews", response_model=list[RunView])
    def pending_reviews(request: Request) -> list[RunView]:
        return svc(request).pending_reviews()

    @app.post("/v1/reconciliations/{run_id}/review", response_model=RunView)
    def review(run_id: str, decision: ReviewDecision, request: Request) -> RunView:
        try:
            return svc(request).resume(run_id, decision)
        except RunNotFoundError as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"Run {run_id} not found") from exc
        except RunConflictError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
        except InvalidReviewError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc

    return app
