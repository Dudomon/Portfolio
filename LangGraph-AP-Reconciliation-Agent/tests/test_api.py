from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from ap_agent.api import create_app

from conftest import ServiceFactory, sample


@pytest.fixture
def client(make_service: ServiceFactory) -> Iterator[TestClient]:
    with TestClient(create_app(make_service)) as test_client:
        yield test_client


def test_review_flow_over_http(client: TestClient) -> None:
    created = client.post(
        "/v1/reconciliations", json={"invoice": sample("price_variance"), "run_id": "r1"}
    )
    assert created.status_code == 201
    assert created.json()["status"] == "awaiting_review"

    pending = client.get("/v1/reviews").json()
    assert [p["run_id"] for p in pending] == ["r1"]
    assert pending[0]["pending_review"]["reasons"] == ["price_variance"]

    reviewed = client.post(
        "/v1/reconciliations/r1/review",
        json={"action": "approve", "reviewer": "jane", "comment": "ok"},
    )
    assert reviewed.status_code == 200
    body = reviewed.json()
    assert body["status"] == "approved"
    assert body["payment"]["approved_by"] == "jane"
    assert client.get("/v1/reviews").json() == []
    assert client.get("/v1/reconciliations/r1").json()["status"] == "approved"


def test_auto_approval_over_http(client: TestClient) -> None:
    response = client.post("/v1/reconciliations", json={"invoice": sample("clean_match")})
    assert response.status_code == 201
    assert response.json()["status"] == "approved"
    assert response.json()["run_id"].startswith("run-")


def test_error_statuses(client: TestClient) -> None:
    assert client.get("/v1/reconciliations/nope").status_code == 404
    assert (
        client.post(
            "/v1/reconciliations/nope/review", json={"action": "approve", "reviewer": "j"}
        ).status_code
        == 404
    )

    client.post("/v1/reconciliations", json={"invoice": sample("clean_match"), "run_id": "done"})
    duplicate_id = client.post(
        "/v1/reconciliations", json={"invoice": sample("clean_match"), "run_id": "done"}
    )
    assert duplicate_id.status_code == 409
    not_paused = client.post(
        "/v1/reconciliations/done/review", json={"action": "approve", "reviewer": "j"}
    )
    assert not_paused.status_code == 409

    client.post("/v1/reconciliations", json={"invoice": sample("short_receipt"), "run_id": "p"})
    bad_action = client.post(
        "/v1/reconciliations/p/review", json={"action": "pay_twice", "reviewer": "j"}
    )
    assert bad_action.status_code == 422
    bad_edit = client.post(
        "/v1/reconciliations/p/review",
        json={"action": "edit", "reviewer": "j", "edits": {"lines": [{"invoice_line": 7}]}},
    )
    assert bad_edit.status_code == 422
    empty_edit = client.post(
        "/v1/reconciliations/p/review", json={"action": "edit", "reviewer": "j"}
    )
    assert empty_edit.status_code == 422
    assert client.get("/v1/reconciliations/p").json()["status"] == "awaiting_review"


def test_healthz(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
