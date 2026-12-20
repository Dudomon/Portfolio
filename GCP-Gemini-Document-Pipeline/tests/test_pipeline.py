"""Offline tests: the push handler's delivery semantics with a fake extractor and store."""

from __future__ import annotations

import base64
import json

import pytest
from fastapi.testclient import TestClient

from docpipe.app import create_app, parse_envelope
from docpipe.extract import Extraction, PermanentError
from docpipe.schemas import RateConfirmation
from docpipe.store import MemoryStore
from docpipe.validate import check

GOOD = {
    "load_number": "RC1234567", "broker_name": "Blue Ridge Logistics", "carrier_name": "Iron Bay Trucking LLC",
    "carrier_mc": "123456", "pickup": {"city": "Dallas", "state": "TX", "date": "2026-12-22"},
    "delivery": {"city": "Atlanta", "state": "GA", "date": "2026-12-24"}, "equipment": "dry van",
    "weight_lbs": 40000, "linehaul_usd": 2400.0, "fuel_surcharge_usd": 300.0,
    "accessorials": [{"name": "Detention", "amount_usd": 75.0}], "total_usd": 2775.0, "payment_terms_days": 30,
}


def envelope(name="in/rc_001.pdf", generation="1700000000000001", event="OBJECT_FINALIZE", attempt=1):
    return {"deliveryAttempt": attempt, "subscription": "projects/p/subscriptions/s", "message": {
        "messageId": "1", "data": base64.b64encode(json.dumps({"bucket": "b", "name": name}).encode()).decode(),
        "attributes": {"bucketId": "b", "objectId": name, "objectGeneration": generation, "eventType": event,
                       "eventTime": "2026-12-21T10:00:00.000000Z", "payloadFormat": "JSON_API_V1"}}}


class FakeExtractor:
    def __init__(self, record=GOOD, error=None):
        self.record, self.error, self.calls = record, error, 0

    def extract(self, pdf: bytes) -> Extraction:
        self.calls += 1
        if self.error:
            raise self.error
        return Extraction(RateConfirmation(**self.record), "fake", 1000, 200)


def client(extractor, store=None, data=b"%PDF-1.4"):
    store = store if store is not None else MemoryStore()
    return TestClient(create_app(store, extractor, lambda b, n, g: data)), store


def test_accepted_document_is_stored_once():
    ext = FakeExtractor()
    c, store = client(ext)
    assert c.post("/pubsub", json=envelope()).status_code == 204
    assert c.post("/pubsub", json=envelope(attempt=2)).status_code == 204  # redelivery
    assert ext.calls == 1
    (row,) = store.rows.values()
    assert row["status"] == "accepted" and row["problems"] == []
    assert row["record"]["pickup"]["date"] == "2026-12-22"
    assert row["doc_id"] == "b/in/rc_001.pdf#1700000000000001"


def test_new_generation_of_same_file_is_processed_again():
    ext = FakeExtractor()
    c, store = client(ext)
    c.post("/pubsub", json=envelope(generation="1"))
    c.post("/pubsub", json=envelope(generation="2"))
    assert ext.calls == 2 and len(store.rows) == 2


def test_inconsistent_totals_go_to_review():
    c, store = client(FakeExtractor({**GOOD, "total_usd": 2900.0}))
    c.post("/pubsub", json=envelope())
    (row,) = store.rows.values()
    assert row["status"] == "needs_review"
    assert "add up to 2775.00" in row["problems"][0]


def test_transient_error_returns_500_and_stores_nothing():
    c, store = client(FakeExtractor(error=TimeoutError("vertex timed out")))
    assert c.post("/pubsub", json=envelope()).status_code == 500
    assert store.rows == {}


def test_permanent_error_is_recorded_and_acked():
    c, store = client(FakeExtractor(error=PermanentError("model output did not match the schema")))
    assert c.post("/pubsub", json=envelope()).status_code == 204
    (row,) = store.rows.values()
    assert row["status"] == "failed" and "schema" in row["problems"][0]


def test_oversized_file_fails_without_calling_the_model():
    ext = FakeExtractor()
    c, store = client(ext, data=b"x" * (16 * 1024 * 1024))
    c.post("/pubsub", json=envelope())
    assert ext.calls == 0 and next(iter(store.rows.values()))["status"] == "failed"


@pytest.mark.parametrize("env", [envelope(name="in/notes.txt"), envelope(event="OBJECT_DELETE")])
def test_non_pdf_and_non_finalize_events_are_ignored(env):
    ext = FakeExtractor()
    c, store = client(ext)
    assert c.post("/pubsub", json=env).status_code == 204
    assert ext.calls == 0 and store.rows == {}


def test_malformed_envelope_is_acked():
    c, _ = client(FakeExtractor())
    assert c.post("/pubsub", json={"nope": 1}).status_code == 204


def test_envelope_falls_back_to_json_payload():
    env = envelope()
    env["message"]["attributes"] = {"eventType": "OBJECT_FINALIZE"}
    env["message"]["data"] = base64.b64encode(json.dumps(
        {"bucket": "b", "name": "x.pdf", "generation": "42"}).encode()).decode()
    note = parse_envelope(env)
    assert (note.bucket, note.name, note.generation) == ("b", "x.pdf", "42")


@pytest.mark.parametrize("change,fragment", [
    ({"delivery": {**GOOD["delivery"], "date": "2026-12-20"}}, "before pickup"),
    ({"carrier_mc": "MC-12"}, "5-8 digits"),
    ({"pickup": {**GOOD["pickup"], "state": "ZZ"}}, "not a US state"),
    ({"weight_lbs": 120000}, "outside"),
    ({"payment_terms_days": 365}, "payment terms"),
])
def test_validation_rules(change, fragment):
    assert any(fragment in p for p in check(RateConfirmation(**{**GOOD, **change})))


def test_schema_converts_to_gemini_response_schema():
    from google.genai import _transformers, types

    class Vertex:
        vertexai = True

    schema = _transformers.t_schema(Vertex(), RateConfirmation)
    assert isinstance(schema, types.Schema) and "accessorials" in schema.properties
