"""Pub/Sub push endpoint: one Cloud Storage OBJECT_FINALIZE notification per message.

Response codes drive Pub/Sub's delivery semantics:
- 204: done (processed, duplicate, ignored, or permanently failed and recorded);
- 500: transient failure; Pub/Sub redelivers with backoff and, after the subscription's
  max delivery attempts, moves the message to the dead-letter topic.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone

from fastapi import FastAPI, Request, Response

from docpipe.extract import PermanentError
from docpipe.validate import check

log = logging.getLogger("docpipe")
logging.basicConfig(level=logging.INFO, format="%(message)s")
MAX_BYTES = 15 * 1024 * 1024


@dataclass
class Notification:
    bucket: str
    name: str
    generation: str
    event_type: str
    event_time: datetime | None
    attempt: int

    @property
    def doc_id(self) -> str:
        return f"{self.bucket}/{self.name}#{self.generation}"

    @property
    def uri(self) -> str:
        return f"gs://{self.bucket}/{self.name}"


def parse_envelope(body: dict) -> Notification:
    msg = body["message"]
    attrs = msg.get("attributes") or {}
    event_time = attrs.get("eventTime")
    if not attrs.get("objectGeneration") and msg.get("data"):  # fall back to the JSON payload
        meta = json.loads(base64.b64decode(msg["data"]))
        attrs = {"bucketId": meta["bucket"], "objectId": meta["name"], "objectGeneration": meta["generation"],
                 "eventType": attrs.get("eventType", "OBJECT_FINALIZE"), **attrs}
    return Notification(
        bucket=attrs["bucketId"], name=attrs["objectId"], generation=str(attrs["objectGeneration"]),
        event_type=attrs.get("eventType", ""), attempt=int(body.get("deliveryAttempt", 1)),
        event_time=datetime.fromisoformat(event_time.replace("Z", "+00:00")) if event_time else None,
    )


def structured_log(**fields) -> None:
    """One JSON line per document; Cloud Logging parses it into jsonPayload."""
    log.info(json.dumps({"component": "docpipe", **fields}, default=str))


def create_app(store, extractor, read_object) -> FastAPI:
    app = FastAPI(title="docpipe")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/pubsub")
    async def pubsub(request: Request) -> Response:
        try:
            note = parse_envelope(await request.json())
        except (KeyError, ValueError, TypeError) as exc:
            structured_log(outcome="bad_envelope", error=str(exc))
            return Response(status_code=204)  # malformed message: retrying cannot help
        base = {"doc_id": note.doc_id, "attempt": note.attempt}

        if note.event_type != "OBJECT_FINALIZE" or not note.name.lower().endswith(".pdf"):
            structured_log(outcome="ignored", **base)
            return Response(status_code=204)
        if store.exists(note.doc_id):
            structured_log(outcome="duplicate", **base)
            return Response(status_code=204)

        started = time.time()
        row = {"doc_id": note.doc_id, "gcs_uri": note.uri, "record": None, "model": None, "input_tokens": None,
               "output_tokens": None, "event_time": note.event_time, "attempt": note.attempt}
        try:
            pdf = read_object(note.bucket, note.name, note.generation)
            if len(pdf) > MAX_BYTES:
                raise PermanentError(f"file is {len(pdf)} bytes, limit {MAX_BYTES}")
            result = extractor.extract(pdf)
        except PermanentError as exc:
            row |= {"status": "failed", "problems": [str(exc)]}
        except Exception as exc:  # transient (network, quota, 5xx): let Pub/Sub retry
            structured_log(outcome="retry", error=repr(exc)[:500], **base)
            return Response(status_code=500)
        else:
            problems = check(result.record)
            row |= {"status": "needs_review" if problems else "accepted", "problems": problems,
                    "record": result.record.model_dump(), "model": result.model,
                    "input_tokens": result.input_tokens, "output_tokens": result.output_tokens}

        now = datetime.now(timezone.utc)
        row["latency_seconds"] = round((now - note.event_time).total_seconds(), 2) if note.event_time else None
        written = store.save(row)
        structured_log(outcome=row["status"], written=written, problems=row["problems"],
                       processing_seconds=round(time.time() - started, 2), **base)
        return Response(status_code=204)

    return app


def gcs_reader():
    from google.cloud import storage

    client = storage.Client()

    def read(bucket: str, name: str, generation: str) -> bytes:
        return client.bucket(bucket).blob(name, generation=int(generation)).download_as_bytes()

    return read


def production_app() -> FastAPI:
    from docpipe.extract import GeminiExtractor
    from docpipe.store import BigQueryStore

    store = BigQueryStore(os.environ["GOOGLE_CLOUD_PROJECT"], os.environ.get("DOCPIPE_DATASET", "docpipe"))
    return create_app(store, GeminiExtractor(), gcs_reader())
