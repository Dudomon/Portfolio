"""Results table in BigQuery, keyed by object generation so redeliveries are no-ops."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Protocol


class Store(Protocol):
    def exists(self, doc_id: str) -> bool: ...
    def save(self, row: dict) -> bool:
        """Insert unless doc_id exists. Returns True when a row was written."""


@dataclass
class MemoryStore:
    rows: dict[str, dict] = field(default_factory=dict)

    def exists(self, doc_id: str) -> bool:
        return doc_id in self.rows

    def save(self, row: dict) -> bool:
        if row["doc_id"] in self.rows:
            return False
        self.rows[row["doc_id"]] = row
        return True


class BigQueryStore:
    COLUMNS = ["doc_id", "gcs_uri", "status", "problems", "record", "model", "input_tokens", "output_tokens",
               "event_time", "processed_at", "latency_seconds", "attempt"]

    def __init__(self, project: str, dataset: str, table: str = "documents"):
        from google.cloud import bigquery

        self._bq = bigquery
        self.client = bigquery.Client(project=project)
        self.table = f"{project}.{dataset}.{table}"

    def exists(self, doc_id: str) -> bool:
        bq = self._bq
        rows = self.client.query(
            f"SELECT 1 FROM `{self.table}` WHERE doc_id = @id LIMIT 1",
            job_config=bq.QueryJobConfig(query_parameters=[bq.ScalarQueryParameter("id", "STRING", doc_id)]),
        ).result()
        return rows.total_rows > 0

    def save(self, row: dict) -> bool:
        bq = self._bq
        params = [
            bq.ScalarQueryParameter("doc_id", "STRING", row["doc_id"]),
            bq.ScalarQueryParameter("gcs_uri", "STRING", row["gcs_uri"]),
            bq.ScalarQueryParameter("status", "STRING", row["status"]),
            bq.ArrayQueryParameter("problems", "STRING", row["problems"]),
            bq.ScalarQueryParameter("record", "STRING", json.dumps(row["record"]) if row["record"] else None),
            bq.ScalarQueryParameter("model", "STRING", row["model"]),
            bq.ScalarQueryParameter("input_tokens", "INT64", row["input_tokens"]),
            bq.ScalarQueryParameter("output_tokens", "INT64", row["output_tokens"]),
            bq.ScalarQueryParameter("event_time", "TIMESTAMP", row["event_time"]),
            bq.ScalarQueryParameter("processed_at", "TIMESTAMP", datetime.now(timezone.utc)),
            bq.ScalarQueryParameter("latency_seconds", "FLOAT64", row["latency_seconds"]),
            bq.ScalarQueryParameter("attempt", "INT64", row["attempt"]),
        ]
        sql = f"""
        MERGE `{self.table}` T USING (SELECT @doc_id AS doc_id) S ON T.doc_id = S.doc_id
        WHEN NOT MATCHED THEN INSERT ({", ".join(self.COLUMNS)})
        VALUES (@doc_id, @gcs_uri, @status, @problems, SAFE.PARSE_JSON(@record), @model, @input_tokens,
                @output_tokens, @event_time, @processed_at, @latency_seconds, @attempt)
        """
        job = self.client.query(sql, job_config=bq.QueryJobConfig(query_parameters=params))
        job.result()
        return (job.num_dml_affected_rows or 0) > 0
