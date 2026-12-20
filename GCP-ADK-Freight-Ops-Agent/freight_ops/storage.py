"""Lane history and quote storage: BigQuery in the cloud, in-memory for tests and local runs.

Queries are fixed and parameterized. The agent can call `lane_stats`, but it never
writes SQL against these tables; ad-hoc analyst questions go through ADK's BigQuery
toolset in read-only mode (see agent.py).
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Protocol

from freight_ops.schemas import LaneStats

LANE_STATS_SQL = """
SELECT
  COUNT(*) AS loads,
  APPROX_QUANTILES(rate_usd, 4)[OFFSET(1)] AS p25_usd,
  APPROX_QUANTILES(rate_usd, 4)[OFFSET(2)] AS median_usd,
  APPROX_QUANTILES(rate_usd, 4)[OFFSET(3)] AS p75_usd
FROM `{table}`
WHERE origin_state = @origin_state
  AND destination_state = @destination_state
  AND equipment = @equipment
  AND pickup_date >= DATE_SUB(CURRENT_DATE(), INTERVAL @window_days DAY)
"""


class Store(Protocol):
    def lane_stats(self, origin_state: str, destination_state: str, equipment: str, window_days: int) -> LaneStats: ...

    def save_quote(self, quote: dict) -> bool:
        """Insert a quote; idempotent on quote_id. Returns False if it already existed."""


@dataclass
class InMemoryStore:
    """Rows: dicts with origin_state, destination_state, equipment, rate_usd, days_ago."""

    rows: list[dict] = field(default_factory=list)
    quotes: dict[str, dict] = field(default_factory=dict)

    def lane_stats(self, origin_state, destination_state, equipment, window_days=90) -> LaneStats:
        rates = sorted(r["rate_usd"] for r in self.rows
                       if r["origin_state"] == origin_state and r["destination_state"] == destination_state
                       and r["equipment"] == equipment and r["days_ago"] <= window_days)
        if not rates:
            return LaneStats(origin_state=origin_state, destination_state=destination_state, equipment=equipment,
                             loads=0, window_days=window_days)
        q = statistics.quantiles(rates, n=4, method="inclusive") if len(rates) > 1 else [rates[0]] * 3
        return LaneStats(origin_state=origin_state, destination_state=destination_state, equipment=equipment,
                         loads=len(rates), p25_usd=q[0], median_usd=q[1], p75_usd=q[2], window_days=window_days)

    def save_quote(self, quote: dict) -> bool:
        if quote["quote_id"] in self.quotes:
            return False
        self.quotes[quote["quote_id"]] = quote
        return True


class BigQueryStore:
    def __init__(self, project: str, dataset: str, location: str = "US"):
        from google.cloud import bigquery

        self._bq = bigquery
        self.client = bigquery.Client(project=project, location=location)
        self.lanes_table = f"{project}.{dataset}.lane_history"
        self.quotes_table = f"{project}.{dataset}.quotes"

    def lane_stats(self, origin_state, destination_state, equipment, window_days=90) -> LaneStats:
        bq = self._bq
        job = self.client.query(
            LANE_STATS_SQL.format(table=self.lanes_table),
            job_config=bq.QueryJobConfig(
                query_parameters=[
                    bq.ScalarQueryParameter("origin_state", "STRING", origin_state),
                    bq.ScalarQueryParameter("destination_state", "STRING", destination_state),
                    bq.ScalarQueryParameter("equipment", "STRING", equipment),
                    bq.ScalarQueryParameter("window_days", "INT64", window_days),
                ],
                maximum_bytes_billed=100 * 1024 * 1024,
                labels={"app": "freight-ops-agent", "query": "lane-stats"},
            ),
        )
        row = next(iter(job.result()))
        return LaneStats(origin_state=origin_state, destination_state=destination_state, equipment=equipment,
                         loads=row.loads, p25_usd=row.p25_usd, median_usd=row.median_usd, p75_usd=row.p75_usd,
                         window_days=window_days)

    def save_quote(self, quote: dict) -> bool:
        """MERGE on quote_id, so a retried tool call never creates a second quote."""
        bq = self._bq
        sql = f"""
        MERGE `{self.quotes_table}` T
        USING (SELECT @quote_id AS quote_id) S ON T.quote_id = S.quote_id
        WHEN NOT MATCHED THEN INSERT (quote_id, reference, rate_usd, approved_by, payload, created_at)
        VALUES (@quote_id, @reference, @rate_usd, @approved_by, PARSE_JSON(@payload), @created_at)
        """
        job = self.client.query(sql, job_config=bq.QueryJobConfig(query_parameters=[
            bq.ScalarQueryParameter("quote_id", "STRING", quote["quote_id"]),
            bq.ScalarQueryParameter("reference", "STRING", quote["reference"]),
            bq.ScalarQueryParameter("rate_usd", "FLOAT64", quote["rate_usd"]),
            bq.ScalarQueryParameter("approved_by", "STRING", quote.get("approved_by")),
            bq.ScalarQueryParameter("payload", "STRING", json.dumps(quote, default=str)),
            bq.ScalarQueryParameter("created_at", "TIMESTAMP", datetime.now(timezone.utc)),
        ]))
        job.result()
        return (job.num_dml_affected_rows or 0) > 0
