"""Synthetic lane history: the same rows feed the in-memory store and the BigQuery table.

Rates follow distance between state centroids, an equipment multiplier and noise.
No real shipper, carrier or rate data is used.
"""

from __future__ import annotations

import json
import math
import random
from datetime import date, timedelta
from pathlib import Path

from freight_ops.storage import InMemoryStore

# Approximate state centroids (lat, lon).
STATES = {
    "TX": (31.0, -99.0), "GA": (32.7, -83.4), "IL": (40.0, -89.2), "TN": (35.9, -86.4), "OH": (40.3, -82.8),
    "AZ": (34.3, -111.7), "CO": (39.0, -105.5), "MO": (38.4, -92.5), "NC": (35.5, -79.4), "FL": (28.6, -82.4),
    "CA": (37.2, -119.5), "NV": (39.3, -116.6), "UT": (39.3, -111.7), "IN": (39.9, -86.3), "KY": (37.5, -85.3),
    "NE": (41.5, -99.8), "IA": (42.1, -93.5), "PA": (40.9, -77.8),
}
EQUIPMENT_FACTOR = {"dry van": 1.0, "reefer": 1.22, "flatbed": 1.15, "step deck": 1.3, "power only": 0.85}


def miles(a: str, b: str) -> float:
    (la1, lo1), (la2, lo2) = STATES[a], STATES[b]
    p1, p2 = math.radians(la1), math.radians(la2)
    d = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2
    return 3959 * 2 * math.asin(math.sqrt(d)) * 1.18  # road factor


def generate_rows(n: int = 20000, seed: int = 11, as_of: date | None = None) -> list[dict]:
    rng = random.Random(seed)
    as_of = as_of or date.today()
    states = list(STATES)
    rows = []
    for i in range(n):
        o, d = rng.sample(states, 2)
        eq = rng.choices(list(EQUIPMENT_FACTOR), weights=[45, 25, 15, 8, 7])[0]
        base = 350 + 2.1 * miles(o, d)
        rate = round(base * EQUIPMENT_FACTOR[eq] * rng.lognormvariate(0, 0.12), -1)
        days_ago = rng.randint(0, 179)
        rows.append({"load_id": f"H{i:06d}", "origin_state": o, "destination_state": d, "equipment": eq,
                     "rate_usd": float(rate), "miles": round(miles(o, d)), "days_ago": days_ago,
                     "pickup_date": (as_of - timedelta(days=days_ago)).isoformat()})
    return rows


def demo_store() -> InMemoryStore:
    return InMemoryStore(rows=generate_rows())


def write_ndjson(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if k != "days_ago"}) + "\n")


if __name__ == "__main__":
    out = Path("data/lane_history.ndjson")
    out.parent.mkdir(exist_ok=True)
    write_ndjson(out, generate_rows())
    print(out)
