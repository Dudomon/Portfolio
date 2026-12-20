import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
os.environ.setdefault("FREIGHT_OPS_STORE", "memory")
os.environ["FREIGHT_OPS_TODAY"] = "2026-06-01"


@pytest.fixture
def store():
    from freight_ops import config
    from freight_ops.storage import InMemoryStore

    rows = []
    for i, rate in enumerate([2400, 2500, 2550, 2600, 2650, 2700, 2800, 2900]):
        rows.append({"origin_state": "TX", "destination_state": "GA", "equipment": "dry van",
                     "rate_usd": float(rate), "days_ago": 10 + i})
    rows.append({"origin_state": "TX", "destination_state": "GA", "equipment": "dry van",
                 "rate_usd": 9999.0, "days_ago": 200})  # outside the 90-day window
    s = InMemoryStore(rows=rows)
    config.set_store(s)
    yield s
    config.set_store(None)


@pytest.fixture
def tender():
    return {
        "reference": "LD123456", "shipper": "Blue Ridge Foods", "pickup_city": "Dallas", "pickup_state": "TX",
        "pickup_date": "2026-06-03", "delivery_city": "Atlanta", "delivery_state": "GA",
        "delivery_date": "2026-06-05", "equipment": "dry van", "weight_lbs": 42000, "commodity": "canned goods",
        "offered_rate_usd": None, "hazmat": False, "temperature_f": None,
    }
