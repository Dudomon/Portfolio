"""Runtime configuration from environment variables."""

from __future__ import annotations

import os
from datetime import date
from functools import lru_cache

from freight_ops.storage import BigQueryStore, InMemoryStore, Store

_store_override: Store | None = None


def model_name() -> str:
    return os.environ.get("FREIGHT_OPS_MODEL", "gemini-3.5-flash")


def project() -> str | None:
    return os.environ.get("GOOGLE_CLOUD_PROJECT")


def dataset() -> str:
    return os.environ.get("FREIGHT_OPS_DATASET", "freight_ops")


def bq_location() -> str:
    return os.environ.get("FREIGHT_OPS_BQ_LOCATION", "US")


def model_armor_templates() -> tuple[str | None, str | None]:
    """Full template resource names, e.g. projects/p/locations/us-central1/templates/t."""
    return os.environ.get("MODEL_ARMOR_PROMPT_TEMPLATE"), os.environ.get("MODEL_ARMOR_RESPONSE_TEMPLATE")


def analytics_enabled() -> bool:
    return os.environ.get("FREIGHT_OPS_AGENT_ANALYTICS", "false").lower() == "true"


def today() -> date:
    fixed = os.environ.get("FREIGHT_OPS_TODAY")  # pinned date for tests and evals
    return date.fromisoformat(fixed) if fixed else date.today()


def set_store(store: Store | None) -> None:
    """Inject a store (tests, local demo)."""
    global _store_override
    _store_override = store
    _cloud_store.cache_clear()


@lru_cache(maxsize=1)
def _cloud_store() -> Store:
    return BigQueryStore(project(), dataset(), bq_location())


def get_store() -> Store:
    if _store_override is not None:
        return _store_override
    if os.environ.get("FREIGHT_OPS_STORE", "bigquery") == "memory":
        from freight_ops.sample_data import demo_store

        set_store(demo_store())
        return _store_override
    return _cloud_store()
