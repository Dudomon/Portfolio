from __future__ import annotations

import contextlib
import copy
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from ap_agent.llm.base import LLMProvider
from ap_agent.llm.fake import FakeLLM
from ap_agent.policy import Policy, load_policy
from ap_agent.service import ReconciliationService
from ap_agent.tracing import Tracer

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "data" / "seed.json"
POLICY = ROOT / "config" / "reconciliation.toml"
GOLDEN = ROOT / "evals" / "golden.jsonl"
THRESHOLDS = ROOT / "evals" / "thresholds.toml"
SAMPLES = ROOT / "data" / "sample_invoices"

ServiceFactory = Callable[..., ReconciliationService]


@pytest.fixture
def policy() -> Policy:
    return load_policy(POLICY)


def sample(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((SAMPLES / f"{name}.json").read_text(encoding="utf-8"))
    return data


def golden_invoice(scenario_id: str) -> dict[str, Any]:
    for line in GOLDEN.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["id"] == scenario_id:
            invoice: dict[str, Any] = copy.deepcopy(row["invoice"])
            return invoice
    raise KeyError(scenario_id)


@pytest.fixture
def make_service(tmp_path: Path, policy: Policy) -> Iterator[ServiceFactory]:
    """Build services over the same SQLite files in tmp_path (seeded once)."""
    created: list[ReconciliationService] = []

    def factory(
        *,
        llm: LLMProvider | None = None,
        policy_override: Policy | None = None,
        tracer: Tracer | None = None,
    ) -> ReconciliationService:
        service = ReconciliationService(
            business_db=tmp_path / "ap.sqlite",
            checkpoint_db=tmp_path / "checkpoints.sqlite",
            policy=policy_override or policy,
            llm=llm or FakeLLM(),
            tracer=tracer,
        )
        if not service.repo.is_seeded():
            service.repo.seed_from_file(SEED)
        created.append(service)
        return service

    yield factory
    for service in created:
        with contextlib.suppress(Exception):  # some tests close services themselves
            service.close()
