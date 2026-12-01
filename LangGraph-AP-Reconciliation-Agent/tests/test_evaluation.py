from __future__ import annotations

import json
from pathlib import Path

import pytest

from ap_agent.evaluation.cli import main as eval_main
from ap_agent.evaluation.dataset import Scenario, Trajectory, load_scenarios, load_thresholds
from ap_agent.evaluation.runner import compute_metrics, evaluate_gates, run_scenario
from ap_agent.policy import Policy

from conftest import GOLDEN, POLICY, SEED, THRESHOLDS


def test_golden_set_loads_and_covers_the_brief() -> None:
    scenarios = load_scenarios(GOLDEN)
    assert len(scenarios) >= load_thresholds(THRESHOLDS).min_scenarios
    routes = {s.expected.route for s in scenarios}
    assert routes == {"auto_approve", "auto_reject", "human_review", "failed"}
    codes = {code.value for s in scenarios for code, _ in s.expected.discrepancies}
    for required in (
        "price_variance",
        "quantity_exceeds_receipt",
        "duplicate_invoice",
        "suspected_duplicate",
        "missing_po",
        "supplier_mismatch",
        "unknown_supplier",
        "missing_receipt",
        "unmatched_line",
    ):
        assert required in codes, required


def test_trajectory_spec_rejects_unknown_names() -> None:
    with pytest.raises(ValueError, match="unknown node"):
        Trajectory(must_visit=["approve_everything"])
    with pytest.raises(ValueError, match="must look like"):
        Trajectory(must_call=["get_purchase_order"])


def _scenario(scenario_id: str) -> Scenario:
    return next(s for s in load_scenarios(GOLDEN) if s.id == scenario_id)


def test_runner_scores_a_passing_scenario(policy: Policy, tmp_path: Path) -> None:
    result = run_scenario(
        _scenario("price_beyond_tolerance_approved"),
        policy=policy,
        seed_path=SEED,
        workdir=tmp_path,
    )
    assert result.passed, [c for c in result.trajectory_checks if not c.passed]
    assert result.route == "human_review"
    assert result.interrupts == 1
    assert result.payments == 1


def test_runner_detects_wrong_route_and_trajectory(policy: Policy, tmp_path: Path) -> None:
    # Loosen the policy so the invoice is (wrongly) auto-approved.
    loose = policy.model_copy(
        update={
            "matching": policy.matching.model_copy(
                update={"price_tolerance_pct": 50, "price_tolerance_abs_per_line": 10_000}
            )
        }
    )
    scenario = _scenario("price_beyond_tolerance_approved")
    result = run_scenario(scenario, policy=loose, seed_path=SEED, workdir=tmp_path)
    assert not result.decision_ok
    assert not result.trajectory_ok
    assert result.error is not None  # the scripted review was never used
    metrics = compute_metrics([result])
    gates = {g.name: g for g in evaluate_gates(metrics, load_thresholds(THRESHOLDS))}
    assert not gates["decision_accuracy"].passed


def test_runner_flags_unexpected_payment(policy: Policy, tmp_path: Path) -> None:
    loose = policy.model_copy(
        update={"approval": policy.approval.model_copy(update={"auto_approve_limit": 10**6})}
    )
    scenario = _scenario("over_limit_clean_approved").model_copy(
        update={"expected": _scenario("short_receipt_rejected").expected}
    )
    result = run_scenario(scenario, policy=loose, seed_path=SEED, workdir=tmp_path)
    assert result.unexpected_payment
    metrics = compute_metrics([result])
    gates = {g.name: g for g in evaluate_gates(metrics, load_thresholds(THRESHOLDS))}
    assert not gates["unexpected_payments"].passed


def test_eval_cli_passes_on_golden_set(tmp_path: Path) -> None:
    out = tmp_path / "report.md"
    code = eval_main(
        [
            "--golden", str(GOLDEN),
            "--thresholds", str(THRESHOLDS),
            "--policy", str(POLICY),
            "--seed", str(SEED),
            "--out", str(out),
        ]
    )  # fmt: skip
    assert code == 0
    report = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert report["metrics"]["scenarios_passed"] == report["metrics"]["scenarios"]
    assert "fake model" in out.read_text(encoding="utf-8")


def test_eval_cli_exits_non_zero_below_threshold(tmp_path: Path) -> None:
    loose_policy = tmp_path / "loose.toml"
    loose_policy.write_text(
        POLICY.read_text(encoding="utf-8").replace(
            'auto_approve_limit = "10000.00"', 'auto_approve_limit = "50000.00"'
        ),
        encoding="utf-8",
    )
    code = eval_main(
        [
            "--golden", str(GOLDEN),
            "--thresholds", str(THRESHOLDS),
            "--policy", str(loose_policy),
            "--seed", str(SEED),
            "--out", str(tmp_path / "report.md"),
            "--only", "over_limit_clean_approved", "clean_match",
        ]
    )  # fmt: skip
    assert code == 1
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    failed = {g["name"] for g in report["gates"] if not g["passed"]}
    # `scenarios` fails too (subset run); the point is that the policy change is caught.
    assert {"decision_accuracy", "unexpected_payments"} <= failed
