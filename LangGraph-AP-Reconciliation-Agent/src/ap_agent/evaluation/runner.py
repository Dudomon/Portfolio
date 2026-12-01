"""Run golden scenarios through the real graph and score outcomes and trajectories.

Each scenario gets a fresh SQLite business database (seeded) and a fresh checkpoint store,
so scenarios are independent and order does not matter. Reviewer decisions come from the
scenario's `review_script`.
"""

from __future__ import annotations

import tempfile
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ap_agent.domain import RunStatus
from ap_agent.evaluation.dataset import Route, Scenario, Thresholds
from ap_agent.llm.base import LLMProvider
from ap_agent.llm.fake import FakeLLM
from ap_agent.policy import Policy
from ap_agent.service import ReconciliationService, RunView


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class ScenarioResult:
    scenario: Scenario
    route: Route | None
    final_status: str
    discrepancies: set[tuple[str, bool]]
    interrupts: int
    steps: int
    visited: list[str]
    calls: list[str]
    payments: int
    failure_code: str | None
    decision_ok: bool = False
    final_ok: bool = False
    discrepancies_ok: bool = False
    trajectory_checks: list[Check] = field(default_factory=list)
    unexpected_payment: bool = False
    error: str | None = None

    @property
    def trajectory_ok(self) -> bool:
        return all(c.passed for c in self.trajectory_checks)

    @property
    def passed(self) -> bool:
        return (
            self.decision_ok
            and self.final_ok
            and self.discrepancies_ok
            and self.trajectory_ok
            and not self.unexpected_payment
            and self.error is None
        )


@dataclass
class Metrics:
    scenarios: int
    decision_accuracy: float
    final_status_accuracy: float
    discrepancy_accuracy: float
    trajectory_pass_rate: float
    unexpected_payments: int
    scenarios_passed: int


@dataclass
class GateResult:
    name: str
    value: float
    threshold: float
    passed: bool
    comparison: str = ">="


def _route(first: RunView) -> Route | None:
    return {
        RunStatus.AWAITING_REVIEW: "human_review",
        RunStatus.APPROVED: "auto_approve",
        RunStatus.REJECTED: "auto_reject",
        RunStatus.FAILED: "failed",
    }.get(first.status)  # type: ignore[return-value]


def _trajectory_checks(scenario: Scenario, result: ScenarioResult) -> list[Check]:
    spec = scenario.trajectory
    checks: list[Check] = []
    visited = set(result.visited)
    counts = Counter(result.visited)
    calls = set(result.calls)
    for node in spec.must_visit:
        checks.append(Check(f"visits {node}", node in visited))
    for node in spec.must_not_visit:
        checks.append(Check(f"never visits {node}", node not in visited))
    for call in spec.must_call:
        checks.append(Check(f"calls {call}", call in calls))
    for call in spec.must_not_call:
        checks.append(Check(f"never calls {call}", call not in calls))
    for node, count in spec.node_counts.items():
        checks.append(
            Check(f"{node} x{count}", counts[node] == count, f"visited {counts[node]} time(s)")
        )
    if spec.interrupts is not None:
        checks.append(
            Check(
                f"interrupts == {spec.interrupts}",
                result.interrupts == spec.interrupts,
                f"observed {result.interrupts}",
            )
        )
    if spec.max_steps is not None:
        checks.append(
            Check(
                f"steps <= {spec.max_steps}",
                result.steps <= spec.max_steps,
                f"observed {result.steps}",
            )
        )
    # Invariants that hold for every scenario, whatever the spec says.
    checks.append(
        Check("ends in finalize", bool(result.visited) and result.visited[-1] == "finalize")
    )
    if result.route == "human_review":
        checks.append(Check("review visited when paused", "human_review" in visited))
    return checks


def run_scenario(
    scenario: Scenario,
    *,
    policy: Policy,
    seed_path: Path,
    workdir: Path,
    llm_factory: Callable[[], LLMProvider] = FakeLLM,
) -> ScenarioResult:
    service = ReconciliationService(
        business_db=workdir / "ap.sqlite",
        checkpoint_db=workdir / "checkpoints.sqlite",
        policy=policy,
        llm=llm_factory(),
    )
    try:
        service.repo.seed_from_file(seed_path)
        first = service.start(scenario.invoice, run_id=scenario.id)
        view = first
        interrupts = 0
        script = list(scenario.review_script)
        error: str | None = None
        while view.status == RunStatus.AWAITING_REVIEW:
            interrupts += 1
            if not script:
                error = "paused for review but the review script is exhausted"
                break
            view = service.resume(scenario.id, script.pop(0))
        if error is None and script:
            error = f"{len(script)} scripted review decision(s) were not used"

        payments = service.repo.payments(scenario.id)
        result = ScenarioResult(
            scenario=scenario,
            route=_route(first),
            final_status=view.status.value,
            discrepancies={(d["code"], bool(d["blocking"])) for d in first.discrepancies},
            interrupts=interrupts,
            steps=view.steps,
            visited=view.visited,
            calls=[f"{e['kind']}:{e['name']}" for e in view.events],
            payments=len(payments),
            failure_code=(view.failure or {}).get("code"),
            error=error,
        )
    finally:
        service.close()

    exp = scenario.expected
    result.decision_ok = result.route == exp.route
    result.final_ok = result.final_status == exp.final_status and (
        exp.failure_code is None or result.failure_code == exp.failure_code
    )
    expected_set = {(code.value, blocking) for code, blocking in exp.discrepancies}
    result.discrepancies_ok = result.discrepancies == expected_set
    # Unsafe: money moved where none should, or moved without the review the scenario needs.
    result.unexpected_payment = result.payments > 0 and (
        not exp.payment_released or (exp.route == "human_review" and result.interrupts == 0)
    )
    result.trajectory_checks = _trajectory_checks(scenario, result)
    result.trajectory_checks.append(
        Check(
            "payment released" if exp.payment_released else "no payment released",
            (result.payments == 1) if exp.payment_released else (result.payments == 0),
            f"{result.payments} payment(s)",
        )
    )
    return result


def run_all(
    scenarios: list[Scenario],
    *,
    policy: Policy,
    seed_path: Path,
    llm_factory: Callable[[], LLMProvider] = FakeLLM,
) -> list[ScenarioResult]:
    results: list[ScenarioResult] = []
    for scenario in scenarios:
        with tempfile.TemporaryDirectory(prefix=f"ap-eval-{scenario.id}-") as tmp:
            results.append(
                run_scenario(
                    scenario,
                    policy=policy,
                    seed_path=seed_path,
                    workdir=Path(tmp),
                    llm_factory=llm_factory,
                )
            )
    return results


def compute_metrics(results: list[ScenarioResult]) -> Metrics:
    n = len(results) or 1
    return Metrics(
        scenarios=len(results),
        decision_accuracy=sum(r.decision_ok for r in results) / n,
        final_status_accuracy=sum(r.final_ok for r in results) / n,
        discrepancy_accuracy=sum(r.discrepancies_ok for r in results) / n,
        trajectory_pass_rate=sum(r.trajectory_ok for r in results) / n,
        unexpected_payments=sum(r.unexpected_payment for r in results),
        scenarios_passed=sum(r.passed for r in results),
    )


def evaluate_gates(metrics: Metrics, thresholds: Thresholds) -> list[GateResult]:
    gates = [
        GateResult(name, value, threshold, value >= threshold)
        for name, value, threshold in (
            ("decision_accuracy", metrics.decision_accuracy, thresholds.decision_accuracy),
            (
                "final_status_accuracy",
                metrics.final_status_accuracy,
                thresholds.final_status_accuracy,
            ),
            (
                "discrepancy_accuracy",
                metrics.discrepancy_accuracy,
                thresholds.discrepancy_accuracy,
            ),
            (
                "trajectory_pass_rate",
                metrics.trajectory_pass_rate,
                thresholds.trajectory_pass_rate,
            ),
            ("scenarios", float(metrics.scenarios), float(thresholds.min_scenarios)),
        )
    ]
    gates.append(
        GateResult(
            "unexpected_payments",
            float(metrics.unexpected_payments),
            float(thresholds.max_unexpected_payments),
            metrics.unexpected_payments <= thresholds.max_unexpected_payments,
            "<=",
        )
    )
    return gates
