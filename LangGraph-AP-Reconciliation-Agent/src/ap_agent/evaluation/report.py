"""Markdown and JSON reports for an evaluation run."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from ap_agent.evaluation.runner import GateResult, Metrics, ScenarioResult

_DISCLAIMER = (
    "These results were produced with the deterministic fake model. They measure the graph, "
    "the matching rules and the routing; they say nothing about the quality of a real model."
)


def _mark(ok: bool) -> str:
    return "pass" if ok else "FAIL"


def to_markdown(
    results: list[ScenarioResult], metrics: Metrics, gates: list[GateResult], model: str
) -> str:
    lines = [
        "# AP reconciliation evaluation",
        "",
        f"Model: `{model}`. {_DISCLAIMER}" if model.startswith("fake") else f"Model: `{model}`.",
        "",
        "## Gates",
        "",
        "| Metric | Value | Threshold | Result |",
        "| --- | --- | --- | --- |",
    ]
    for g in gates:
        lines.append(
            f"| {g.name} | {g.value:.3f} | {g.comparison} {g.threshold:.3f} | {_mark(g.passed)} |"
        )
    lines += [
        "",
        f"Scenarios passed end to end: {metrics.scenarios_passed}/{metrics.scenarios}.",
        "",
        "## Scenarios",
        "",
        "| Scenario | Route | Final | Discrepancies | Trajectory | Steps | Interrupts | Result |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        exp = r.scenario.expected
        route = r.route if r.decision_ok else f"{r.route} (expected {exp.route})"
        final = r.final_status if r.final_ok else f"{r.final_status} (expected {exp.final_status})"
        n_traj = len(r.trajectory_checks)
        n_ok = sum(c.passed for c in r.trajectory_checks)
        lines.append(
            f"| `{r.scenario.id}` | {route} | {final} | {_mark(r.discrepancies_ok)} | "
            f"{n_ok}/{n_traj} | {r.steps} | {r.interrupts} | {_mark(r.passed)} |"
        )
    failures = [r for r in results if not r.passed]
    if failures:
        lines += ["", "## Failures", ""]
        for r in failures:
            lines.append(f"### `{r.scenario.id}`")
            if r.error:
                lines.append(f"- error: {r.error}")
            if not r.discrepancies_ok:
                expected = sorted((c.value, b) for c, b in r.scenario.expected.discrepancies)
                lines.append(f"- discrepancies: got {sorted(r.discrepancies)}, expected {expected}")
            for c in r.trajectory_checks:
                if not c.passed:
                    lines.append(f"- trajectory: {c.name} failed ({c.detail})")
            lines.append(f"- visited: {' > '.join(r.visited)}")
            lines.append("")
    return "\n".join(lines) + "\n"


def to_json(
    results: list[ScenarioResult], metrics: Metrics, gates: list[GateResult], model: str
) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "metrics": asdict(metrics),
        "gates": [asdict(g) for g in gates],
        "scenarios": [
            {
                "id": r.scenario.id,
                "passed": r.passed,
                "route": r.route,
                "final_status": r.final_status,
                "decision_ok": r.decision_ok,
                "final_ok": r.final_ok,
                "discrepancies_ok": r.discrepancies_ok,
                "trajectory_ok": r.trajectory_ok,
                "steps": r.steps,
                "interrupts": r.interrupts,
                "visited": r.visited,
                "calls": r.calls,
                "failed_checks": [c.name for c in r.trajectory_checks if not c.passed],
                "error": r.error,
            }
            for r in results
        ],
    }
    return json.dumps(payload, indent=2)
