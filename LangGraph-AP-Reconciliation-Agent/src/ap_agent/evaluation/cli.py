"""`ap-eval`: run the golden scenarios and gate on thresholds (exit 1 when below)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ap_agent.evaluation.dataset import load_scenarios, load_thresholds
from ap_agent.evaluation.report import to_json, to_markdown
from ap_agent.evaluation.runner import compute_metrics, evaluate_gates, run_all
from ap_agent.llm.fake import FakeLLM
from ap_agent.logging_setup import configure_logging
from ap_agent.policy import load_policy


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ap-eval", description=__doc__)
    parser.add_argument("--golden", type=Path, default=Path("evals/golden.jsonl"))
    parser.add_argument("--thresholds", type=Path, default=Path("evals/thresholds.toml"))
    parser.add_argument("--policy", type=Path, default=Path("config/reconciliation.toml"))
    parser.add_argument("--seed", type=Path, default=Path("data/seed.json"))
    parser.add_argument("--out", type=Path, default=Path("evals/reports/latest.md"))
    parser.add_argument("--only", nargs="*", help="Run only these scenario ids.")
    args = parser.parse_args(argv)

    # Evaluation output is the report; keep node logs out of the way unless they matter.
    configure_logging("WARNING", "text")

    scenarios = load_scenarios(args.golden)
    if args.only:
        scenarios = [s for s in scenarios if s.id in set(args.only)]
    thresholds = load_thresholds(args.thresholds)
    policy = load_policy(args.policy)

    # The suite runs offline with the scripted model by design; see docs/EVALUATION.md.
    model = FakeLLM().model
    results = run_all(scenarios, policy=policy, seed_path=args.seed, llm_factory=FakeLLM)
    metrics = compute_metrics(results)
    gates = evaluate_gates(metrics, thresholds)

    markdown = to_markdown(results, metrics, gates, model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(markdown, encoding="utf-8")
    args.out.with_suffix(".json").write_text(
        to_json(results, metrics, gates, model), encoding="utf-8"
    )

    print(f"model: {model} (scripted; measures graph and rules, not model quality)")
    for g in gates:
        print(
            f"  {g.name:<24} {g.value:7.3f}  {g.comparison} {g.threshold:<6.3f} "
            f"{'pass' if g.passed else 'FAIL'}"
        )
    print(f"scenarios passed: {metrics.scenarios_passed}/{metrics.scenarios}")
    for r in results:
        if not r.passed:
            failed = [c.name for c in r.trajectory_checks if not c.passed]
            print(f"  FAIL {r.scenario.id}: route={r.route} final={r.final_status} {failed}")
    print(f"report: {args.out}")
    return 0 if all(g.passed for g in gates) else 1


if __name__ == "__main__":
    sys.exit(main())
