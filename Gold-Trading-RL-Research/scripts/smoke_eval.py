"""Continuous out-of-sample replay of a smoke checkpoint on SYNTHETIC data (added for the public copy).

Mirrors the canonical evaluation used for the reported results
(``eval.build_env`` + ``eval.build_policy`` + ``eval.build_normalizer`` +
``eval.continuous_walk``): one continuous episode over the TEST split, no
weekly resets, frozen normaliser, deterministic actions, final open positions
marked to market minus the exit-cost reserve.

    python scripts/smoke_eval.py            # uses the latest smoke checkpoint

The numbers it prints come from a few hundred training steps on a random walk.
They only show that the evaluation path runs and reconciles.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from gold_rl import eval as evaluator  # noqa: E402
from gold_rl.run132_risk_observation import Run132Env  # noqa: E402


def main() -> int:
    default_run = ROOT / "artifacts/smoke/training_artifacts/SyntheticSmoke_Run136A_recipe"
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", default=str(default_run))
    parser.add_argument("--checkpoint", default="", help="defaults to the highest step in the run")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    checkpoint = Path(args.checkpoint) if args.checkpoint else sorted(
        (run_dir / "models/checkpoints").glob("checkpoint_step_*.pt"))[-1]
    config = evaluator.load_run_config(run_dir)
    config["env_config"].update(log_policy_trace=False, log_forward_close_counterfactuals=False,
                                build_entry_outcome_targets=False)
    metadata = json.loads(Path(config["env_config"]["metadata_path"]).read_text(encoding="utf-8"))
    geo = evaluator.continuous_geometry(metadata, "test")

    device = torch.device("cpu")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    env = evaluator.build_env(config, split="test", episode_max_steps=geo["episode_budget"],
                              eval_log_dir=run_dir / "smoke_eval_env", env_factory=Run132Env)
    try:
        if (env.decision_start, env.decision_end) != (geo["first"], geo["end"]):
            raise RuntimeError("Environment truncated the requested interval")
        policy = evaluator.build_policy(payload, env, device)
        normalizer = evaluator.build_normalizer(env, checkpoint_payload=payload, run_config=config)
        metrics, curve, ledger = evaluator.continuous_walk(env, policy, normalizer, device, geo["first"], geo["end"])
    finally:
        env.close()
    keep = ("steps", "entries", "trades", "wins", "losses", "win_rate", "net", "dd", "pf", "pf_status",
            "realized", "unrealized", "reserve", "open_positions")
    print(json.dumps({"checkpoint": checkpoint.name, "data": metadata.get("synthetic_data", "UNKNOWN"),
                      "split": "test", **{k: metrics[k] for k in keep}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
