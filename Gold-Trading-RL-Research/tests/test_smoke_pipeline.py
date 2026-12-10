"""End-to-end smoke test on SYNTHETIC data (added for the public copy).

Runs scripts/smoke_train.py (synthetic M5 bars -> feature/label bundle ->
Run132Env -> Run136 A PPO recipe for 256 steps on CPU) and then
scripts/smoke_eval.py (canonical continuous replay of the saved checkpoint on
the synthetic TEST split). It checks that the pipeline runs and reconciles,
not that anything is profitable.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_train_then_continuous_eval(tmp_path):
    out = tmp_path / "smoke"
    subprocess.run([sys.executable, "-B", str(ROOT / "scripts/smoke_train.py"), "--out", str(out),
                    "--steps", "256", "--weeks", "8"], check=True, capture_output=True, text=True)
    run_dir = out / "training_artifacts" / "SyntheticSmoke_Run136A_recipe"
    checkpoints = sorted((run_dir / "models/checkpoints").glob("checkpoint_step_*.pt"))
    assert checkpoints and checkpoints[-1].name == "checkpoint_step_000000256.pt"
    done = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/smoke_eval.py"), "--run-dir", str(run_dir)],
                          check=True, capture_output=True, text=True)
    report = json.loads(done.stdout[done.stdout.index("{"):])
    assert report["data"] == "SYNTHETIC_RANDOM_WALK_NOT_MARKET_DATA"
    assert report["steps"] > 0
    assert report["entries"] == report["trades"] + report["open_positions"]
