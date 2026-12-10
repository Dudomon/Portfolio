"""End-to-end smoke run on SYNTHETIC data (added for the public copy).

1. Generates a synthetic M5 OHLCV series (seeded random walk, weekday bars only).
2. Builds a dataset bundle with the real pipeline: ``run131_feature_engine``
   (M5 grid checks, gap bookkeeping, M15 aggregation) and ``transformer``
   (features, labels, train-only normalisation stats), using the Run132 dataset
   config from ``configs/run132_m5_dataset_config.json``.
3. Adds the Run132 policy-observation metadata (ATR/stop channel) and the teacher
   reference medians, as the original dataset builder did.
4. Trains the Run136 A recipe (``configs/run136a_long_recipe.json``) for a few
   hundred environment steps on CPU with ``Run132Env``, the environment class the
   original training used, and writes checkpoints under ``--out``.

Only sizes are reduced (steps, rollout length, sequence length, minibatch,
episode length). Network, reward, masks and losses are the recipe's.
This verifies that the code runs; it says nothing about trading performance.

    python scripts/smoke_train.py --steps 512
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import fields
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gold_rl import train_recurrent_ppo_v1 as trainer_module  # noqa: E402
from gold_rl.run131_feature_engine import aggregate_m15, engine, raw_bundle  # noqa: E402
from gold_rl.run132_risk_observation import Run132Env, policy_metadata  # noqa: E402
from gold_rl.synthetic import SYNTHETIC_LABEL, synthetic_ohlcv, write_mt5_csv  # noqa: E402


def build_dataset(out: Path, weeks: int, seed: int) -> tuple[Path, Path]:
    start = 1_735_776_000  # 2025-01-02 00:00 UTC; only the calendar shape matters
    table = synthetic_ohlcv(start, start + weeks * 7 * 86400, 300, seed=seed, skip_weekends=True)
    write_mt5_csv(out / "synthetic_gold_m5.csv", table)

    module = engine()  # transformer.py with the Run131 numerically stable rolling_std
    saved = json.loads((ROOT / "configs/run132_m5_dataset_config.json").read_text(encoding="utf-8"))["config"]
    values = {f.name: saved[f.name] for f in fields(module.TransformerConfig) if f.name in saved}
    values.update(input_path=str(out / "synthetic_gold_m5.csv"), output_dir=str(out / "processed"))
    cfg = module.TransformerConfig(**values)

    raw = raw_bundle(table)
    m5 = {k: raw[k] for k in ("time_real", "open", "high", "low", "close", "tick_volume")}
    bundle = module.build_bundle(raw, cfg, include_future_targets=True,
                                 oracle_m5_data=m5, oracle_m15_data=aggregate_m15(raw))
    bundle["valid_mask"][-cfg.max_hold_bars:] = 0
    module.write_outputs(bundle, cfg)

    metadata_path = out / "processed" / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["bar_seconds"] = 300
    metadata["synthetic_data"] = SYNTHETIC_LABEL
    a, b = metadata["split_ranges"]["train"]
    valid = bundle["valid_mask"][a:b].astype(bool)
    names = metadata["feature_names"]["indicator_features"]
    metadata["run131_reference_medians"] = {
        name: float(np.nanmedian(bundle["indicator_features"][a:b][valid, names.index(name)]))
        for name in ("bollinger_bandwidth_20", "realized_vol_60_to_stop")}
    metadata["run131"] = {"training_boundary_guard": True}
    metadata = policy_metadata(metadata, bundle["atr14_points"], bundle["valid_mask"])
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    return out / "processed" / "dataset_bundle.npz", metadata_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "smoke"))
    parser.add_argument("--steps", type=int, default=512, help="total environment steps")
    parser.add_argument("--weeks", type=int, default=10, help="synthetic weeks of M5 bars")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    bundle_path, metadata_path = build_dataset(out, args.weeks, args.seed)
    print(f"[smoke] synthetic bundle written: {bundle_path} ({time.perf_counter() - t0:.1f}s)")

    recipe = json.loads((ROOT / "configs/run136a_long_recipe.json").read_text(encoding="utf-8"))["config"]
    known = {f.name for f in fields(trainer_module.RecurrentPPOConfig)}
    unknown = sorted(set(recipe) - known)
    if unknown:
        raise SystemExit(f"Recipe fields unknown to this trainer: {unknown}")
    recipe.update(
        experiment_tag="SyntheticSmoke_Run136A_recipe",
        artifact_root=str(out / "training_artifacts"),
        bundle_path=str(bundle_path), metadata_path=str(metadata_path),
        device="cpu", resume=False, seed=args.seed,
        # size reductions only
        total_timesteps=int(args.steps), n_steps=256, sequence_length=64, minibatch_size=128,
        update_epochs=2, checkpoint_every_steps=256, env_episode_max_steps=512,
        terminal_log_every_steps=256, mixed_precision=False,
    )
    config = trainer_module.RecurrentPPOConfig(**recipe)

    original = trainer_module.RevivalEnv
    trainer_module.RevivalEnv = Run132Env  # as run132_fresh_baseline.trainer_environment() did
    try:
        trainer = trainer_module.RecurrentPPOTrainer(config)
    finally:
        trainer_module.RevivalEnv = original
    try:
        trainer.train()
    finally:
        trainer.close()
    print(f"[smoke] finished global_step={trainer.state.global_step} updates={trainer.state.update} "
          f"in {time.perf_counter() - t0:.1f}s; artifacts under {out / 'training_artifacts'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
