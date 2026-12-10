#!/usr/bin/env python
"""Evaluate Revival checkpoints over a chosen step range."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import zipfile
from contextvars import ContextVar
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

from gold_rl.enhanced_vecnormalize import EnhancedVecNormalize, EnhancedVecNormalizeConfig
from gold_rl.policy_v1 import PolicyState, PolicyV1, PolicyV1Config
from gold_rl.revival import (
    ENTRY_OPERATIONAL_LABELS,
    MANAGEMENT_OPERATIONAL_LABELS,
    RevivalConfig,
    RevivalEnv,
)
from gold_rl.extracted_helpers import build_policy_decision_context


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Revival checkpoints by step range.")
    parser.add_argument("--run", required=True, help="Experiment tag under training_artifacts.")
    parser.add_argument("--artifact-root", default="training_artifacts")
    parser.add_argument("--screening", choices=("run131", "run132"), help="Frozen six-calendar-week checkpoint screening.")
    parser.add_argument("--screening-plan-only", action="store_true", help="Inspect metadata and checkpoint inventory; do not evaluate any policy.")
    parser.add_argument("--baseline-only", action="store_true", help="Run131: evaluate only the robot-folder baseline on the six VAL weeks.")
    parser.add_argument(
        "--split",
        default="val",
        choices=["train", "val", "test", "continuation"],
    )
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--episode-max-steps", type=int, default=13_790)
    parser.add_argument("--min-step", type=int, default=0)
    parser.add_argument("--max-step", type=int)
    parser.add_argument("--steps", help="Comma-separated explicit checkpoint steps to evaluate.")
    parser.add_argument("--every-nth", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start-index", type=int)
    parser.add_argument(
        "--start-indices",
        help=(
            "Comma-separated explicit evaluation anchors. Mutually exclusive "
            "with --start-index and --start-count > 1."
        ),
    )
    parser.add_argument(
        "--start-count",
        type=int,
        default=1,
        help=(
            "Deterministically spread this many evaluation anchors across the "
            "split. Results are aggregated per checkpoint by median and q25."
        ),
    )
    parser.add_argument(
        "--execution-cost-points",
        type=float,
        help="Eval-only override for the synthetic round-trip execution cost.",
    )
    parser.add_argument(
        "--position-slots",
        type=int,
        help=(
            "Eval-only override for concurrent position slots. Must match the "
            "checkpoint policy_config; use with an expanded checkpoint."
        ),
    )
    parser.add_argument(
        "--management-manual-close-deferral-bars",
        type=int,
        help=(
            "Eval-only deterministic continuation overlay. A valid manual close "
            "is deferred by this many completed bars; zero disables it."
        ),
    )
    parser.add_argument(
        "--management-long-max-hold-grace",
        action="store_true",
        help=(
            "Eval-only horizon overlay: extend healthy default-envelope longs "
            "past max-hold while the configured progress gates remain true."
        ),
    )
    parser.add_argument("--management-long-max-hold-grace-bars", type=int, default=64)
    parser.add_argument(
        "--management-long-max-hold-grace-min-pnl-to-target",
        type=float,
        default=0.25,
        help=(
            "Minimum current profit as a fraction of target for the grace to "
            "extend the horizon. Default is the approved 0.25; the loose 0.10 "
            "is REJECTED (AGENTS.md: failed Run113H val)."
        ),
    )
    parser.add_argument(
        "--management-long-max-hold-grace-min-mfe-to-target",
        type=float,
        default=0.25,
    )
    parser.add_argument(
        "--management-long-max-hold-grace-min-retained-mfe",
        type=float,
        default=0.50,
    )
    range_filter_group = parser.add_mutually_exclusive_group()
    range_filter_group.add_argument(
        "--entry-long-range-quality-band-filter",
        dest="entry_long_range_quality_band_filter_enabled",
        action="store_true",
        help=(
            "Eval-only override that enables the causal long range-reversion "
            "quality rejection bands. All four band limits are required."
        ),
    )
    range_filter_group.add_argument(
        "--no-entry-long-range-quality-band-filter",
        dest="entry_long_range_quality_band_filter_enabled",
        action="store_false",
        help="Eval-only override that disables the long range quality filter.",
    )
    parser.set_defaults(entry_long_range_quality_band_filter_enabled=None)
    parser.add_argument("--entry-long-range-quality-reject-low-min", type=float)
    parser.add_argument("--entry-long-range-quality-reject-low-max", type=float)
    parser.add_argument("--entry-long-range-quality-reject-mid-min", type=float)
    parser.add_argument("--entry-long-range-quality-reject-mid-max", type=float)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--deterministic", action="store_true", default=True)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument(
        "--zero-long-context",
        action="store_true",
        help=(
            "Eval-only ablation for actor_sequence_core=gru_retnet_concat: "
            "keep the RetNet state updating but zero its fusion contribution."
        ),
    )
    parser.add_argument(
        "--reset-actor-recurrent-state",
        action="store_true",
        help=(
            "Eval-only memory ablation: zero actor_gru_h before every decision, "
            "leaving the critic recurrent state untouched."
        ),
    )
    parser.add_argument(
        "--zero-market-micro-feature",
        help=(
            "Eval-only observation ablation. After normalization, zero every "
            "lag of the named micro feature while preserving all shapes."
        ),
    )
    parser.add_argument(
        "--log-trade-events",
        action="store_true",
        help=(
            "Write eval trade_open/trade_close events under analysis/eval/env_logs. "
            "Useful for close-level diagnostics; disabled by default."
        ),
    )
    return parser.parse_args()


def resolve_entry_long_range_quality_override(
    args: argparse.Namespace,
) -> tuple[bool | None, tuple[float, float, float, float] | None]:
    enabled = getattr(args, "entry_long_range_quality_band_filter_enabled", None)
    raw_values = (
        getattr(args, "entry_long_range_quality_reject_low_min", None),
        getattr(args, "entry_long_range_quality_reject_low_max", None),
        getattr(args, "entry_long_range_quality_reject_mid_min", None),
        getattr(args, "entry_long_range_quality_reject_mid_max", None),
    )
    provided = tuple(value is not None for value in raw_values)
    if any(provided) and not all(provided):
        raise ValueError(
            "Long range quality eval override requires all four band limits."
        )
    if not any(provided):
        if enabled is True:
            raise ValueError(
                "--entry-long-range-quality-band-filter requires all four band limits."
            )
        return enabled, None
    if enabled is False:
        raise ValueError(
            "Long range quality band limits cannot be combined with the disable flag."
        )

    bands = tuple(float(value) for value in raw_values)
    if not all(math.isfinite(value) for value in bands):
        raise ValueError("Long range quality band limits must be finite.")
    low_min, low_max, mid_min, mid_max = bands
    if low_min >= low_max or mid_min >= mid_max:
        raise ValueError("Each long range quality rejection band requires min < max.")
    if low_max > mid_min:
        raise ValueError("Long range quality rejection bands must not overlap.")
    return True, bands


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def parse_checkpoint_step(path: Path) -> int:
    stem = path.stem
    if not stem.startswith("checkpoint_step_"):
        raise ValueError(f"Unsupported checkpoint name: {path.name}")
    return int(stem.replace("checkpoint_step_", ""))


def safe_mean(values: Iterable[float]) -> float | None:
    values = list(values)
    if not values:
        return None
    return float(sum(values) / len(values))


def payoff_ratio(avg_win_usd: float | None, avg_loss_usd: float | None) -> float | None:
    if avg_win_usd is None or avg_loss_usd is None:
        return None
    loss_magnitude = abs(avg_loss_usd)
    if loss_magnitude <= 0.0:
        return None
    return float(avg_win_usd / loss_magnitude)


def new_regime_stats() -> dict[str, Any]:
    return {
        "entry_count": 0,
        "trade_count": 0,
        "win_count": 0,
        "loss_count": 0,
        "breakeven_count": 0,
        "net_points": 0.0,
        "net_usd": 0.0,
        "gross_profit_usd": 0.0,
        "gross_loss_usd": 0.0,
        "win_points": [],
        "loss_points": [],
        "hold_bars": [],
        "tp_capture": [],
        "sl_usage": [],
        "mfe_capture": [],
        "auto_tp_count": 0,
        "auto_stop_count": 0,
        "manual_close_count": 0,
    }


def summarize_regime_stats(regime_stats: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for regime, stats in sorted(regime_stats.items(), key=lambda item: item[0]):
        trade_count = int(stats.get("trade_count", 0))
        win_count = int(stats.get("win_count", 0))
        gross_loss = float(stats.get("gross_loss_usd", 0.0))
        gross_profit = float(stats.get("gross_profit_usd", 0.0))
        summary[str(regime)] = {
            "entry_count": int(stats.get("entry_count", 0)),
            "trade_count": trade_count,
            "win_count": win_count,
            "loss_count": int(stats.get("loss_count", 0)),
            "breakeven_count": int(stats.get("breakeven_count", 0)),
            "win_rate": (win_count / trade_count) if trade_count > 0 else None,
            "profit_factor": (gross_profit / gross_loss) if gross_loss > 0.0 else None,
            "net_points": float(stats.get("net_points", 0.0)),
            "net_usd": float(stats.get("net_usd", 0.0)),
            "avg_win_points": safe_mean(float(value) for value in stats.get("win_points", [])),
            "avg_loss_points": safe_mean(float(value) for value in stats.get("loss_points", [])),
            "avg_hold_bars": safe_mean(float(value) for value in stats.get("hold_bars", [])),
            "avg_tp_capture_ratio": safe_mean(float(value) for value in stats.get("tp_capture", [])),
            "avg_sl_usage_ratio": safe_mean(float(value) for value in stats.get("sl_usage", [])),
            "avg_mfe_capture_ratio": safe_mean(float(value) for value in stats.get("mfe_capture", [])),
            "auto_tp_count": int(stats.get("auto_tp_count", 0)),
            "auto_stop_count": int(stats.get("auto_stop_count", 0)),
            "manual_close_count": int(stats.get("manual_close_count", 0)),
        }
    return summary


def ranked_results(results: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    def rank_key(item: Mapping[str, Any]) -> tuple[float, float, float, float, float, float]:
        if int(item.get("multi_start_count", 1)) > 1:
            median_net = float(item.get("multi_start_median_net_usd", float("-inf")))
            q25_net = float(item.get("multi_start_q25_net_usd", float("-inf")))
            positive_rate = float(item.get("multi_start_positive_rate", float("-inf")))
            profit_factor = float(item.get("global_profit_factor", float("-inf")))
            drawdown = float(item.get("final_drawdown_usd", float("inf")))
            payoff = item.get("global_payoff")
            payoff_value = float(payoff) if payoff is not None else float("-inf")
            return (median_net, q25_net, positive_rate, profit_factor, -drawdown, payoff_value)
        equity = float(item.get("final_equity_usd", float("-inf")))
        profit_factor = float(item.get("global_profit_factor", float("-inf")))
        drawdown = float(item.get("final_drawdown_usd", float("inf")))
        payoff = item.get("global_payoff")
        payoff_value = float(payoff) if payoff is not None else float("-inf")
        win_rate = float(item.get("global_win_rate", float("-inf")))
        reward_per_step = item.get("reward_per_step")
        reward_value = float(reward_per_step) if reward_per_step is not None else float("-inf")
        return (equity, profit_factor, -drawdown, payoff_value, win_rate, reward_value)

    sorted_items = sorted((dict(item) for item in results), key=rank_key, reverse=True)
    for index, item in enumerate(sorted_items, start=1):
        item["rank"] = index
    return sorted_items


def _median_optional(results: Sequence[Mapping[str, Any]], key: str) -> float | None:
    values = [
        float(item[key])
        for item in results
        if item.get(key) is not None and math.isfinite(float(item[key]))
    ]
    return float(np.median(values)) if values else None


def aggregate_multi_start_results(
    start_results: Sequence[Mapping[str, Any]],
    *,
    initial_equity_usd: float,
) -> dict[str, Any]:
    """Collapse like-for-like starts into one robust checkpoint result."""
    if not start_results:
        raise ValueError("start_results must not be empty")
    if len({int(item["checkpoint_step"]) for item in start_results}) != 1:
        raise ValueError("All multi-start results must belong to one checkpoint")

    net_values = np.asarray(
        [
            float(item["final_equity_usd"]) - float(initial_equity_usd)
            for item in start_results
        ],
        dtype=np.float64,
    )
    result = dict(start_results[0])
    median_fields = (
        "final_peak_usd",
        "final_drawdown_usd",
        "global_win_rate",
        "global_profit_factor",
        "global_avg_win_usd",
        "global_avg_loss_usd",
        "global_payoff",
        "avg_win_points",
        "avg_loss_points",
        "avg_tp_capture_ratio",
        "avg_sl_usage_ratio",
        "avg_mfe_capture_ratio",
        "global_trades_per_day",
        "reward_per_step",
    )
    for key in median_fields:
        result[key] = _median_optional(start_results, key)
    count_fields = (
        "global_trade_count",
        "global_entry_count",
        "global_manual_close_count",
        "global_auto_tp_count",
        "global_auto_stop_count",
        "total_eval_steps",
    )
    for key in count_fields:
        value = _median_optional(start_results, key)
        result[key] = int(round(value)) if value is not None else 0

    median_net = float(np.median(net_values))
    result.update(
        {
            "final_equity_usd": float(initial_equity_usd) + median_net,
            "multi_start_count": len(start_results),
            "multi_start_indices": [int(item["start_index"]) for item in start_results],
            "multi_start_median_net_usd": median_net,
            "multi_start_q25_net_usd": float(np.quantile(net_values, 0.25)),
            "multi_start_min_net_usd": float(np.min(net_values)),
            "multi_start_max_net_usd": float(np.max(net_values)),
            "multi_start_positive_rate": float(np.mean(net_values > 0.0)),
            "multi_start_net_std_usd": float(np.std(net_values)),
            "start_results": [dict(item) for item in start_results],
            "start_index": None,
            "episode_summaries": [],
            "regime_performance": {},
            "mean_head_entropy": {},
            "action_counts": {},
        }
    )
    return result


def tensor_action_dict(actions: Mapping[str, torch.Tensor]) -> dict[str, int]:
    return {name: int(tensor.squeeze().item()) for name, tensor in actions.items()}


def reset_actor_recurrent_state(state: PolicyState) -> PolicyState:
    """Return a state with actor recurrence erased and critic recurrence preserved."""
    return PolicyState(
        actor_lstm_h=state.actor_lstm_h,
        actor_lstm_c=state.actor_lstm_c,
        actor_gru_h=torch.zeros_like(state.actor_gru_h),
        critic_gru_h=state.critic_gru_h,
    )


def action_counts_to_labels(counts: dict[str, dict[int, int]], labels: Mapping[str, list[str]]) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for head, head_counts in counts.items():
        head_labels = labels.get(head, [])
        labeled: dict[str, int] = {}
        for index, count in sorted(head_counts.items(), key=lambda item: item[0]):
            if 0 <= index < len(head_labels):
                labeled[str(head_labels[index])] = int(count)
            else:
                labeled[str(index)] = int(count)
        result[head] = labeled
    return result


def load_run_config(run_dir: Path) -> dict[str, Any]:
    config_path = run_dir / "training_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing training config: {config_path}")
    return json.loads(config_path.read_text(encoding="utf-8"))


def select_checkpoints(run_dir: Path, *, min_step: int, max_step: int | None, every_nth: int, limit: int | None) -> list[Path]:
    checkpoint_dir = run_dir / "models" / "checkpoints"
    candidates = sorted(checkpoint_dir.glob("checkpoint_step_*.pt"), key=parse_checkpoint_step)
    filtered = [
        path
        for path in candidates
        if parse_checkpoint_step(path) >= min_step and (max_step is None or parse_checkpoint_step(path) <= max_step)
    ]
    if every_nth > 1:
        filtered = filtered[::every_nth]
    if limit is not None:
        filtered = filtered[: max(limit, 0)]
    return filtered


def parse_explicit_steps(steps_arg: str) -> list[int]:
    steps: list[int] = []
    for raw_part in steps_arg.split(","):
        part = raw_part.strip()
        if not part:
            continue
        steps.append(int(part))
    if not steps:
        raise ValueError("No valid steps were provided in --steps.")
    return steps


def parse_explicit_start_indices(start_indices_arg: str) -> list[int]:
    indices: list[int] = []
    for raw_part in start_indices_arg.split(","):
        part = raw_part.strip()
        if not part:
            continue
        indices.append(int(part))
    if not indices:
        raise ValueError("No valid indices were provided in --start-indices.")
    return list(dict.fromkeys(indices))


def evenly_spaced_start_indices(
    *,
    decision_start: int,
    decision_end: int,
    valid_mask: np.ndarray,
    coverage_steps: int,
    count: int,
) -> list[int]:
    """Choose deterministic split-wide anchors without wrapping an evaluation."""
    if count <= 0:
        raise ValueError("count must be >= 1")
    first = int(decision_start)
    last = max(first, int(decision_end) - max(int(coverage_steps), 1) - 1)
    raw = np.linspace(first, last, num=count, dtype=np.int64)
    anchors: list[int] = []
    for raw_index in raw:
        candidate = int(raw_index)
        while candidate <= last and not bool(valid_mask[candidate]):
            candidate += 1
        if candidate > last:
            candidate = int(raw_index)
            while candidate >= first and not bool(valid_mask[candidate]):
                candidate -= 1
        if candidate < first or candidate > last:
            raise RuntimeError(
                f"No valid evaluation anchor near index {int(raw_index)}."
            )
        if candidate not in anchors:
            anchors.append(candidate)
    if len(anchors) != count:
        raise RuntimeError(
            f"Requested {count} distinct starts but only resolved {len(anchors)}."
        )
    return anchors


def select_checkpoints_by_steps(run_dir: Path, steps: Iterable[int]) -> list[Path]:
    checkpoint_dir = run_dir / "models" / "checkpoints"
    selected: list[Path] = []
    missing: list[int] = []
    for step in steps:
        path = checkpoint_dir / f"checkpoint_step_{int(step):09d}.pt"
        if path.exists():
            selected.append(path)
        else:
            missing.append(int(step))
    if missing:
        missing_str = ", ".join(str(step) for step in missing)
        raise FileNotFoundError(f"Missing requested checkpoints: {missing_str}")
    return selected


def build_env(
    run_config: Mapping[str, Any],
    *,
    split: str,
    episode_max_steps: int,
    eval_log_dir: Path,
    execution_cost_points: float | None = None,
    position_slots: int | None = None,
    management_manual_close_deferral_bars: int | None = None,
    management_long_max_hold_grace_enabled: bool | None = None,
    management_long_max_hold_grace_bars: int = 64,
    management_long_max_hold_grace_min_pnl_to_target: float = 0.25,
    management_long_max_hold_grace_min_mfe_to_target: float = 0.25,
    management_long_max_hold_grace_min_retained_mfe: float = 0.50,
    entry_long_range_quality_band_filter_enabled: bool | None = None,
    entry_long_range_quality_bands: tuple[float, float, float, float] | None = None,
    log_trade_events: bool = False,
    eval_run_name: str | None = None,
    env_factory=None,
) -> RevivalEnv:
    env_payload = dict(run_config.get("env_config", {}))
    if position_slots is not None:
        env_payload["position_slots"] = int(position_slots)
    if execution_cost_points is not None:
        if float(execution_cost_points) < 0.0:
            raise ValueError("execution_cost_points must be >= 0")
        env_payload["slippage_points"] = float(execution_cost_points)
    if management_manual_close_deferral_bars is not None:
        if int(management_manual_close_deferral_bars) < 0:
            raise ValueError("management_manual_close_deferral_bars must be >= 0")
        env_payload["management_manual_close_deferral_bars"] = int(
            management_manual_close_deferral_bars
        )
    if management_long_max_hold_grace_enabled is not None:
        if int(management_long_max_hold_grace_bars) < 0:
            raise ValueError("management_long_max_hold_grace_bars must be >= 0")
        grace_thresholds = (
            float(management_long_max_hold_grace_min_pnl_to_target),
            float(management_long_max_hold_grace_min_mfe_to_target),
            float(management_long_max_hold_grace_min_retained_mfe),
        )
        if not all(math.isfinite(value) for value in grace_thresholds):
            raise ValueError("management_long_max_hold_grace thresholds must be finite")
        env_payload.update(
            {
                "management_long_max_hold_grace_enabled": bool(
                    management_long_max_hold_grace_enabled
                ),
                "management_long_max_hold_grace_bars": int(
                    management_long_max_hold_grace_bars
                ),
                "management_long_max_hold_grace_min_pnl_to_target": grace_thresholds[0],
                "management_long_max_hold_grace_min_mfe_to_target": grace_thresholds[1],
                "management_long_max_hold_grace_min_retained_mfe": grace_thresholds[2],
            }
        )
    if entry_long_range_quality_band_filter_enabled is not None:
        env_payload["entry_long_range_quality_band_filter_enabled"] = bool(
            entry_long_range_quality_band_filter_enabled
        )
    if entry_long_range_quality_bands is not None:
        low_min, low_max, mid_min, mid_max = entry_long_range_quality_bands
        env_payload.update(
            {
                "entry_long_range_quality_reject_low_min": float(low_min),
                "entry_long_range_quality_reject_low_max": float(low_max),
                "entry_long_range_quality_reject_mid_min": float(mid_min),
                "entry_long_range_quality_reject_mid_max": float(mid_max),
            }
        )
    env_payload.update(
        {
            "split": split,
            "episode_max_steps": episode_max_steps,
            "random_reset": False,
            "log_dir": str(eval_log_dir),
            "run_name": eval_run_name or f"{env_payload.get('run_name', 'revival')}_eval",
            "metric_checkpoint_steps": (),
            "log_observation_vectors": False,
            "log_action_masks": False,
            "log_policy_trace": False,
            "log_reward_breakdown": False,
            "log_trade_events": bool(log_trade_events),
            "log_step_summary": False,
            "flush_logs_every_step": False,
            "flush_logs_every_n_events": 512,
        }
    )
    return (env_factory or RevivalEnv)(RevivalConfig(**env_payload))


def resolve_multi_start_indices(
    run_config: Mapping[str, Any],
    *,
    split: str,
    episodes: int,
    episode_max_steps: int,
    explicit_indices: Sequence[int] | None,
    start_count: int,
    eval_log_dir: Path,
    execution_cost_points: float | None = None,
    position_slots: int | None = None,
    management_long_max_hold_grace_enabled: bool | None = None,
    management_long_max_hold_grace_bars: int = 64,
    management_long_max_hold_grace_min_pnl_to_target: float = 0.25,
    management_long_max_hold_grace_min_mfe_to_target: float = 0.25,
    management_long_max_hold_grace_min_retained_mfe: float = 0.50,
    entry_long_range_quality_band_filter_enabled: bool | None = None,
    entry_long_range_quality_bands: tuple[float, float, float, float] | None = None,
) -> list[int]:
    probe_env = build_env(
        run_config,
        split=split,
        episode_max_steps=episode_max_steps,
        eval_log_dir=eval_log_dir,
        execution_cost_points=execution_cost_points,
        position_slots=position_slots,
        management_long_max_hold_grace_enabled=(
            management_long_max_hold_grace_enabled
        ),
        management_long_max_hold_grace_bars=management_long_max_hold_grace_bars,
        management_long_max_hold_grace_min_pnl_to_target=(
            management_long_max_hold_grace_min_pnl_to_target
        ),
        management_long_max_hold_grace_min_mfe_to_target=(
            management_long_max_hold_grace_min_mfe_to_target
        ),
        management_long_max_hold_grace_min_retained_mfe=(
            management_long_max_hold_grace_min_retained_mfe
        ),
        entry_long_range_quality_band_filter_enabled=(
            entry_long_range_quality_band_filter_enabled
        ),
        entry_long_range_quality_bands=entry_long_range_quality_bands,
        log_trade_events=False,
        eval_run_name="eval_start_resolver",
    )
    try:
        coverage_steps = (
            int(episodes) * int(episode_max_steps)
            + int(getattr(probe_env, "max_hold_bars", 0))
        )
        last = max(
            int(probe_env.decision_start),
            int(probe_env.decision_end) - coverage_steps - 1,
        )
        if explicit_indices is not None:
            resolved = [
                coerce_start_index(probe_env, int(index))
                for index in explicit_indices
            ]
            if len(set(resolved)) != len(resolved):
                raise ValueError("--start-indices resolved to duplicate valid anchors")
            if any(index > last for index in resolved):
                raise ValueError(
                    "A --start-indices anchor would wrap the requested coverage; "
                    f"last safe start is {last}."
                )
            return resolved
        return evenly_spaced_start_indices(
            decision_start=int(probe_env.decision_start),
            decision_end=int(probe_env.decision_end),
            valid_mask=np.asarray(probe_env.valid_mask, dtype=bool),
            coverage_steps=coverage_steps,
            count=int(start_count),
        )
    finally:
        probe_env.close()


def build_normalizer(
    env: RevivalEnv,
    *,
    checkpoint_payload: Mapping[str, Any],
    run_config: Mapping[str, Any],
) -> EnhancedVecNormalize:
    obs_cfg = run_config.get("obs_normalizer_config", {})
    normalizer = EnhancedVecNormalize.from_metadata(
        env.metadata,
        market_features_dim=env.market_features_dim,
        position_features_dim=env.position_features_dim,
        bypass_features_dim=env.bypass_features_dim,
        oracle_fast_context_dim=env.oracle_fast_context_dim,
        oracle_mid_context_dim=env.oracle_mid_context_dim,
        oracle_slow_context_dim=env.oracle_slow_context_dim,
        micro_window=env.micro_window,
        config=EnhancedVecNormalizeConfig(
            ema_decay=float(obs_cfg.get("ema_decay", 0.999)),
            epsilon=float(obs_cfg.get("epsilon", 1e-5)),
            use_raw_clip=bool(obs_cfg.get("use_raw_clip", True)),
            market_clip_obs=float(obs_cfg.get("market_clip_obs", 8.0)),
            position_clip_obs=float(obs_cfg.get("position_clip_obs", 6.0)),
            bypass_clip_obs=float(obs_cfg.get("bypass_clip_obs", 6.0)),
            oracle_context_clip_obs=float(obs_cfg.get("oracle_context_clip_obs", 6.0)),
            normalize_oracle_contexts=bool(obs_cfg.get("normalize_oracle_contexts", False)),
        ),
        training=False,
    )
    checkpoint_state = checkpoint_payload.get("obs_normalizer_state")
    if checkpoint_state:
        normalizer.load_state_dict(checkpoint_state)
    if bool(getattr(env.config, "raw_account_zero_spread", False)):
        normalizer.force_constant_features(
            "market_features",
            env.raw_spread_market_feature_indices(),
            value=0.0,
        )
    return normalizer


def build_policy(
    checkpoint_payload: Mapping[str, Any],
    env: RevivalEnv,
    device: torch.device,
    *,
    zero_long_context: bool = False,
) -> PolicyV1:
    payload_cfg = checkpoint_payload.get("policy_config")
    if not payload_cfg:
        raise RuntimeError(
            "Checkpoint missing policy_config payload; refusing to evaluate because "
            "sequence-core/state dimensions and oracle policy knobs cannot be inferred safely."
        )
    policy_config = PolicyV1Config(**payload_cfg)
    policy = PolicyV1(policy_config).to(device)
    policy.load_state_dict(checkpoint_payload["policy_state_dict"])
    if zero_long_context:
        if policy.config.actor_sequence_core != "gru_retnet_concat" or policy.actor_long_context is None:
            raise RuntimeError("--zero-long-context requires actor_sequence_core=gru_retnet_concat.")
        policy.actor_long_context.force_zero_long_branch = True
    policy.eval()
    return policy


def load_step_tensors(
    obs: Mapping[str, Any],
    device: torch.device,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    dict[str, torch.Tensor],
]:
    market = torch.from_numpy(np.asarray(obs["market_features"], dtype=np.float32)).to(device).unsqueeze(0)
    position = torch.from_numpy(np.asarray(obs["position_features"], dtype=np.float32)).to(device).unsqueeze(0)
    bypass = torch.from_numpy(np.asarray(obs["bypass_features"], dtype=np.float32)).to(device).unsqueeze(0)
    oracle_fast = torch.from_numpy(np.asarray(obs["oracle_context_fast"], dtype=np.float32)).to(device).unsqueeze(0)
    oracle_mid = torch.from_numpy(np.asarray(obs["oracle_context_mid"], dtype=np.float32)).to(device).unsqueeze(0)
    oracle_slow = torch.from_numpy(np.asarray(obs["oracle_context_slow"], dtype=np.float32)).to(device).unsqueeze(0)
    episode_start = torch.tensor([bool(obs["episode_start"])], dtype=torch.bool, device=device)
    masks = {
        name: torch.from_numpy(np.asarray(mask, dtype=np.bool_)).to(device).unsqueeze(0)
        for name, mask in obs["action_masks"].items()
    }
    return market, position, bypass, oracle_fast, oracle_mid, oracle_slow, episode_start, masks


def market_micro_feature_indices(env: RevivalEnv, feature_name: str) -> tuple[int, ...]:
    micro_names = [
        str(name)
        for name in env.metadata.get("feature_names", {}).get("micro_features", [])
    ]
    if feature_name not in micro_names:
        raise ValueError(
            f"Unknown micro feature {feature_name!r}; available={micro_names}"
        )
    micro_dim = len(micro_names)
    column = micro_names.index(feature_name)
    return tuple(
        row * micro_dim + column
        for row in range(int(env.micro_window))
    )


def zero_normalized_market_indices(
    obs: Mapping[str, Any],
    indices: tuple[int, ...],
) -> dict[str, Any]:
    if not indices:
        return dict(obs)
    ablated = dict(obs)
    market = np.asarray(obs["market_features"], dtype=np.float32).copy()
    market[np.asarray(indices, dtype=np.int64)] = 0.0
    ablated["market_features"] = market
    return ablated


def coerce_start_index(env: RevivalEnv, index: int) -> int:
    candidate = int(index)
    if not (env.decision_start <= candidate < env.decision_end):
        candidate = env.decision_start
    while candidate < env.decision_end and not bool(env.valid_mask[candidate]):
        candidate += 1
    if candidate >= env.decision_end:
        candidate = env.decision_start
        while candidate < env.decision_end and not bool(env.valid_mask[candidate]):
            candidate += 1
    if candidate >= env.decision_end:
        raise RuntimeError("No valid start index available for evaluation.")
    return candidate


def next_episode_start_index(env: RevivalEnv) -> int:
    current_index = int(env.current_index)
    if current_index >= env.decision_end:
        return int(env.decision_start)
    return coerce_start_index(env, current_index)


def evaluate_checkpoint(
    checkpoint_path: Path,
    *,
    run_dir: Path,
    run_config: Mapping[str, Any],
    split: str,
    episodes: int,
    episode_max_steps: int,
    start_index: int | None,
    device: torch.device,
    deterministic: bool,
    use_amp: bool,
    zero_long_context: bool,
    reset_actor_recurrent_state_each_step: bool,
    zero_market_micro_feature: str | None,
    eval_log_dir: Path,
    execution_cost_points: float | None = None,
    position_slots: int | None = None,
    management_manual_close_deferral_bars: int | None = None,
    management_long_max_hold_grace_enabled: bool | None = None,
    management_long_max_hold_grace_bars: int = 64,
    management_long_max_hold_grace_min_pnl_to_target: float = 0.25,
    management_long_max_hold_grace_min_mfe_to_target: float = 0.25,
    management_long_max_hold_grace_min_retained_mfe: float = 0.50,
    entry_long_range_quality_band_filter_enabled: bool | None = None,
    entry_long_range_quality_bands: tuple[float, float, float, float] | None = None,
    log_trade_events: bool = False,
) -> dict[str, Any]:
    checkpoint_payload = torch.load(checkpoint_path, map_location="cpu")
    env = build_env(
        run_config,
        split=split,
        episode_max_steps=episode_max_steps,
        eval_log_dir=eval_log_dir,
        execution_cost_points=execution_cost_points,
        position_slots=position_slots,
        management_manual_close_deferral_bars=management_manual_close_deferral_bars,
        management_long_max_hold_grace_enabled=(
            management_long_max_hold_grace_enabled
        ),
        management_long_max_hold_grace_bars=management_long_max_hold_grace_bars,
        management_long_max_hold_grace_min_pnl_to_target=(
            management_long_max_hold_grace_min_pnl_to_target
        ),
        management_long_max_hold_grace_min_mfe_to_target=(
            management_long_max_hold_grace_min_mfe_to_target
        ),
        management_long_max_hold_grace_min_retained_mfe=(
            management_long_max_hold_grace_min_retained_mfe
        ),
        entry_long_range_quality_band_filter_enabled=(
            entry_long_range_quality_band_filter_enabled
        ),
        entry_long_range_quality_bands=entry_long_range_quality_bands,
        log_trade_events=bool(log_trade_events),
        eval_run_name=(
            f"{run_config.get('run_name', run_dir.name)}_eval_{split}_"
            f"step_{parse_checkpoint_step(checkpoint_path):09d}"
        ),
    )
    try:
        policy = build_policy(checkpoint_payload, env, device, zero_long_context=zero_long_context)
        normalizer = build_normalizer(env, checkpoint_payload=checkpoint_payload, run_config=run_config)
        policy_state = policy.initial_state(1, device=device)
        reference_policy_state = policy.initial_state(1, device=device)
        ablated_market_indices = (
            market_micro_feature_indices(env, zero_market_micro_feature)
            if zero_market_micro_feature
            else ()
        )
        action_change_counts = {
            "entry_operational": 0,
            "entry_semantic": 0,
            "management_operational": 0,
            "management_semantic": 0,
        }
        action_change_total = 0

        initial_start = coerce_start_index(env, start_index if start_index is not None else env.decision_start)
        obs, _ = env.reset(start_index=initial_start)

        episode_summaries: list[dict[str, Any]] = []
        entropy_sums = {
            "entry_operational": 0.0,
            "entry_semantic": 0.0,
            "management_operational": 0.0,
            "management_semantic": 0.0,
        }
        entropy_steps = 0
        action_counts: dict[str, dict[int, int]] = {
            "entry_operational": {},
            "entry_semantic": {},
            "management_operational": {},
            "management_semantic": {},
        }
        total_reward = 0.0
        total_steps = 0
        win_points: list[float] = []
        loss_points: list[float] = []
        tp_capture_values: list[float] = []
        sl_usage_values: list[float] = []
        mfe_capture_values: list[float] = []
        regime_stats: dict[str, dict[str, Any]] = {}

        for _episode_idx in range(episodes):
            done = False
            while not done:
                normalized_obs = normalizer.normalize_observation(obs, update=False)
                policy_obs = zero_normalized_market_indices(
                    normalized_obs,
                    ablated_market_indices,
                )
                (
                    market,
                    position,
                    bypass,
                    oracle_fast,
                    oracle_mid,
                    oracle_slow,
                    episode_start,
                    masks,
                ) = load_step_tensors(policy_obs, device)
                if reset_actor_recurrent_state_each_step:
                    policy_state = reset_actor_recurrent_state(policy_state)
                    reference_policy_state = reset_actor_recurrent_state(reference_policy_state)
                with torch.no_grad():
                    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp and device.type == "cuda"):
                        output = policy(
                            market,
                            position,
                            bypass,
                            oracle_context_fast=oracle_fast,
                            oracle_context_mid=oracle_mid,
                            oracle_context_slow=oracle_slow,
                            state=policy_state,
                            episode_starts=episode_start,
                            action_masks=masks,
                        )
                        actions, _, entropies = policy.sample_actions(output, deterministic=deterministic)
                        if ablated_market_indices:
                            (
                                reference_market,
                                reference_position,
                                reference_bypass,
                                reference_oracle_fast,
                                reference_oracle_mid,
                                reference_oracle_slow,
                                reference_episode_start,
                                reference_masks,
                            ) = load_step_tensors(normalized_obs, device)
                            reference_output = policy(
                                reference_market,
                                reference_position,
                                reference_bypass,
                                oracle_context_fast=reference_oracle_fast,
                                oracle_context_mid=reference_oracle_mid,
                                oracle_context_slow=reference_oracle_slow,
                                state=reference_policy_state,
                                episode_starts=reference_episode_start,
                                action_masks=reference_masks,
                            )
                            ablated_deterministic, _, _ = policy.sample_actions(
                                output,
                                deterministic=True,
                            )
                            reference_deterministic, _, _ = policy.sample_actions(
                                reference_output,
                                deterministic=True,
                            )
                policy_state = output.state.detach()
                if ablated_market_indices:
                    reference_policy_state = reference_output.state.detach()
                    ablated_action_dict = tensor_action_dict(ablated_deterministic)
                    reference_action_dict = tensor_action_dict(reference_deterministic)
                    for head_name in action_change_counts:
                        if ablated_action_dict[head_name] != reference_action_dict[head_name]:
                            action_change_counts[head_name] += 1
                    action_change_total += 1
                action_dict = tensor_action_dict(actions)

                for head_name in entropy_sums:
                    entropy_sums[head_name] += float(entropies[head_name].mean().item())
                    action_value = action_dict[head_name]
                    action_counts[head_name][action_value] = action_counts[head_name].get(action_value, 0) + 1
                entropy_steps += 1

                decision_context = (
                    build_policy_decision_context(output, policy.config)
                    if int(action_dict.get("entry_operational", 1)) in (0, 2)
                    else None
                )
                next_obs, reward, terminated, truncated, info = env.step(
                    action_dict,
                    observation=obs,
                    decision_context=decision_context,
                )
                total_reward += float(reward)
                total_steps += 1
                for entry_event in env.last_step_events.get("entries", []):
                    regime = str(entry_event.get("envelope_regime") or "default")
                    stats = regime_stats.setdefault(regime, new_regime_stats())
                    stats["entry_count"] += 1
                for close_event in env.last_step_events.get("closes", []):
                    regime = str(close_event.get("envelope_regime") or "default")
                    stats = regime_stats.setdefault(regime, new_regime_stats())
                    pnl_points = float(close_event.get("pnl_points", 0.0))
                    pnl_usd = float(close_event.get("pnl_usd", 0.0))
                    stats["trade_count"] += 1
                    stats["net_points"] += pnl_points
                    stats["net_usd"] += pnl_usd
                    stats["hold_bars"].append(float(close_event.get("hold_bars", 0.0)))
                    reason = str(close_event.get("reason") or "")
                    if reason == "auto_target":
                        stats["auto_tp_count"] += 1
                    elif reason == "auto_stop":
                        stats["auto_stop_count"] += 1
                    else:
                        stats["manual_close_count"] += 1
                    if pnl_points > 0.0:
                        win_points.append(pnl_points)
                        tp_capture_values.append(float(close_event.get("tp_capture_ratio", 0.0)))
                        mfe_capture_values.append(float(close_event.get("mfe_capture_ratio", 0.0)))
                        stats["win_count"] += 1
                        stats["gross_profit_usd"] += pnl_usd
                        stats["win_points"].append(pnl_points)
                        stats["tp_capture"].append(float(close_event.get("tp_capture_ratio", 0.0)))
                        stats["mfe_capture"].append(float(close_event.get("mfe_capture_ratio", 0.0)))
                    elif pnl_points < 0.0:
                        loss_points.append(pnl_points)
                        sl_usage_values.append(float(close_event.get("sl_usage_ratio", 0.0)))
                        stats["loss_count"] += 1
                        stats["gross_loss_usd"] += abs(pnl_usd)
                        stats["loss_points"].append(pnl_points)
                        stats["sl_usage"].append(float(close_event.get("sl_usage_ratio", 0.0)))
                    else:
                        stats["breakeven_count"] += 1
                done = bool(terminated or truncated)
                if done:
                    episode_perf = dict(info["performance"])
                    global_perf = dict(info["global_performance"])
                    episode_summaries.append(
                        {
                            "episode_id": int(env.episode_id),
                            "dataset_index": int(env.current_index),
                            "time_real": int(info["time_real"]),
                            "episode_performance": episode_perf,
                            "global_performance": global_perf,
                        }
                    )
                    if len(episode_summaries) < episodes:
                        resume_index = next_episode_start_index(env)
                        obs, _ = env.reset(start_index=resume_index)
                        policy_state = policy.initial_state(1, device=device)
                        reference_policy_state = policy.initial_state(1, device=device)
                else:
                    obs = next_obs

        final_global = episode_summaries[-1]["global_performance"] if episode_summaries else env.global_performance.snapshot()
        episode_perf_list = [item["episode_performance"] for item in episode_summaries]
        avg_episode_pnl = safe_mean(item["pnl_usd"] for item in episode_perf_list)
        avg_episode_win_rate = safe_mean(item["win_rate"] for item in episode_perf_list)
        avg_episode_pf = safe_mean(item["profit_factor"] for item in episode_perf_list)

        labels = {
            "entry_operational": ENTRY_OPERATIONAL_LABELS,
            "entry_semantic": env.metadata["labels"]["entry_semantic"],
            "management_operational": MANAGEMENT_OPERATIONAL_LABELS,
            "management_semantic": env.metadata["labels"]["management_semantic"],
        }

        return {
            "evaluated_at": datetime.now(UTC).isoformat(),
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_step": parse_checkpoint_step(checkpoint_path),
            "saved_at": checkpoint_payload.get("saved_at"),
            "checkpoint_dataset_index": int(checkpoint_payload.get("dataset_index", env.decision_start)),
            "trainer_state": checkpoint_payload.get("trainer_state", {}),
            "split": split,
            "episodes": episodes,
            "episode_max_steps": episode_max_steps,
            "start_index": initial_start,
            "deterministic": deterministic,
            "zero_long_context": bool(zero_long_context),
            "reset_actor_recurrent_state": bool(reset_actor_recurrent_state_each_step),
            "zero_market_micro_feature": zero_market_micro_feature,
            "zero_market_micro_feature_indices": list(ablated_market_indices),
            "action_change_rate_vs_unablated": {
                name: (
                    count / action_change_total
                    if action_change_total > 0
                    else 0.0
                )
                for name, count in action_change_counts.items()
            },
            "device": str(device),
            "execution_cost_points": float(env.config.slippage_points),
            "management_manual_close_deferral_bars": int(
                env.config.management_manual_close_deferral_bars
            ),
            "management_long_max_hold_grace": {
                "enabled": bool(
                    env.config.management_long_max_hold_grace_enabled
                ),
                "bars": int(env.config.management_long_max_hold_grace_bars),
                "min_pnl_to_target": float(
                    env.config.management_long_max_hold_grace_min_pnl_to_target
                ),
                "min_mfe_to_target": float(
                    env.config.management_long_max_hold_grace_min_mfe_to_target
                ),
                "min_retained_mfe": float(
                    env.config.management_long_max_hold_grace_min_retained_mfe
                ),
            },
            "env_log_path": str(env.logger.path) if bool(log_trade_events) else None,
            "total_eval_steps": total_steps,
            "total_reward": total_reward,
            "reward_per_step": (total_reward / total_steps) if total_steps > 0 else None,
            "avg_episode_pnl_usd": avg_episode_pnl,
            "avg_episode_win_rate": avg_episode_win_rate,
            "avg_episode_profit_factor": avg_episode_pf,
            "final_equity_usd": float(final_global["equity_usd"]),
            "final_peak_usd": float(final_global["peak_equity_usd"]),
            "final_drawdown_usd": float(final_global["max_drawdown_usd"]),
            "global_win_rate": float(final_global["win_rate"]),
            "global_profit_factor": float(final_global["profit_factor"]),
            "global_avg_win_usd": float(final_global["avg_win_usd"]),
            "global_avg_loss_usd": float(-abs(final_global["avg_loser_usd"])),
            "global_payoff": payoff_ratio(float(final_global["avg_win_usd"]), float(final_global["avg_loser_usd"])),
            "avg_win_points": safe_mean(win_points),
            "avg_loss_points": safe_mean(loss_points),
            "avg_tp_capture_ratio": safe_mean(tp_capture_values),
            "avg_sl_usage_ratio": safe_mean(sl_usage_values),
            "avg_mfe_capture_ratio": safe_mean(mfe_capture_values),
            "global_trades_per_day": float(final_global["trades_per_day"]),
            "global_trade_count": int(final_global["trade_count"]),
            "global_entry_count": int(final_global["entry_count"]),
            "global_manual_close_count": int(final_global["manual_close_count"]),
            "global_auto_tp_count": int(final_global["auto_tp_count"]),
            "global_auto_stop_count": int(final_global["auto_stop_count"]),
            "regime_performance": summarize_regime_stats(regime_stats),
            "mean_head_entropy": {
                name: (entropy_sums[name] / entropy_steps) if entropy_steps > 0 else None
                for name in entropy_sums
            },
            "action_counts": action_counts_to_labels(action_counts, labels),
            "episode_summaries": episode_summaries,
        }
    finally:
        env.close()


def render_summary(run_name: str, results: list[dict[str, Any]]) -> str:
    ranked = ranked_results(results)
    lines: list[str] = []
    lines.append("=" * 120)
    lines.append(f"EVAL :: {run_name}")
    lines.append("=" * 120)
    header = (
        f"{'rank':>4} {'step':>10} {'eq':>12} {'dd':>10} {'wr':>8} {'pf':>8} "
        f"{'payoff':>8} {'tpcap':>8} {'mfecap':>8} {'tr/day':>8} {'r/step':>10}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for item in ranked:
        lines.append(
            f"{int(item['rank']):>4} "
            f"{int(item['checkpoint_step']):>10,} "
            f"{float(item['final_equity_usd']):>12.2f} "
            f"{float(item['final_drawdown_usd']):>10.2f} "
            f"{float(item['global_win_rate']) * 100:>7.2f}% "
                f"{float(item['global_profit_factor']):>8.2f} "
                f"{(float(item['global_payoff']) if item['global_payoff'] is not None else float('nan')):>8.2f} "
                f"{(float(item['avg_tp_capture_ratio']) if item.get('avg_tp_capture_ratio') is not None else float('nan')):>8.2f} "
                f"{(float(item['avg_mfe_capture_ratio']) if item.get('avg_mfe_capture_ratio') is not None else float('nan')):>8.2f} "
                f"{float(item['global_trades_per_day']):>8.2f} "
                f"{(float(item['reward_per_step']) if item['reward_per_step'] is not None else float('nan')):>10.6f}"
        )
    multi_start_items = [
        item for item in ranked if int(item.get("multi_start_count", 1)) > 1
    ]
    if multi_start_items:
        lines.append("")
        lines.append("MULTI-START ROBUSTNESS :: ranked by median net, then q25 net")
        robust_header = (
            f"{'rank':>4} {'step':>10} {'starts':>7} {'median':>11} "
            f"{'q25':>11} {'min':>11} {'positive':>10} {'std':>10}"
        )
        lines.append(robust_header)
        lines.append("-" * len(robust_header))
        for item in multi_start_items:
            lines.append(
                f"{int(item['rank']):>4} "
                f"{int(item['checkpoint_step']):>10,} "
                f"{int(item['multi_start_count']):>7} "
                f"{float(item['multi_start_median_net_usd']):>+11.2f} "
                f"{float(item['multi_start_q25_net_usd']):>+11.2f} "
                f"{float(item['multi_start_min_net_usd']):>+11.2f} "
                f"{float(item['multi_start_positive_rate']) * 100.0:>9.1f}% "
                f"{float(item['multi_start_net_std_usd']):>10.2f}"
            )
    if ranked:
        top_item = ranked[0]
        regime_performance = top_item.get("regime_performance") or {}
        if regime_performance:
            total_eval_steps = max(int(top_item.get("total_eval_steps", 0)), 1)
            lines.append("")
            lines.append(f"REGIME DETAIL :: top ranked step {int(top_item['checkpoint_step']):,}")
            regime_header = (
                f"{'regime':>8} {'entries':>8} {'ent/k':>8} {'trades':>8} {'net':>10} "
                f"{'wr':>8} {'pf':>7} {'autoSL':>8} {'autoTP':>8} {'tpcap':>8} "
                f"{'sluse':>8} {'hold':>8}"
            )
            lines.append(regime_header)
            lines.append("-" * len(regime_header))
            for regime, stats in sorted(regime_performance.items(), key=lambda item: item[0]):
                entries = int(stats.get("entry_count", 0))
                trades = int(stats.get("trade_count", 0))
                win_rate = stats.get("win_rate")
                profit_factor = stats.get("profit_factor")
                tp_capture = stats.get("avg_tp_capture_ratio")
                sl_usage = stats.get("avg_sl_usage_ratio")
                hold_bars = stats.get("avg_hold_bars")
                lines.append(
                    f"{str(regime):>8} "
                    f"{entries:>8} "
                    f"{(entries / total_eval_steps * 1000.0):>8.2f} "
                    f"{trades:>8} "
                    f"{float(stats.get('net_usd', 0.0)):>10.2f} "
                    f"{((float(win_rate) * 100.0) if win_rate is not None else float('nan')):>7.2f}% "
                    f"{(float(profit_factor) if profit_factor is not None else float('nan')):>7.2f} "
                    f"{int(stats.get('auto_stop_count', 0)):>8} "
                    f"{int(stats.get('auto_tp_count', 0)):>8} "
                    f"{(float(tp_capture) if tp_capture is not None else float('nan')):>8.2f} "
                    f"{(float(sl_usage) if sl_usage is not None else float('nan')):>8.2f} "
                    f"{(float(hold_bars) if hold_bars is not None else float('nan')):>8.1f}"
                )
        zero_micro_feature = top_item.get("zero_market_micro_feature")
        if zero_micro_feature:
            action_change = top_item.get("action_change_rate_vs_unablated", {})
            lines.append("")
            lines.append(
                "OBS ABLATION :: "
                f"zeroed normalized micro feature {zero_micro_feature}"
            )
            lines.append(
                "  entry_operational_change="
                f"{float(action_change.get('entry_operational', 0.0)) * 100.0:.2f}%"
                " | management_operational_change="
                f"{float(action_change.get('management_operational', 0.0)) * 100.0:.2f}%"
            )
    lines.append("")
    return "\n".join(lines)


def render_eval_plan(
    *,
    run_name: str,
    split: str,
    checkpoint_count: int,
    episodes: int,
    episode_max_steps: int,
    min_step: int,
    max_step: int | None,
    every_nth: int,
    start_index: int | None,
    start_indices: Sequence[int] | None,
    device: torch.device,
    deterministic: bool,
    zero_long_context: bool = False,
    reset_actor_recurrent_state: bool = False,
    zero_market_micro_feature: str | None = None,
    explicit_steps: list[int] | None = None,
    execution_cost_points: float | None = None,
    position_slots: int | None = None,
    management_manual_close_deferral_bars: int | None = None,
    management_long_max_hold_grace_enabled: bool = False,
    management_long_max_hold_grace_bars: int = 64,
    management_long_max_hold_grace_min_pnl_to_target: float = 0.25,
    management_long_max_hold_grace_min_mfe_to_target: float = 0.25,
    management_long_max_hold_grace_min_retained_mfe: float = 0.50,
    entry_long_range_quality_band_filter_enabled: bool | None = None,
    entry_long_range_quality_bands: tuple[float, float, float, float] | None = None,
) -> str:
    max_label = "max" if max_step is None else f"{max_step:,}"
    resolved_start_count = len(start_indices) if start_indices else 1
    total_max_steps = (
        checkpoint_count * resolved_start_count * episodes * episode_max_steps
    )
    lines: list[str] = []
    lines.append("[eval_plan]")
    lines.append(
        f"  run={run_name} split={split} device={device} deterministic={deterministic}"
    )
    if zero_long_context:
        lines.append("  ablation=zero_long_context")
    if reset_actor_recurrent_state:
        lines.append("  ablation=reset_actor_recurrent_state")
    if zero_market_micro_feature:
        lines.append(
            f"  ablation=zero_market_micro_feature:{zero_market_micro_feature}"
        )
    if execution_cost_points is not None:
        lines.append(f"  execution_cost_points={float(execution_cost_points):g} (eval override)")
    if management_manual_close_deferral_bars is not None:
        lines.append(
            "  management_manual_close_deferral_bars="
            f"{int(management_manual_close_deferral_bars)} (eval override)"
        )
    if management_long_max_hold_grace_enabled:
        lines.append(
            "  management_long_max_hold_grace="
            f"bars:{int(management_long_max_hold_grace_bars)} "
            f"pnl/target>={float(management_long_max_hold_grace_min_pnl_to_target):g} "
            f"mfe/target>={float(management_long_max_hold_grace_min_mfe_to_target):g} "
            f"pnl/mfe>={float(management_long_max_hold_grace_min_retained_mfe):g} "
            "(eval override)"
        )
    if entry_long_range_quality_band_filter_enabled is not None:
        state = (
            "enabled"
            if entry_long_range_quality_band_filter_enabled
            else "disabled"
        )
        lines.append(f"  entry_long_range_quality_band_filter={state} (eval override)")
    if entry_long_range_quality_bands is not None:
        low_min, low_max, mid_min, mid_max = entry_long_range_quality_bands
        lines.append(
            "  entry_long_range_quality_reject_bands="
            f"[{low_min:g},{low_max:g}),[{mid_min:g},{mid_max:g})"
        )
    if explicit_steps:
        lines.append(
            f"  checkpoints={checkpoint_count} explicit_steps={','.join(str(step) for step in explicit_steps)}"
        )
    else:
        lines.append(
            f"  checkpoints={checkpoint_count} range=[{min_step:,}, {max_label}] every_nth={every_nth}"
        )
    if start_indices:
        lines.append(
            "  multi_start="
            f"{len(start_indices)} anchors={','.join(str(index) for index in start_indices)} "
            "ranking=median_net_then_q25"
        )
    else:
        lines.append(
            f"  start_index={start_index if start_index is not None else 'auto'}"
        )
    lines.append(
        f"  episodes_per_start={episodes} episode_max_steps={episode_max_steps:,}"
    )
    lines.append(f"  theoretical_max_eval_steps={total_max_steps:,}")
    return "\n".join(lines)


def build_output_paths(
    run_dir: Path,
    split: str,
    min_step: int,
    max_step: int | None,
    *,
    ablation_label: str | None = None,
) -> tuple[Path, Path, Path]:
    eval_dir = run_dir / "analysis" / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    max_label = "max" if max_step is None else f"{max_step}"
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    ablation_part = f"_{ablation_label}" if ablation_label else ""
    stem = f"eval_{split}_{min_step}_{max_label}{ablation_part}_{stamp}"
    return (
        eval_dir / f"{stem}.txt",
        eval_dir / f"{stem}.json",
        eval_dir / f"{stem}.jsonl",
    )


def partial_output_path(path: Path) -> Path:
    return path.with_name(f"{path.name}.partial")


def _atomic_write_text(path: Path, text: str) -> None:
    temp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temp_path.write_text(text, encoding="utf-8")
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def write_outputs(
    txt_path: Path,
    json_path: Path,
    jsonl_path: Path,
    *,
    results: list[dict[str, Any]],
    text: str,
) -> Path:
    ranked = ranked_results(results)
    jsonl_text = "".join(
        json.dumps(row, ensure_ascii=True) + "\n"
        for row in ranked
    )
    _atomic_write_text(txt_path, text)
    _atomic_write_text(json_path, json.dumps(ranked, indent=2))
    _atomic_write_text(jsonl_path, jsonl_text)
    for final_path in (txt_path, json_path, jsonl_path):
        partial_output_path(final_path).unlink(missing_ok=True)
    return txt_path


def render_partial_progress(index: int, total: int, result: Mapping[str, Any]) -> str:
    step = int(result["checkpoint_step"])
    equity = float(result["final_equity_usd"])
    drawdown = float(result["final_drawdown_usd"])
    win_rate = float(result["global_win_rate"]) * 100.0
    profit_factor = float(result["global_profit_factor"])
    payoff = result["global_payoff"]
    reward_per_step = result["reward_per_step"]
    start_label = (
        f" start={int(result['start_index'])}"
        if result.get("start_index") is not None
        else ""
    )
    return (
        f"[eval {index}/{total}] "
        f"step={step:,} "
        f"{start_label.strip()} "
        f"eq={equity:+.2f} "
        f"dd={drawdown:.2f} "
        f"wr={win_rate:.2f}% "
        f"pf={profit_factor:.2f} "
        f"payoff={(float(payoff) if payoff is not None else float('nan')):.2f} "
        f"r/step={(float(reward_per_step) if reward_per_step is not None else float('nan')):.6f}"
    )


def write_partial_text_report(
    txt_path: Path,
    *,
    run_name: str,
    results: list[dict[str, Any]],
    current_index: int,
    total: int,
) -> None:
    lines: list[str] = []
    lines.append(f"PARTIAL EVAL :: {run_name}")
    lines.append(f"progress {current_index}/{total}")
    lines.append("")
    lines.append(render_summary(run_name, results))
    _atomic_write_text(txt_path, "\n".join(lines))


def write_partial_structured_outputs(
    json_path: Path,
    jsonl_path: Path,
    *,
    results: list[dict[str, Any]],
    current_index: int,
    total: int,
) -> None:
    ranked = ranked_results(results)
    payload = {
        "status": "partial",
        "completed": int(current_index),
        "total": int(total),
        "results": ranked,
    }
    jsonl_text = "".join(
        json.dumps(row, ensure_ascii=True) + "\n"
        for row in ranked
    )
    _atomic_write_text(json_path, json.dumps(payload, indent=2))
    _atomic_write_text(jsonl_path, jsonl_text)


# Continuous screening is owned here, alongside the legacy episodic mode.
# Historical run-specific reports retain their original sources and semantics.


_SCREENING_PROFILE = ContextVar("screening_profile", default="run131")


def _run131():
    # Keep the original public helpers and Run131 default; both profiles use
    # the same replay, metrics, inventory and selection implementation.
    if _SCREENING_PROFILE.get() == "run132":
        import run132_fresh_baseline
        return run132_fresh_baseline
    import run131_fresh_baseline
    return run131_fresh_baseline


def continuous_atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    def scalar(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(type(value).__name__)
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False, default=scalar)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def continuous_geometry(metadata, split):
    start, end = metadata["split_ranges"][split]
    first = start + metadata["config"]["micro_window"] - 1
    last = end - metadata["config"]["max_hold_bars"] - 1
    if last <= first:
        raise ValueError("Empty decision interval")
    return {"first": first, "end": last, "steps": last - first,
            "episode_budget": last - first + 1, "split_range": [start, end]}


def continuous_safe_ratios(pnls):
    values = np.asarray(pnls, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite trade PnL")
    wins, losses = values[values > 0], values[values < 0]
    gp, gl = float(wins.sum()), float(-losses.sum())
    return {"trades": len(values), "wins": len(wins), "losses": len(losses),
            "gross_profit": gp, "gross_loss": gl,
            "pf": gp / gl if gl > 0 else None,
            "pf_status": "finite" if gl > 0 else "no_losses" if gp > 0 else "no_trades_or_flat",
            "payoff": float(wins.mean() / -losses.mean()) if len(wins) and len(losses) else None,
            "win_rate": len(wins) / len(values) if len(values) else None}


def continuous_summarize(curve, ledger):
    equity = np.asarray(curve["adjusted_equity"], dtype=float)
    if len(equity) < 2 or not np.isfinite(equity).all():
        raise ValueError("Invalid equity curve")
    dd = float(np.max(np.maximum.accumulate(equity) - equity))
    net = float(equity[-1] - equity[0])
    result = {**continuous_safe_ratios([c["pnl_usd"] for c in ledger["closes"]]),
              "net": net, "dd": dd, "net_dd": net / dd if dd > 0 else None,
              "realized": float(curve["realized"][-1]),
              "unrealized": float(curve["unrealized"][-1]),
              "reserve": float(curve["reserve"][-1]),
              "open_positions": int(curve["open_positions"][-1]),
              "entries": len(ledger["entries"]), "steps": len(equity) - 1}
    if result["entries"] != result["trades"] + result["open_positions"]:
        raise RuntimeError("Entry/close/open-position reconciliation failed")
    if not math.isclose(net, result["realized"] + result["unrealized"] - result["reserve"], abs_tol=1e-7):
        raise RuntimeError("Equity reconciliation failed")
    edges = np.linspace(0, len(equity) - 1, 7, dtype=int)
    result["blocks"] = [
        {"block": i + 1, "steps": int(b - a),
         "net": float(equity[b] - equity[a]),
         "closes": sum(curve["index"][a] < c["observed_index"] <= curve["index"][b]
                       for c in ledger["closes"])}
        for i, (a, b) in enumerate(zip(edges, edges[1:]))]
    return result


def continuous_walk(env, policy, normalizer, device, first, end, *, allow_timeout_at_end=False):
    import torch
    state = policy.initial_state(1, device=device)
    obs, _ = env.reset(start_index=first)
    if env.current_index != first:
        raise RuntimeError("Reset changed the requested start")
    curve = {k: [] for k in ("index", "time_real", "raw_equity", "adjusted_equity",
                             "realized", "unrealized", "reserve", "open_positions")}
    ledger = {"entries": [], "closes": []}

    def record():
        perf = env.global_performance.snapshot()
        slots = [s for s in env.positions if s.is_open]
        reserve = sum(max(float(env.config.slippage_points), 0.0) * env._point_value_usd()
                      * s.lot_size / env.config.base_lot_size for s in slots)
        values = [int(env.current_index), int(env.bundle["time_real"][env.current_index]),
                  perf["equity_usd"], perf["equity_usd"] - reserve,
                  perf["realized_pnl_usd"], perf["unrealized_pnl_usd"], reserve, len(slots)]
        for key, value in zip(curve, values):
            curve[key].append(value)

    record()
    for index in range(first, end):
        if env.current_index != index:
            raise RuntimeError("Non-contiguous or repeated decision")
        normalized = normalizer.normalize_observation(obs, update=False)
        tensors = load_step_tensors(normalized, device)
        market, position, bypass, fast, mid, slow, episode_start, masks = tensors
        with torch.no_grad():
            output = policy(market, position, bypass, oracle_context_fast=fast,
                            oracle_context_mid=mid, oracle_context_slow=slow,
                            state=state, episode_starts=episode_start, action_masks=masks)
            actions, _, _ = policy.sample_actions(output, deterministic=True)
        state = output.state.detach()
        action = tensor_action_dict(actions)
        context = (build_policy_decision_context(output, policy.config)
                   if int(action.get("entry_operational", 1)) in (0, 2) else None)
        obs, _, terminated, truncated, _ = env.step(action, observation=obs, decision_context=context)
        for kind in ledger:
            for event in env.last_step_events.get(kind, []):
                ledger[kind].append({**copy.deepcopy(event), "observed_index": int(env.current_index)})
        record()
        final = index + 1 == end
        if (terminated or truncated) and not final:
            raise RuntimeError("Early termination/truncation; no reset allowed")
        if final and (not (terminated or truncated) or (truncated and not allow_timeout_at_end)):
            raise RuntimeError("Wrong final boundary")
    if env.current_index != end:
        raise RuntimeError("Missing final step")
    ledger["open_at_end"] = [asdict(s) for s in env.positions if s.is_open]
    result = continuous_summarize(curve, ledger)
    if not math.isclose(sum(c["pnl_usd"] for c in ledger["closes"]), result["realized"], abs_tol=1e-7):
        raise RuntimeError("Ledger/tracker PnL mismatch")
    return result, curve, ledger


def continuous_pf_order(metrics):
    return metrics["pf"] if metrics["pf"] is not None else math.inf if metrics["pf_status"] == "no_losses" else -math.inf


def continuous_compare(candidate, baseline, minimum_trade_retention=0.8):
    return {"net_higher": candidate["net"] > baseline["net"],
            "pf_higher": continuous_pf_order(candidate) > continuous_pf_order(baseline),
            "dd_lower": candidate["dd"] < baseline["dd"],
            "trade_retention": candidate["trades"] >= max(1, math.ceil(baseline["trades"] * minimum_trade_retention))}


def continuous_number(value):
    return "N/A" if value is None else f"{value:.2f}"


def continuous_line(m):
    pf = "INF(no losses)" if m["pf_status"] == "no_losses" else continuous_number(m["pf"])
    return (f"step={m['checkpoint_step']:,} net={m['net']:+.2f} DD={m['dd']:.2f} "
            f"PF={pf} trades={m['trades']} wins/losses={m['wins']}/{m['losses']} "
            f"payoff={continuous_number(m['payoff'])} open={m['open_positions']} "
            f"unrealized={m['unrealized']:+.2f} reserve={m['reserve']:.2f}")


def screening_rank_key(metrics):
    return (metrics["net"], -metrics["dd"], continuous_pf_order(metrics), -metrics["checkpoint_step"])


def screening_choose(results, baseline):
    ranked = sorted((m for m in results if m["checkpoint_step"] > 0), key=screening_rank_key, reverse=True)
    passing = [m for m in ranked if all(continuous_compare(m, baseline).values())]
    return ranked, passing[0]["checkpoint_step"] if passing else None


def run131_robot_checkpoint():
    return _run131().ROOT / "Rob\u00f4" / "checkpoint_step_019030016.pt"


def run131_screening_config(*, baseline):
    run = _run131()
    if baseline:
        config = run.read(run131_robot_checkpoint().parent / "training_config.json")
        directory = run.BASELINE_DATA
    else:
        config = run.read(run.ROOT / "training_artifacts" / run.TAG / "training_config.json")
        directory = run.DATA
    config = copy.deepcopy(config)
    config["env_config"].update(bundle_path=run.relative(directory / "dataset_bundle.npz"),
                                metadata_path=run.relative(directory / "metadata.json"),
                                log_policy_trace=False, log_forward_close_counterfactuals=False,
                                build_entry_outcome_targets=False)
    return config


def weekly_episode_geometry(stamps, metadata, split, count=6):
    """First six calendar weeks of the sealed split; timestamps are broker raw."""
    a, b = metadata["split_ranges"][split]
    times = np.asarray(stamps)
    if not 0 <= a < b <= len(times) or np.any(np.diff(times[a:b]) <= 0):
        raise RuntimeError("Invalid or non-monotonic weekly calendar")
    groups = {}
    for index in range(a, b):
        date = datetime.fromtimestamp(int(times[index]), UTC)
        year, week, _ = date.isocalendar()
        groups.setdefault(f"{year}-W{week:02d}", []).append(index)
    if len(groups) < count + 1:
        raise RuntimeError("Insufficient calendar weeks and boundary padding")
    micro = int(metadata["config"]["micro_window"])
    hold = int(metadata["config"]["max_hold_bars"])
    windows = []
    stamp = lambda i: datetime.fromtimestamp(int(times[i]), UTC).isoformat().replace("+00:00", "")
    for number, (week, indices) in enumerate(list(groups.items())[:count], 1):
        first, last = indices[0], indices[-1]
        first_date = datetime.fromtimestamp(int(times[first]), UTC)
        last_date = datetime.fromtimestamp(int(times[last]), UTC)
        if first_date.weekday() != 0 or last_date.weekday() != 4:
            raise RuntimeError("Selected weekly bucket does not span Monday through Friday")
        context_start, padded_end = first - micro + 1, last + hold + 1
        if context_start < 0 or padded_end > b:
            raise RuntimeError("Weekly context or safety margin exceeds available data")
        windows.append({"episode": number, "week_broker_raw": week,
                        "first": first, "end": last, "steps": last-first, "bars": len(indices),
                        "context_start": context_start, "context_bars": micro-1,
                        "env_split_range": [context_start, padded_end],
                        "episode_budget": last-first+1,
                        "first_broker_raw": stamp(first), "last_broker_raw": stamp(last),
                        "last_decision_broker_raw": stamp(last-1),
                        "gaps_over_300s": int(np.sum(np.diff(times[first:last+1]) > 300))})
    return windows


def weekly_metadata_view(metadata, split, window):
    view = copy.deepcopy(metadata)
    a, b = metadata["split_ranges"][split]
    if not a <= window["first"] < window["end"] < b:
        raise RuntimeError("Weekly metric interval leaves its original split")
    if window["env_split_range"][1] > b:
        raise RuntimeError("Weekly padding crosses the original split")
    view["split_ranges"][split] = list(window["env_split_range"])
    if continuous_geometry(view, split)["first"] != window["first"] or continuous_geometry(view, split)["end"] != window["end"]:
        raise RuntimeError("Weekly view does not produce the requested exact endpoints")
    view["eval_weekly_view"] = {"original_split_range": [a,b], "window": window,
                                "context_not_scored": True, "padding_not_scored": True}
    return view


def aggregate_weekly_episodes(episodes, curves, ledgers):
    if len(episodes) != 6 or len(curves) != 6 or len(ledgers) != 6:
        raise RuntimeError("Exactly six completed weekly episodes required")
    initial = float(curves[0]["adjusted_equity"][0])
    stitched, episode_ids = [], []
    offset = 0.0
    for number, (metrics, curve) in enumerate(zip(episodes, curves), 1):
        equity = np.asarray(curve["adjusted_equity"], dtype=float)
        if not np.isfinite(equity).all() or float(equity[0]) != initial:
            raise RuntimeError("Weekly episodes must start at the same finite capital")
        stitched.extend((equity + offset).tolist())
        episode_ids.extend([number] * len(equity))
        offset += float(metrics["net"])
    pnl = [event["pnl_usd"] for ledger in ledgers for event in ledger["closes"]]
    equity = np.asarray(stitched)
    dd = float(np.max(np.maximum.accumulate(equity) - equity))
    result = {**continuous_safe_ratios(pnl), "net": offset, "dd": dd,
              "net_dd": offset/dd if dd > 0 else None,
              "realized": sum(m["realized"] for m in episodes),
              "unrealized": sum(m["unrealized"] for m in episodes),
              "reserve": sum(m["reserve"] for m in episodes),
              "open_positions": sum(m["open_positions"] for m in episodes),
              "boundary_open_positions_total": sum(m["open_positions"] for m in episodes),
              "entries": sum(m["entries"] for m in episodes),
              "steps": sum(m["steps"] for m in episodes),
              "episodes": episodes, "episode_count": 6, "resets_between_episodes": 5,
              "resets_inside_episodes": 0, "initial_equity_per_episode": initial,
              "positive_weeks": sum(m["net"] > 0 for m in episodes),
              "median_week_net": float(np.median([m["net"] for m in episodes])),
              "dd_semantics": "stitched_chronological_weekly_mtm_pnl_not_a_continuous_policy_book",
              "pf_semantics": "pooled_realized_closes_only",
              "open_positions_semantics": "sum_of_six_boundary_snapshots_not_simultaneous_positions"}
    if not math.isclose(offset, result["realized"]+result["unrealized"]-result["reserve"], abs_tol=1e-7):
        raise RuntimeError("Weekly marked PnL failed reconciliation")
    if result["entries"] != result["trades"] + result["boundary_open_positions_total"]:
        raise RuntimeError("Weekly positions disappeared at a reset")
    merged = {"stitched_equity": equity, "stitched_episode": np.asarray(episode_ids)}
    for number, curve in enumerate(curves, 1):
        merged.update({f"episode_{number}__{key}": np.asarray(value) for key,value in curve.items()})
    ledger = {"episodes": ledgers,
              "entries": [{**e, "episode": i} for i,l in enumerate(ledgers,1) for e in l["entries"]],
              "closes": [{**e, "episode": i} for i,l in enumerate(ledgers,1) for e in l["closes"]],
              "open_at_week_boundaries": [{**e, "episode": i} for i,l in enumerate(ledgers,1) for e in l["open_at_end"]]}
    return result, merged, ledger


def run131_weekly_protocol(plan):
    """Seal data/mechanics independently of the still-growing candidate inventory."""
    run = _run131()
    baseline = run131_robot_checkpoint()
    robot_config = baseline.parent / "training_config.json"
    robot_norm = baseline.parent / "obs_normalizer_state.json"
    if run.old.sha256_path(baseline) != plan["files"][run.relative(run.ROOT / run.old.RUN106_CHECKPOINT)]:
        raise RuntimeError("Robot checkpoint is not the contracted Run106 baseline")
    if run.old.sha256_path(robot_config) != plan["files"][run.relative(run.ROOT / run.old.RUN106_DIR / "training_config.json")]:
        raise RuntimeError("Robot configuration differs from the contracted baseline")
    payload = torch.load(baseline, map_location="cpu", weights_only=False)
    adjacent = run.read(robot_norm)
    if run.old.canonical_hash(adjacent) != run.old.canonical_hash(payload["obs_normalizer_state"]):
        raise RuntimeError("Robot normalizer does not match its checkpoint")
    definition = {"version": "six_calendar_weeks_v1", "dataset": run131_screening_dataset(plan),
                  "files": {**plan["files"], **{run.relative(p):run.old.sha256_path(p)
                            for p in (baseline,robot_config,robot_norm)}},
                  "baseline": run.relative(baseline), "baseline_normalizer_match": True,
                  "episode_rule": "first_six_calendar_weeks_of_each_split",
                  "episode_start": "flat_book_fresh_env_cold_recurrent_state_same_initial_capital",
                  "normalizer": "native_checkpoint_update_false",
                  "boundary": "mark_open_positions_minus_unpaid_close_cost_then_reset_between_weeks",
                  "aggregate": "sum_week_net_pooled_realized_pf_stitched_mtm_drawdown",
                  "selection": plan["evaluation"], "test": "selected_checkpoint_and_baseline_only",
                  "future_diagnostics_and_target_building": False,
                  "live_authorized": False, "training_changed": False}
    path = run.OUT / "evaluation/weekly_protocol.json"
    digest = run.old.canonical_hash(definition)
    if path.exists():
        saved = run.read(path)
        if saved["definition"] != definition or saved["digest"] != digest:
            raise RuntimeError("Frozen weekly protocol changed; refusing mixed results")
        return saved
    result = {"sealed_at_utc": datetime.now(UTC).isoformat(), "definition": definition, "digest": digest}
    continuous_atomic_json(path, result)
    return result


def run131_screening_checkpoint(checkpoint, split, device, *, baseline=False):
    from gold_rl.run131_env import Run131Env
    run = _run131()
    env_factory = run.screening_env_factory(baseline=baseline) if hasattr(run, "screening_env_factory") else Run131Env
    config = run131_screening_config(baseline=baseline)
    metadata = run.read(run.ROOT / config["env_config"]["metadata_path"])
    protocol = run.read(run.OUT / "evaluation/weekly_protocol.json")
    windows = protocol["definition"]["dataset"][split]["windows"]
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    step = parse_checkpoint_step(checkpoint)
    if int(payload["trainer_state"]["global_step"]) != step:
        raise RuntimeError("Checkpoint payload step differs from its filename")
    if baseline:
        adjacent = run.read(checkpoint.parent / "obs_normalizer_state.json")
        if run.old.canonical_hash(adjacent) != run.old.canonical_hash(payload["obs_normalizer_state"]):
            raise RuntimeError("Robot normalizer changed")
        payload["obs_normalizer_state"] = adjacent
    directory = run.OUT / "evaluation" / split / ("baseline" if baseline else checkpoint.stem) / str(device).replace(":","_")
    policy = normalizer = None
    episodes, curves, ledgers = [], [], []
    for window in windows:
        week_dir = directory / f"episode_{window['episode']}"
        view = weekly_metadata_view(metadata, split, window)
        view_path = week_dir / "metadata.json"
        continuous_atomic_json(view_path, view)
        week_config = copy.deepcopy(config)
        week_config["env_config"]["metadata_path"] = str(view_path)
        env = build_env(week_config, split=split, episode_max_steps=window["episode_budget"],
                        eval_log_dir=week_dir / "env", env_factory=env_factory)
        try:
            if (env.decision_start, env.decision_end) != (window["first"], window["end"]):
                raise RuntimeError("Weekly evaluation geometry mismatch")
            if policy is None:
                policy = build_policy(payload, env, device)
                normalizer = build_normalizer(env, checkpoint_payload=payload, run_config=config)
            before = run.old.canonical_hash(normalizer.state_dict())
            metrics, curve, ledger = continuous_walk(env, policy, normalizer, device, window["first"], window["end"])
            if run.old.canonical_hash(normalizer.state_dict()) != before:
                raise RuntimeError("Evaluation updated normalization")
            if curve["index"] != list(range(window["first"], window["end"]+1)):
                raise RuntimeError("Incomplete or repeated weekly decisions")
            metrics.update(checkpoint_step=step, split=split, week=window["week_broker_raw"],
                           first_broker_raw=window["first_broker_raw"], last_broker_raw=window["last_broker_raw"],
                           normalizer_unchanged=True, episode_resets=0)
            episodes.append(metrics)
            curves.append(curve)
            ledgers.append(ledger)
            print(f"[week {window['episode']}/6] {window['first_broker_raw']} -> {window['last_broker_raw']} "
                  f"steps={metrics['steps']} " + continuous_line(metrics), flush=True)
        finally:
            env.close()
    metrics, curve, ledger = aggregate_weekly_episodes(episodes,curves,ledgers)
    metrics.update(checkpoint_step=step, split=split, normalizer_unchanged=True)
    return metrics, curve, ledger


def run131_screening_cached(checkpoint, split, device, definition, *, baseline=False, expected_sha256=None):
    run = _run131()
    checkpoint_digest = run.old.sha256_path(checkpoint)
    if not baseline and hasattr(run, "verify_checkpoint"):
        run.verify_checkpoint(checkpoint, checkpoint_digest)
    if expected_sha256 is not None and checkpoint_digest != expected_sha256:
        raise RuntimeError("Checkpoint changed after the sweep snapshot; no result reused")
    identity = run.old.canonical_hash({"protocol": definition, "checkpoint":checkpoint_digest,
                                      "device":str(device), "torch":torch.__version__, "numpy":np.__version__})
    folder = run.OUT / "evaluation" / split / ("baseline" if baseline else checkpoint.stem) / str(device).replace(":","_")
    path = folder / "result.json"
    if path.exists():
        saved = run.read(path)
        if saved["definition"] != identity:
            raise RuntimeError("Cached result belongs to another evaluation")
        for name,digest in saved["artifacts"].items():
            if run.old.sha256_path(folder/name) != digest:
                raise RuntimeError("Cached curve or ledger changed")
        print("[reused] " + continuous_line(saved["metrics"]), flush=True)
        return saved["metrics"]
    metrics, curve, ledger = run131_screening_checkpoint(checkpoint, split, device, baseline=baseline)
    if run.old.sha256_path(checkpoint) != checkpoint_digest:
        raise RuntimeError("Checkpoint changed during evaluation; no result saved")
    continuous_atomic_json(folder / "ledger.json", ledger)
    tmp = folder / "curve.npz.tmp"
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **curve)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp,folder/"curve.npz")
    continuous_atomic_json(path, {"definition":identity, "protocol":definition,
                                 "checkpoint":run.relative(checkpoint), "metrics":metrics,
                                 "artifacts":{n:run.old.sha256_path(folder/n) for n in ("ledger.json","curve.npz")}})
    print("[six-week aggregate] " + continuous_line(metrics), flush=True)
    return metrics


def screening_checkpoint_digest(path):
    """torch.save writes directly to .pt; a complete ZIP and stable bytes are required."""
    before = path.stat()
    with zipfile.ZipFile(path) as archive:
        if not any(name.endswith("/data.pkl") for name in archive.namelist()):
            raise zipfile.BadZipFile("Missing torch checkpoint payload")
    digest = _run131().old.sha256_path(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError("Checkpoint changed during inventory scan")
    return digest


def run131_screening_definition(plan, *, require_final=False):
    run = _run131()
    directory = run.ROOT / plan["training_config"]["artifact_root"] / run.TAG
    training_active = (directory / getattr(run, "TRAIN_LOCK", "run131_train.lock")).exists()
    if require_final and training_active:
        raise RuntimeError("TEST requires training finished and a final VAL selection; VAL is available now")
    checkpoints, inventory = screening_inventory(directory,plan["training_config"],require_complete=require_final)
    actual = run.read(directory/"training_config.json")["training_config"]
    expected = plan["training_config"]
    if {k:v for k,v in actual.items() if k!="resume"} != {k:v for k,v in expected.items() if k!="resume"}:
        raise RuntimeError("Actual training configuration differs from the Run131 plan")
    files, deferred = {}, []
    for index, path in enumerate(checkpoints, 1):
        try:
            digest = screening_checkpoint_digest(path)
            if hasattr(run, "verify_checkpoint"):
                run.verify_checkpoint(path, digest)
            files[run.relative(path)] = digest
        except (OSError, zipfile.BadZipFile, RuntimeError) as exc:
            # Only the newest file can be the active trainer's in-progress save.
            # Older unreadable files are errors, never silently removed from screening.
            if not training_active or path != checkpoints[-1]:
                raise RuntimeError(f"Unreadable completed checkpoint: {path.name}") from exc
            deferred.append({"checkpoint": run.relative(path), "reason": str(exc)})
            print(f"[deferred, not yet readable] {path.name}: {exc}", flush=True)
        if index == 1 or index % 50 == 0 or index == len(checkpoints):
            print(f"[inventory {index}/{len(checkpoints)}]", flush=True)
    if not files:
        raise RuntimeError("No complete checkpoint available yet; retry after a save")
    protocol = run131_weekly_protocol(plan)
    final_ready = inventory["complete"] and not training_active and not deferred
    result = {"weekly_protocol_digest":protocol["digest"], "files":files,
              "checkpoints":list(files), "baseline":run.relative(run131_robot_checkpoint()),
              "inventory":inventory, "step_zero":"diagnostic_only", "deferred_checkpoints":deferred,
              "final_selection_ready":final_ready, "training_active_at_snapshot":training_active}
    snapshot = run.old.canonical_hash(result)
    path = run.OUT / "evaluation/sweeps" / snapshot / "definition.json"
    if path.exists() and run.read(path)!=result:
        raise RuntimeError("Sweep snapshot changed")
    if not path.exists():
        continuous_atomic_json(path,result)
    if final_ready:
        final_path = run.OUT / "evaluation/definition.json"
        if final_path.exists() and run.read(final_path) != result:
            raise RuntimeError("Frozen final evaluation inputs changed")
        if not final_path.exists():
            continuous_atomic_json(final_path, result)
    return result


def weekly_report(metrics, checkpoint):
    lines = [f"# {getattr(_run131(), 'LABEL', 'Run131')} - six weekly episodes", "", f"Checkpoint: {checkpoint}", "",
             "| Week (broker raw) | Steps | Net USD | DD USD | PF | Trades | Boundary opens |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for m in metrics["episodes"]:
        lines.append(f"| {m['week']} | {m['steps']} | {m['net']:+.2f} | {m['dd']:.2f} | {continuous_number(m['pf'])} | {m['trades']} | {m['open_positions']} |")
    lines.extend(["", "Aggregate: "+continuous_line(metrics),
                  f"Positive weeks: {metrics['positive_weeks']}/6. Median weekly net: {metrics['median_week_net']:+.2f}.",
                  "DD stitches weekly M2M PnL; it is not a continuous policy book.",
                  "PF includes realized closes only. Open/unrealized/reserve aggregates sum the six boundary snapshots.",
                  "No test selection, training or live change."])
    return "\n".join(lines)+"\n"


def run131_screening_run(mode, device_name, *, baseline_only=False):
    run = _run131()
    if mode not in ("val","test") or (baseline_only and mode!="val"):
        raise ValueError("Baseline-only uses VAL; TEST requires a selected candidate")
    os.chdir(run.ROOT)
    plan = run.verify()
    torch.set_num_threads(1)
    device = resolve_device(device_name)
    output = run.OUT / "evaluation"
    selection_path = output / "selection.json"
    if mode=="test" and not selection_path.exists():
        raise RuntimeError("Validation must select one checkpoint first")
    output.mkdir(parents=True,exist_ok=True)
    lock = output / "evaluation.lock"
    with lock.open("x",encoding="ascii") as handle:
        handle.write(str(os.getpid()))
    try:
        if not baseline_only:
            frozen = run131_screening_definition(plan, require_final=mode=="test")
        protocol = run131_weekly_protocol(plan)
        recipe = protocol["digest"]
        baseline_path = run131_robot_checkpoint()
        if baseline_only:
            metrics = run131_screening_cached(baseline_path,"val",device,recipe,baseline=True)
            report = output / f"baseline_val_{str(device).replace(':','_')}.md"
            _atomic_write_text(report,weekly_report(metrics,run.relative(baseline_path)))
            print(f"BASELINE_WEEKLY_VALIDATION_COMPLETE. Report: {report}",flush=True)
            return metrics
        digest = run.old.canonical_hash({"definition":frozen,"device":str(device),
                                        "torch":torch.__version__,"numpy":np.__version__})
        if mode=="test":
            selection = run.read(selection_path)
            if (not frozen["final_selection_ready"] or not selection["inventory_complete"]
                    or selection["definition"]!=digest or selection["selected"] is None):
                raise RuntimeError("No eligible validation winner")
            relative = next(p for p in frozen["checkpoints"] if parse_checkpoint_step(Path(p))==selection["selected"])
            baseline = run131_screening_cached(baseline_path,"test",device,recipe,baseline=True)
            candidate = run131_screening_cached(run.ROOT/relative,"test",device,recipe,
                                                expected_sha256=frozen["files"][relative])
            gates = continuous_compare(candidate,baseline)
            status = "PASS_HISTORICAL_COMPARISON" if all(gates.values()) else "FAIL_TEST_COMPARISON"
            continuous_atomic_json(output/"test_result.json",{"status":status,"gates":gates,"baseline":baseline,
                                                               "candidate":candidate,"live_authorized":False})
            _atomic_write_text(output/"test_comparison.md",weekly_report(baseline,run.relative(baseline_path))+
                               "\n"+weekly_report(candidate,relative)+"\n"+status+"\n")
            print(status,flush=True)
            return
        print(f"VAL: 6 calendar-week episodes/model; {protocol['definition']['dataset']['val']['steps']} steps; TEST closed",flush=True)
        final_ready = frozen["final_selection_ready"]
        sweep_output = output / "sweeps" / run.old.canonical_hash(frozen) / str(device).replace(":", "_")
        sweep_output.mkdir(parents=True, exist_ok=True)
        print(f"Snapshot: {len(frozen['checkpoints'])} checkpoints; final_selection_ready={final_ready}. "
              "New saves enter the NEXT sweep; complete matching results are reused.", flush=True)
        baseline = run131_screening_cached(baseline_path,"val",device,recipe,baseline=True)
        results=[]
        for index,relative in enumerate(frozen["checkpoints"],1):
            print(f"[checkpoint {index}/{len(frozen['checkpoints'])}]",flush=True)
            results.append(run131_screening_cached(run.ROOT/relative,"val",device,recipe,
                                                   expected_sha256=frozen["files"][relative]))
        expected_steps=[parse_checkpoint_step(Path(p)) for p in frozen["checkpoints"]]
        if [m["checkpoint_step"] for m in results]!=expected_steps:
            raise RuntimeError("Missing, duplicated or misidentified screening results")
        ranked,selected=screening_choose(results,baseline)
        selection={"definition":digest,"weekly_protocol":recipe,"selected":selected if final_ready else None,
                   "provisional_leader":selected,"baseline":baseline,"ranked":ranked,
                   "test_opened":False,"live_authorized":False,"evaluated_steps":expected_steps,
                   "expected_checkpoints":len(expected_steps),"evaluated_checkpoints":len(results),
                   "inventory_complete":final_ready,"deferred_checkpoints":frozen["deferred_checkpoints"],
                   "step_zero_diagnostic":next((m for m in results if m["checkpoint_step"]==0),None),
                   "status":("SELECTED_ON_VALIDATION" if selected is not None else "NO_VALIDATION_WINNER")
                            if final_ready else "PROVISIONAL_VALIDATION_RANKING"}
        result_path = selection_path if final_ready else sweep_output / "selection.json"
        if result_path.exists() and run.read(result_path)!=selection:
            raise RuntimeError("Cannot change a frozen selection")
        continuous_atomic_json(result_path,selection)
        lines=[f"# {getattr(run, 'LABEL', 'Run131')} weekly validation ranking","","Baseline: "+continuous_line(baseline),"",
               "Rank: total net, lower stitched DD, pooled realized PF, earlier step. All four baseline gates required.","",
               "| Step | Net | DD | PF | Trades | Positive weeks | Pass |","|---|---|---|---|---|---|---|"]
        for m in ranked:
            lines.append(f"| {m['checkpoint_step']} | {m['net']:.2f} | {m['dd']:.2f} | {continuous_number(m['pf'])} | {m['trades']} | {m['positive_weeks']}/6 | {all(continuous_compare(m,baseline).values())} |")
        lines.extend(["",f"Status: {selection['status']}. Available checkpoints evaluated: {len(results)}.",
                      f"Provisional leader: {selected}. Final selected: {selection['selected']}.",
                      f"Deferred checkpoints: {frozen['deferred_checkpoints']}.",
                      "New checkpoints require another VAL invocation; unchanged complete results are reused.",
                      "Test not opened. No live promotion."])
        _atomic_write_text(sweep_output/"ranking.md","\n".join(lines))
        _atomic_write_text(output/("ranking.md" if final_ready else "ranking_provisional.md"),"\n".join(lines))
        print(selection["status"],selected,f"Report: {sweep_output/'ranking.md'}",flush=True)
    finally:
        lock.unlink()


def screening_inventory(directory, training_config, *, require_complete):
    """Every saved checkpoint, with coverage of every end-of-rollout save threshold."""
    interval = int(training_config["checkpoint_every_steps"])
    rollout = int(training_config["n_steps"])
    total = int(training_config["total_timesteps"])
    if not 0 < rollout < interval or total <= 0:
        raise ValueError("Unsupported checkpoint schedule; cannot certify inventory")
    checkpoints = sorted((Path(directory) / "models/checkpoints").glob("checkpoint_step_*.pt"),
                         key=parse_checkpoint_step)
    steps = [parse_checkpoint_step(p) for p in checkpoints]
    if len(set(steps)) != len(steps) or any(s < 0 or s > total for s in steps):
        raise RuntimeError("Duplicate or out-of-range checkpoint steps")
    # Resuming from an extra force-save can shift the rollout grid. The save
    # must still occur at/after its threshold and strictly within one rollout.
    thresholds = list(range(interval, total + 1, interval))
    missing = [t for t in thresholds if not any(t <= s <= min(total, t + rollout - 1) for s in steps)]
    complete = 0 in steps and total in steps and not missing
    report = {"checkpoint_interval": interval, "rollout_steps": rollout, "total_timesteps": total,
              "expected_periodic_saves": len(thresholds), "found": len(steps), "steps": steps,
              "missing_thresholds": missing, "step_zero_present": 0 in steps,
              "final_present": total in steps, "complete": complete,
              "subsampling": False, "extra_force_saves_included": True}
    if require_complete and not complete:
        raise RuntimeError(f"Incomplete checkpoint inventory: {len(missing)} missing save thresholds; "
                           f"step_zero={0 in steps}, final={total in steps}. No screening started.")
    return checkpoints, report


def run131_screening_dataset(plan):
    """Metadata and clock audit only; no prices, policy predictions or outcomes."""
    run = _run131()
    candidate = run.read(run.DATA / "metadata.json")
    baseline = run.read(run.BASELINE_DATA / "metadata.json")
    with np.load(run.DATA / "dataset_bundle.npz", allow_pickle=False) as bundle:
        stamps = bundle["time_real"]
    with np.load(run.BASELINE_DATA / "dataset_bundle.npz", allow_pickle=False) as bundle:
        if not np.array_equal(stamps, bundle["time_real"]):
            raise RuntimeError("Baseline and candidate calendars differ")
    ranges = candidate["split_ranges"]
    if ranges != baseline["split_ranges"] or ranges != plan["window"]["split_ranges"]:
        raise RuntimeError("Dataset split ranges differ from the frozen plan")
    if not (ranges["train"][1] <= ranges["val"][0] < ranges["val"][1] <= ranges["test"][0]):
        raise RuntimeError("Training, validation and test overlap")
    result = {"training": plan["split_dates"]["train"], "research_untouched_holdout": False}
    for split in ("val", "test"):
        geo = continuous_geometry(candidate, split)
        if geo != continuous_geometry(baseline, split):
            raise RuntimeError("Baseline and candidate decision geometry differ")
        windows = weekly_episode_geometry(stamps,candidate,split)
        result[split] = {"split_range":geo["split_range"],"split_dates":plan["split_dates"][split],
                         "windows":windows,"steps":sum(w["steps"] for w in windows),
                         "scored_bars":sum(w["bars"] for w in windows),
                         "episodes":6,"resets_inside":0,"resets_between":5,"normalizer_update":False}
    return result


def run131_screening_cli(args, argv):
    allowed = {"--run", "--screening", "--split", "--device", "--screening-plan-only", "--baseline-only"}
    supplied = {token.split("=", 1)[0] for token in argv if token.startswith("--")}
    if supplied - allowed:
        raise SystemExit("Frozen Run131 screening refuses checkpoint filters, episode overrides or overlays: "
                         + ", ".join(sorted(supplied - allowed)))
    run = _run131()
    if args.run != run.TAG or args.split not in ("val", "test"):
        raise SystemExit("Run131 screening requires its exact tag and --split val or test")
    if getattr(args, "screening_plan_only", False):
        plan = run.verify()
        directory = run.ROOT / plan["training_config"]["artifact_root"] / run.TAG
        _, inventory = screening_inventory(directory, plan["training_config"], require_complete=False)
        print(json.dumps({"status": "SCREENING_PLAN_ONLY", "dataset": run131_screening_dataset(plan),
                          "inventory": inventory, "selection": plan["evaluation"],
                          "training_active": (directory / getattr(run, "TRAIN_LOCK", "run131_train.lock")).exists(),
                          "policy_evaluated": False, "test_evaluated": False}, indent=2))
        return 0
    run131_screening_run(args.split,args.device,baseline_only=bool(getattr(args,"baseline_only",False)))
    return 0


def main() -> int:
    args = parse_args()
    run132_tag = "RevivalRun132_M5xLSTMPPO_RAW_FullHistoryRiskContext"
    if getattr(args, "screening", None) == "run132" or args.run == run132_tag:
        if getattr(args, "screening", None) not in (None, "run132"):
            raise SystemExit("Run132 requires its own screening profile")
        token = _SCREENING_PROFILE.set("run132")
        try:
            return run131_screening_cli(args, sys.argv[1:])
        finally:
            _SCREENING_PROFILE.reset(token)
    if getattr(args, "screening", None) or args.run == "RevivalRun131_M5xLSTMPPO_RAW_FreshBaseline":
        return run131_screening_cli(args, sys.argv[1:])
    if getattr(args, "screening_plan_only", False):
        raise SystemExit("--screening-plan-only requires --screening")
    if getattr(args, "baseline_only", False):
        raise SystemExit("--baseline-only requires Run131 screening")
    deterministic = not args.stochastic
    if args.every_nth <= 0:
        raise SystemExit("--every-nth must be >= 1")
    if args.episodes <= 0:
        raise SystemExit("--episodes must be >= 1")
    if args.start_count <= 0:
        raise SystemExit("--start-count must be >= 1")
    if args.start_index is not None and args.start_indices:
        raise SystemExit("--start-index and --start-indices are mutually exclusive")
    if args.start_index is not None and args.start_count > 1:
        raise SystemExit("--start-index cannot be combined with --start-count > 1")
    if args.start_indices and args.start_count > 1:
        raise SystemExit("--start-indices cannot be combined with --start-count > 1")
    if args.execution_cost_points is not None and args.execution_cost_points < 0.0:
        raise SystemExit("--execution-cost-points must be >= 0")
    if (
        args.management_manual_close_deferral_bars is not None
        and args.management_manual_close_deferral_bars < 0
    ):
        raise SystemExit("--management-manual-close-deferral-bars must be >= 0")
    if args.management_long_max_hold_grace:
        if args.management_long_max_hold_grace_bars < 0:
            raise SystemExit("--management-long-max-hold-grace-bars must be >= 0")
        grace_thresholds = (
            args.management_long_max_hold_grace_min_pnl_to_target,
            args.management_long_max_hold_grace_min_mfe_to_target,
            args.management_long_max_hold_grace_min_retained_mfe,
        )
        if not all(math.isfinite(value) and value >= 0.0 for value in grace_thresholds):
            raise SystemExit(
                "--management-long-max-hold-grace thresholds must be finite and >= 0"
            )
    try:
        (
            entry_long_range_quality_band_filter_enabled,
            entry_long_range_quality_bands,
        ) = resolve_entry_long_range_quality_override(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    run_dir = Path(args.artifact_root) / args.run
    if not run_dir.exists():
        raise SystemExit(f"Run directory not found: {run_dir}")

    run_config = load_run_config(run_dir)
    explicit_steps = parse_explicit_steps(args.steps) if args.steps else None
    if explicit_steps:
        checkpoints = select_checkpoints_by_steps(run_dir, explicit_steps)
    else:
        checkpoints = select_checkpoints(
            run_dir,
            min_step=args.min_step,
            max_step=args.max_step,
            every_nth=args.every_nth,
            limit=args.limit,
        )
    if not checkpoints:
        raise SystemExit("No checkpoints matched the requested range.")

    device = resolve_device(args.device)
    eval_log_dir = run_dir / "analysis" / "eval" / "env_logs"
    explicit_start_indices = (
        parse_explicit_start_indices(args.start_indices)
        if args.start_indices
        else None
    )
    multi_start_indices: list[int] | None = None
    if explicit_start_indices is not None or args.start_count > 1:
        multi_start_indices = resolve_multi_start_indices(
            run_config,
            split=args.split,
            episodes=args.episodes,
            episode_max_steps=args.episode_max_steps,
            explicit_indices=explicit_start_indices,
            start_count=(
                len(explicit_start_indices)
                if explicit_start_indices is not None
                else int(args.start_count)
            ),
            eval_log_dir=eval_log_dir,
            execution_cost_points=args.execution_cost_points,
            position_slots=args.position_slots,
            management_long_max_hold_grace_enabled=(
                True if args.management_long_max_hold_grace else None
            ),
            management_long_max_hold_grace_bars=(
                args.management_long_max_hold_grace_bars
            ),
            management_long_max_hold_grace_min_pnl_to_target=(
                args.management_long_max_hold_grace_min_pnl_to_target
            ),
            management_long_max_hold_grace_min_mfe_to_target=(
                args.management_long_max_hold_grace_min_mfe_to_target
            ),
            management_long_max_hold_grace_min_retained_mfe=(
                args.management_long_max_hold_grace_min_retained_mfe
            ),
            entry_long_range_quality_band_filter_enabled=(
                entry_long_range_quality_band_filter_enabled
            ),
            entry_long_range_quality_bands=entry_long_range_quality_bands,
        )
    print(
        render_eval_plan(
            run_name=args.run,
            split=args.split,
            checkpoint_count=len(checkpoints),
            episodes=args.episodes,
            episode_max_steps=args.episode_max_steps,
            min_step=args.min_step,
            max_step=args.max_step,
            every_nth=args.every_nth,
            start_index=args.start_index,
            start_indices=multi_start_indices,
            device=device,
            deterministic=deterministic,
            zero_long_context=bool(args.zero_long_context),
            reset_actor_recurrent_state=bool(args.reset_actor_recurrent_state),
            zero_market_micro_feature=args.zero_market_micro_feature,
            explicit_steps=explicit_steps,
            execution_cost_points=args.execution_cost_points,
            position_slots=args.position_slots,
            management_manual_close_deferral_bars=(
                args.management_manual_close_deferral_bars
            ),
            management_long_max_hold_grace_enabled=bool(
                args.management_long_max_hold_grace
            ),
            management_long_max_hold_grace_bars=(
                args.management_long_max_hold_grace_bars
            ),
            management_long_max_hold_grace_min_pnl_to_target=(
                args.management_long_max_hold_grace_min_pnl_to_target
            ),
            management_long_max_hold_grace_min_mfe_to_target=(
                args.management_long_max_hold_grace_min_mfe_to_target
            ),
            management_long_max_hold_grace_min_retained_mfe=(
                args.management_long_max_hold_grace_min_retained_mfe
            ),
            entry_long_range_quality_band_filter_enabled=(
                entry_long_range_quality_band_filter_enabled
            ),
            entry_long_range_quality_bands=entry_long_range_quality_bands,
        ),
        flush=True,
    )
    ablation_labels: list[str] = []
    if args.zero_long_context:
        ablation_labels.append("zero_long_context")
    if args.reset_actor_recurrent_state:
        ablation_labels.append("reset_actor_recurrent_state")
    if args.zero_market_micro_feature:
        safe_feature = "".join(
            char if char.isalnum() or char in {"_", "-"} else "_"
            for char in str(args.zero_market_micro_feature)
        )
        ablation_labels.append(f"zero_micro_{safe_feature}")
    if args.execution_cost_points is not None:
        cost_label = f"{float(args.execution_cost_points):g}".replace(".", "p")
        ablation_labels.append(f"cost_{cost_label}")
    if args.management_manual_close_deferral_bars is not None:
        ablation_labels.append(
            f"manual_close_defer_{int(args.management_manual_close_deferral_bars)}"
        )
    if args.management_long_max_hold_grace:
        grace_values = (
            args.management_long_max_hold_grace_bars,
            args.management_long_max_hold_grace_min_pnl_to_target,
            args.management_long_max_hold_grace_min_mfe_to_target,
            args.management_long_max_hold_grace_min_retained_mfe,
        )
        grace_label = "_".join(
            f"{value:g}".replace("-", "m").replace(".", "p")
            for value in grace_values
        )
        ablation_labels.append(f"long_max_hold_grace_{grace_label}")
    if entry_long_range_quality_band_filter_enabled is not None:
        if entry_long_range_quality_band_filter_enabled:
            assert entry_long_range_quality_bands is not None
            band_label = "_".join(
                f"{float(value):g}".replace("-", "m").replace(".", "p")
                for value in entry_long_range_quality_bands
            )
            ablation_labels.append(f"long_range_quality_filter_{band_label}")
        else:
            ablation_labels.append("long_range_quality_filter_off")
    if multi_start_indices is not None:
        ablation_labels.append(f"multistart_{len(multi_start_indices)}")
    txt_path, json_path, jsonl_path = build_output_paths(
        run_dir,
        args.split,
        args.min_step,
        args.max_step,
        ablation_label="_".join(ablation_labels) if ablation_labels else None,
    )
    partial_txt_path = partial_output_path(txt_path)
    partial_json_path = partial_output_path(json_path)
    partial_jsonl_path = partial_output_path(jsonl_path)
    results: list[dict[str, Any]] = []
    starts_for_loop: list[int | None] = (
        list(multi_start_indices)
        if multi_start_indices is not None
        else [args.start_index]
    )
    total_tasks = len(checkpoints) * len(starts_for_loop)
    completed_tasks = 0
    initial_equity_usd = float(
        run_config.get("env_config", {}).get("initial_portfolio_usd", 500.0)
    )
    for checkpoint_index, checkpoint_path in enumerate(checkpoints, start=1):
        checkpoint_start_results: list[dict[str, Any]] = []
        for evaluation_start in starts_for_loop:
            result = evaluate_checkpoint(
                checkpoint_path,
                run_dir=run_dir,
                run_config=run_config,
                split=args.split,
                episodes=args.episodes,
                episode_max_steps=args.episode_max_steps,
                start_index=evaluation_start,
                device=device,
                deterministic=deterministic,
                use_amp=args.amp,
                zero_long_context=bool(args.zero_long_context),
                reset_actor_recurrent_state_each_step=bool(args.reset_actor_recurrent_state),
                zero_market_micro_feature=args.zero_market_micro_feature,
                eval_log_dir=eval_log_dir,
                execution_cost_points=args.execution_cost_points,
                position_slots=args.position_slots,
                management_manual_close_deferral_bars=(
                    args.management_manual_close_deferral_bars
                ),
                management_long_max_hold_grace_enabled=(
                    True if args.management_long_max_hold_grace else None
                ),
                management_long_max_hold_grace_bars=(
                    args.management_long_max_hold_grace_bars
                ),
                management_long_max_hold_grace_min_pnl_to_target=(
                    args.management_long_max_hold_grace_min_pnl_to_target
                ),
                management_long_max_hold_grace_min_mfe_to_target=(
                    args.management_long_max_hold_grace_min_mfe_to_target
                ),
                management_long_max_hold_grace_min_retained_mfe=(
                    args.management_long_max_hold_grace_min_retained_mfe
                ),
                entry_long_range_quality_band_filter_enabled=(
                    entry_long_range_quality_band_filter_enabled
                ),
                entry_long_range_quality_bands=entry_long_range_quality_bands,
                log_trade_events=bool(args.log_trade_events),
            )
            checkpoint_start_results.append(result)
            completed_tasks += 1
            print(
                render_partial_progress(completed_tasks, total_tasks, result),
                flush=True,
            )
        if multi_start_indices is not None:
            results.append(
                aggregate_multi_start_results(
                    checkpoint_start_results,
                    initial_equity_usd=initial_equity_usd,
                )
            )
        else:
            results.append(checkpoint_start_results[0])
        write_partial_text_report(
            partial_txt_path,
            run_name=args.run,
            results=results,
            current_index=checkpoint_index,
            total=len(checkpoints),
        )
        write_partial_structured_outputs(
            partial_json_path,
            partial_jsonl_path,
            results=results,
            current_index=checkpoint_index,
            total=len(checkpoints),
        )

    text = render_summary(args.run, results)
    print(text)
    txt_path = write_outputs(
        txt_path,
        json_path,
        jsonl_path,
        results=results,
        text=text,
    )
    print(f"[eval] report: {txt_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
