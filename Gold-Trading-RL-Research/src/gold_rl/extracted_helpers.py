"""Verbatim helpers extracted from source modules that are NOT part of the public copy.

Public-copy note (not in the original source): the modules these come from are
run-specific preparation scripts or the live-trading runtime, which are excluded
from this repository. Only the single symbol each public module imported is kept,
byte-for-byte in its function body, so the public modules import without them.

- FIELDS                         <- run131_dataset_audit.py
- stats_for_group                <- run130_recent_teacher_refresh.py
- build_policy_decision_context  <- revival_live_runtime.py (pure tensor -> dict helper;
                                    no broker or terminal code)
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from gold_rl.policy_v1 import PolicyV1Config, oracle_side_probs_from_logits
from gold_rl.revival import ENTRY_OUTCOME_LABELS

# --- from run131_dataset_audit.py -------------------------------------------
FIELDS = ("time", "open", "high", "low", "close", "tick_volume", "spread", "real_volume")


# --- from run130_recent_teacher_refresh.py -----------------------------------
def stats_for_group(features: np.ndarray, mask: np.ndarray) -> dict[str, list[float]]:
    """Match transformer's train-only normalization calculation."""
    data = np.asarray(features)[np.asarray(mask, dtype=bool)]
    if data.size == 0:
        raise ValueError("Cannot fit normalization statistics on an empty population.")
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    clip_low = np.percentile(data, 0.1, axis=0)
    clip_high = np.percentile(data, 99.9, axis=0)
    clip_span = np.maximum(clip_high - clip_low, 1e-6)
    clip_pad = np.maximum(clip_span * 0.05, 1e-3)
    return {
        "mean": mean.astype(float).tolist(),
        "std": std.astype(float).tolist(),
        "clip_low": (clip_low - clip_pad).astype(float).tolist(),
        "clip_high": (clip_high + clip_pad).astype(float).tolist(),
    }


# --- from revival_live_runtime.py ---------------------------------------------
def build_policy_decision_context(output: Any, config: PolicyV1Config) -> dict[str, Any]:
    """Compact decision snapshot attached to trade-open events.

    Training, live inference, and offline evaluation must attach the same
    context to new trades because the env persists the oracle label on the
    opened slot for management heuristics.
    """
    with torch.inference_mode():
        fast_probs = oracle_side_probs_from_logits(output.oracle_fast_logits.detach()).reshape(-1).cpu().tolist()
        mid_probs = oracle_side_probs_from_logits(output.oracle_mid_logits.detach()).reshape(-1).cpu().tolist()
        slow_probs = oracle_side_probs_from_logits(output.oracle_slow_logits.detach()).reshape(-1).cpu().tolist()
        long_outcome_probs = torch.softmax(output.entry_outcome_long_logits.detach(), dim=-1).reshape(-1).cpu().tolist()
        short_outcome_probs = torch.softmax(output.entry_outcome_short_logits.detach(), dim=-1).reshape(-1).cpu().tolist()

    if min(len(fast_probs), len(mid_probs), len(slow_probs)) < 2:
        return {}

    weight_fast = float(config.oracle_prior_fast_weight)
    weight_mid = float(config.oracle_prior_mid_weight)
    weight_slow = float(config.oracle_prior_slow_weight)
    denom = max(weight_fast + weight_mid + weight_slow, 1e-9)
    score = (
        weight_fast * (float(fast_probs[1]) - float(fast_probs[0]))
        + weight_mid * (float(mid_probs[1]) - float(mid_probs[0]))
        + weight_slow * (float(slow_probs[1]) - float(slow_probs[0]))
    ) / denom
    confidence = (
        weight_fast * max(float(fast_probs[0]), float(fast_probs[1]))
        + weight_mid * max(float(mid_probs[0]), float(mid_probs[1]))
        + weight_slow * max(float(slow_probs[0]), float(slow_probs[1]))
    ) / denom
    if score >= 0.05:
        label = "long"
    elif score <= -0.05:
        label = "short"
    else:
        label = "neutral"

    context: dict[str, Any] = {
        "oracle": {
            "fast_p_short": float(fast_probs[0]),
            "fast_p_short_edge": float(fast_probs[0]),
            "fast_p_neutral": max(0.0, 1.0 - max(float(fast_probs[0]), float(fast_probs[1]))),
            "fast_p_no_edge": max(0.0, 1.0 - max(float(fast_probs[0]), float(fast_probs[1]))),
            "fast_p_long": float(fast_probs[1]),
            "fast_p_long_edge": float(fast_probs[1]),
            "mid_p_short": float(mid_probs[0]),
            "mid_p_short_edge": float(mid_probs[0]),
            "mid_p_neutral": max(0.0, 1.0 - max(float(mid_probs[0]), float(mid_probs[1]))),
            "mid_p_no_edge": max(0.0, 1.0 - max(float(mid_probs[0]), float(mid_probs[1]))),
            "mid_p_long": float(mid_probs[1]),
            "mid_p_long_edge": float(mid_probs[1]),
            "slow_p_short": float(slow_probs[0]),
            "slow_p_short_edge": float(slow_probs[0]),
            "slow_p_neutral": max(0.0, 1.0 - max(float(slow_probs[0]), float(slow_probs[1]))),
            "slow_p_no_edge": max(0.0, 1.0 - max(float(slow_probs[0]), float(slow_probs[1]))),
            "slow_p_long": float(slow_probs[1]),
            "slow_p_long_edge": float(slow_probs[1]),
            "directional_score": float(score),
            "edge_score": float(score),
            "confidence": float(confidence),
            "directional_label": label,
            "edge_label": label,
        }
    }
    if min(len(long_outcome_probs), len(short_outcome_probs)) >= 3:
        long_score = float(long_outcome_probs[2]) - float(long_outcome_probs[0])
        short_score = float(short_outcome_probs[2]) - float(short_outcome_probs[0])
        context["entry_outcome"] = {
            "long_p_bad": float(long_outcome_probs[0]),
            "long_p_neutral": float(long_outcome_probs[1]),
            "long_p_good": float(long_outcome_probs[2]),
            "long_score": float(long_score),
            "long_label": ENTRY_OUTCOME_LABELS[int(np.argmax(long_outcome_probs))],
            "short_p_bad": float(short_outcome_probs[0]),
            "short_p_neutral": float(short_outcome_probs[1]),
            "short_p_good": float(short_outcome_probs[2]),
            "short_score": float(short_score),
            "short_label": ENTRY_OUTCOME_LABELS[int(np.argmax(short_outcome_probs))],
        }
    return context
