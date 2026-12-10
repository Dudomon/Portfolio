#!/usr/bin/env python
"""Offline transformer for the Revival trading stack."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


ENTRY_LABELS = [
    "breakout_expansion",
    "trend_pullback",
    "continuation_momentum",
    "reversal_rejection",
    "range_reversion",
    "hedge_probe",
    "no_edge",
]

MANAGEMENT_LABELS = [
    "take_profit",
    "stop_out",
    "time_decay",
    "regime_flip",
    "risk_cut",
    "hedge_complete",
    "no_exit",
]

ORACLE_LABELS = [
    "short_edge",
    "no_edge",
    "long_edge",
]

ORACLE_HORIZON_NAMES = ("fast", "mid", "slow")

MARKET_OBSERVATION_SCHEMA_STANDARD = "standard_v1"
MARKET_OBSERVATION_SCHEMA_RAW_MICRO_BREAKOUT240 = "raw_micro_breakout240_v1"
MARKET_OBSERVATION_SCHEMA_RAW_MICRO_HTF_TREND = "raw_micro_htf_trend_v1"
MARKET_OBSERVATION_SCHEMA_RAW_COMPACT = "raw_compact_v1"
MARKET_OBSERVATION_SCHEMAS = (
    MARKET_OBSERVATION_SCHEMA_STANDARD,
    MARKET_OBSERVATION_SCHEMA_RAW_MICRO_BREAKOUT240,
    MARKET_OBSERVATION_SCHEMA_RAW_MICRO_HTF_TREND,
    MARKET_OBSERVATION_SCHEMA_RAW_COMPACT,
)
MICRO_BREAKOUT240_HISTORY_FEATURE = "breakout_pressure_240_history"
MICRO_HTF_TREND_HISTORY_FEATURE = "sma192_slope_atr_history"


@dataclass(frozen=True)
class TransformerConfig:
    input_path: str
    output_dir: str
    point_size: float = 1.0
    stop_points: float = 14.0
    target_points: float = 32.0
    min_hold_bars: int = 240
    max_hold_bars: int = 2880
    micro_window: int = 24
    warmup_bars: int = 240
    segment_cooldown_bars: int = 30
    max_rows: int | None = None
    train_ratio: float = 0.80
    val_ratio: float = 0.10
    oracle_fast_horizon: int = 15
    oracle_mid_horizon: int = 60
    oracle_slow_horizon: int = 240
    oracle_long_fast_weight: float = 0.10
    oracle_long_mid_weight: float = 0.30
    oracle_long_slow_weight: float = 0.60
    oracle_short_fast_weight: float = 0.60
    oracle_short_mid_weight: float = 0.30
    oracle_short_slow_weight: float = 0.10
    oracle_long_adverse_weight: float = 0.20
    oracle_short_adverse_weight: float = 0.10
    oracle_sigma_threshold: float = 0.40
    oracle_edge_adverse_weight: float = 0.70
    oracle_edge_fast_mfe_to_target: float = 0.10
    oracle_edge_mid_mfe_to_target: float = 0.22
    oracle_edge_slow_mfe_to_target: float = 0.35
    oracle_edge_fast_max_mae_to_stop: float = 0.90
    oracle_edge_mid_max_mae_to_stop: float = 0.92
    oracle_edge_slow_max_mae_to_stop: float = 0.95
    oracle_edge_fast_margin: float = 0.035
    oracle_edge_mid_margin: float = 0.055
    oracle_edge_slow_margin: float = 0.080
    oracle_edge_fast_min_score: float = -0.05
    oracle_edge_mid_min_score: float = -0.03
    oracle_edge_slow_min_score: float = 0.00
    oracle_m5_input_path: str = "data/gold_m5.csv"
    oracle_m15_input_path: str = "data/gold_m15.csv"
    oracle_fast_lookback: int = 60
    oracle_mid_lookback: int = 48
    oracle_slow_lookback: int = 24
    oracle_context_clip: float = 6.0
    volatility_log_scale: bool = False
    volatility_percentile_features: bool = False
    time_features_passthrough_normalizer: bool = False
    stationary_risk_features: bool = False
    market_observation_schema: str = MARKET_OBSERVATION_SCHEMA_STANDARD


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the processed market dataset bundle.")
    parser.add_argument("--input", default="data/gold_m1.csv")
    parser.add_argument("--output-dir", default="data/processed_gold_v1")
    parser.add_argument("--point-size", type=float, default=1.0)
    parser.add_argument("--stop-points", type=float, default=14.0)
    parser.add_argument("--target-points", type=float, default=32.0)
    parser.add_argument("--min-hold-bars", type=int, default=240)
    parser.add_argument("--max-hold-bars", type=int, default=2880)
    parser.add_argument("--micro-window", type=int, default=24)
    parser.add_argument("--warmup-bars", type=int, default=240)
    parser.add_argument("--segment-cooldown-bars", type=int, default=30)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--train-ratio", type=float, default=0.80)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument(
        "--market-observation-schema",
        choices=MARKET_OBSERVATION_SCHEMAS,
        default=MARKET_OBSERVATION_SCHEMA_STANDARD,
    )
    parser.add_argument("--oracle-fast-horizon", type=int, default=15)
    parser.add_argument("--oracle-mid-horizon", type=int, default=60)
    parser.add_argument("--oracle-slow-horizon", type=int, default=240)
    parser.add_argument("--oracle-long-fast-weight", type=float, default=0.10)
    parser.add_argument("--oracle-long-mid-weight", type=float, default=0.30)
    parser.add_argument("--oracle-long-slow-weight", type=float, default=0.60)
    parser.add_argument("--oracle-short-fast-weight", type=float, default=0.60)
    parser.add_argument("--oracle-short-mid-weight", type=float, default=0.30)
    parser.add_argument("--oracle-short-slow-weight", type=float, default=0.10)
    parser.add_argument("--oracle-long-adverse-weight", type=float, default=0.20)
    parser.add_argument("--oracle-short-adverse-weight", type=float, default=0.10)
    parser.add_argument("--oracle-sigma-threshold", type=float, default=0.40)
    parser.add_argument("--oracle-edge-adverse-weight", type=float, default=0.70)
    parser.add_argument("--oracle-edge-fast-mfe-to-target", type=float, default=0.10)
    parser.add_argument("--oracle-edge-mid-mfe-to-target", type=float, default=0.22)
    parser.add_argument("--oracle-edge-slow-mfe-to-target", type=float, default=0.35)
    parser.add_argument("--oracle-edge-fast-max-mae-to-stop", type=float, default=0.90)
    parser.add_argument("--oracle-edge-mid-max-mae-to-stop", type=float, default=0.92)
    parser.add_argument("--oracle-edge-slow-max-mae-to-stop", type=float, default=0.95)
    parser.add_argument("--oracle-edge-fast-margin", type=float, default=0.035)
    parser.add_argument("--oracle-edge-mid-margin", type=float, default=0.055)
    parser.add_argument("--oracle-edge-slow-margin", type=float, default=0.080)
    parser.add_argument("--oracle-edge-fast-min-score", type=float, default=-0.05)
    parser.add_argument("--oracle-edge-mid-min-score", type=float, default=-0.03)
    parser.add_argument("--oracle-edge-slow-min-score", type=float, default=0.00)
    parser.add_argument("--oracle-m5-input", default="data/gold_m5.csv")
    parser.add_argument("--oracle-m15-input", default="data/gold_m15.csv")
    parser.add_argument("--oracle-fast-lookback", type=int, default=60)
    parser.add_argument("--oracle-mid-lookback", type=int, default=48)
    parser.add_argument("--oracle-slow-lookback", type=int, default=24)
    parser.add_argument("--oracle-context-clip", type=float, default=6.0)
    parser.add_argument("--volatility-log-scale", action="store_true")
    parser.add_argument("--volatility-percentile-features", action="store_true")
    parser.add_argument("--time-features-passthrough-normalizer", action="store_true")
    parser.add_argument(
        "--stationary-risk-features",
        action="store_true",
        help=(
            "Use local-vol/ATR denominators for risk-scale market features. "
            "This keeps live/train parity while preventing fixed SL/TP denominators "
            "from saturating under high-vol OOD regimes."
        ),
    )
    return parser.parse_args()


def load_gapless_csv(path: Path, max_rows: int | None) -> dict[str, np.ndarray]:
    raw = np.loadtxt(
        path,
        delimiter=",",
        skiprows=1,
        usecols=(0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 12),
        max_rows=max_rows,
        dtype=np.float64,
    )
    if raw.ndim == 1:
        raw = raw[None, :]

    return {
        "time": raw[:, 0].astype(np.int64),
        "open": raw[:, 1].astype(np.float32),
        "high": raw[:, 2].astype(np.float32),
        "low": raw[:, 3].astype(np.float32),
        "close": raw[:, 4].astype(np.float32),
        "tick_volume": raw[:, 5].astype(np.float32),
        "spread": raw[:, 6].astype(np.float32),
        "real_volume": raw[:, 7].astype(np.float32),
        "time_real": raw[:, 8].astype(np.int64),
        "segment_id": raw[:, 9].astype(np.int32),
        "gap_before_seconds": raw[:, 10].astype(np.int32),
    }


def segment_ranges(segment_id: np.ndarray) -> list[tuple[int, int]]:
    if len(segment_id) == 0:
        return []
    changes = np.nonzero(np.diff(segment_id) != 0)[0] + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [len(segment_id)]))
    return list(zip(starts.tolist(), ends.tolist()))


def shift(values: np.ndarray, periods: int, fill_value: float) -> np.ndarray:
    out = np.full(values.shape, fill_value, dtype=np.float32)
    if periods == 0:
        out[:] = values
        return out
    if periods > 0:
        out[periods:] = values[:-periods]
    else:
        periods = abs(periods)
        out[:-periods] = values[periods:]
    return out


def rolling_sum(values: np.ndarray, window: int) -> np.ndarray:
    out = np.full(values.shape, np.nan, dtype=np.float32)
    if window <= 0:
        raise ValueError("window must be positive")
    padded = np.concatenate(([0.0], values.astype(np.float64)))
    cumsum = np.cumsum(padded, dtype=np.float64)
    out[window - 1 :] = (cumsum[window:] - cumsum[:-window]).astype(np.float32)
    return out


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    return rolling_sum(values, window) / np.float32(window)


def rolling_std(values: np.ndarray, window: int) -> np.ndarray:
    mean = rolling_mean(values, window)
    mean_sq = rolling_mean(values * values, window)
    variance = np.maximum(mean_sq - mean * mean, 0.0)
    return np.sqrt(variance, dtype=np.float32)


def rolling_percentile_approx(values: np.ndarray, window: int) -> np.ndarray:
    """Cheap causal percentile-like rank from rolling z-score.

    Exact rolling ranks need a sorted-window data structure. This feature is
    only a regime conditioner, so a logistic transform of rolling z-score gives
    a stable bounded proxy without adding heavy dependencies to the transformer.
    Output is centered to [-1, 1].
    """
    mean = rolling_mean(values, window)
    std = np.maximum(rolling_std(values, window), 1e-6)
    z = np.clip((values - mean) / std, -8.0, 8.0)
    pct = 1.0 / (1.0 + np.exp(-1.702 * z))
    return (2.0 * pct - 1.0).astype(np.float32)


def rolling_max(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 0:
        raise ValueError("window must be positive")
    values = np.asarray(values, dtype=np.float32)
    out = np.full(values.shape, np.nan, dtype=np.float32)
    if values.size == 0 or window > values.size:
        return out
    # Live inference rebuilds small rolling bundles every minute. Keep that path
    # out of Python deque loops because Python 3.14 has shown fatal cache-frame
    # crashes inside this hot loop on the MT5 worker thread.
    if values.size * window <= 50_000_000:
        windows = np.lib.stride_tricks.sliding_window_view(values, window)
        out[window - 1 :] = np.max(windows, axis=-1).astype(np.float32)
        return out
    dq: list[int] = []
    head = 0
    for idx, value in enumerate(values):
        while len(dq) > head and values[dq[-1]] <= value:
            dq.pop()
        dq.append(idx)
        while len(dq) > head and dq[head] <= idx - window:
            head += 1
        if idx >= window - 1:
            out[idx] = values[dq[head]]
    return out


def rolling_min(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 0:
        raise ValueError("window must be positive")
    values = np.asarray(values, dtype=np.float32)
    out = np.full(values.shape, np.nan, dtype=np.float32)
    if values.size == 0 or window > values.size:
        return out
    if values.size * window <= 50_000_000:
        windows = np.lib.stride_tricks.sliding_window_view(values, window)
        out[window - 1 :] = np.min(windows, axis=-1).astype(np.float32)
        return out
    dq: list[int] = []
    head = 0
    for idx, value in enumerate(values):
        while len(dq) > head and values[dq[-1]] >= value:
            dq.pop()
        dq.append(idx)
        while len(dq) > head and dq[head] <= idx - window:
            head += 1
        if idx >= window - 1:
            out[idx] = values[dq[head]]
    return out


def future_rolling_max(values: np.ndarray, window: int) -> np.ndarray:
    shifted = shift(values, -1, float(values[-1]))
    return rolling_max(shifted[::-1], window)[::-1]


def future_rolling_min(values: np.ndarray, window: int) -> np.ndarray:
    shifted = shift(values, -1, float(values[-1]))
    return rolling_min(shifted[::-1], window)[::-1]


def ema(values: np.ndarray, span: int) -> np.ndarray:
    alpha = np.float32(2.0 / (span + 1.0))
    out = np.empty(values.shape, dtype=np.float32)
    out[0] = values[0]
    for idx in range(1, len(values)):
        out[idx] = alpha * values[idx] + (1.0 - alpha) * out[idx - 1]
    return out


def signed_log1p_scale(values: np.ndarray, scale: float) -> np.ndarray:
    scale = max(float(scale), 1e-6)
    return (np.sign(values) * np.log1p(np.abs(values) / scale)).astype(np.float32)


def positive_log1p_scale(values: np.ndarray, scale: float) -> np.ndarray:
    scale = max(float(scale), 1e-6)
    return np.log1p(np.maximum(values, 0.0) / scale).astype(np.float32)


def safe_positive_ratio(numerator: np.ndarray, denominator: np.ndarray | float) -> np.ndarray:
    return (np.maximum(numerator, 0.0) / np.maximum(denominator, 1e-6)).astype(np.float32)


def safe_signed_ratio(numerator: np.ndarray, denominator: np.ndarray | float) -> np.ndarray:
    return (numerator / np.maximum(denominator, 1e-6)).astype(np.float32)


def wilder(values: np.ndarray, period: int) -> np.ndarray:
    alpha = np.float32(1.0 / period)
    out = np.empty(values.shape, dtype=np.float32)
    out[0] = values[0]
    for idx in range(1, len(values)):
        out[idx] = alpha * values[idx] + (1.0 - alpha) * out[idx - 1]
    return out


def rsi(close_values: np.ndarray, period: int) -> np.ndarray:
    delta = np.diff(close_values, prepend=close_values[0]).astype(np.float32)
    gains = np.maximum(delta, 0.0)
    losses = np.maximum(-delta, 0.0)
    avg_gain = wilder(gains, period)
    avg_loss = wilder(losses, period)
    rs = avg_gain / np.maximum(avg_loss, 1e-6)
    return (100.0 - (100.0 / (1.0 + rs))).astype(np.float32)


def true_range(high_values: np.ndarray, low_values: np.ndarray, close_values: np.ndarray) -> np.ndarray:
    prev_close = shift(close_values, 1, float(close_values[0]))
    return np.maximum.reduce(
        [
            high_values - low_values,
            np.abs(high_values - prev_close),
            np.abs(low_values - prev_close),
        ]
    ).astype(np.float32)


def efficiency_ratio(close_values: np.ndarray, window: int) -> np.ndarray:
    direct = np.abs(close_values - shift(close_values, window - 1, float(close_values[0])))
    path = rolling_sum(np.abs(np.diff(close_values, prepend=close_values[0])), window)
    return (direct / np.maximum(path, 1e-6)).astype(np.float32)


def directional_persistence(close_values: np.ndarray, window: int) -> np.ndarray:
    deltas = np.diff(close_values, prepend=close_values[0]).astype(np.float32)
    return rolling_mean(np.sign(deltas), window)


def session_features(
    time_real: np.ndarray,
    high_values: np.ndarray,
    low_values: np.ndarray,
    close_values: np.ndarray,
    target_points: float,
    point_size: float,
) -> tuple[np.ndarray, np.ndarray]:
    session_position = np.full(time_real.shape, np.nan, dtype=np.float32)
    session_range_to_target = np.full(time_real.shape, np.nan, dtype=np.float32)
    current_day = None
    running_high = np.float32(0.0)
    running_low = np.float32(0.0)
    for idx, timestamp in enumerate(time_real):
        day_id = int(timestamp // 86_400)
        if day_id != current_day:
            current_day = day_id
            running_high = high_values[idx]
            running_low = low_values[idx]
        else:
            running_high = max(running_high, high_values[idx])
            running_low = min(running_low, low_values[idx])
        session_range = max(float(running_high - running_low), 1e-6)
        session_position[idx] = (close_values[idx] - running_low) / session_range
        session_range_to_target[idx] = (session_range / point_size) / target_points
    return session_position, session_range_to_target


def cyclical_time_features(time_real: np.ndarray) -> tuple[np.ndarray, list[str]]:
    seconds_of_day = np.mod(time_real, 86_400)
    minute = np.floor_divide(np.mod(seconds_of_day, 3_600), 60)
    hour = np.floor_divide(seconds_of_day, 3_600)
    weekday = np.mod(np.floor_divide(time_real, 86_400) + 3, 7)

    minute_angle = 2.0 * np.pi * (minute / 60.0)
    hour_angle = 2.0 * np.pi * (hour / 24.0)
    weekday_angle = 2.0 * np.pi * (weekday / 7.0)

    features = np.column_stack(
        [
            np.sin(minute_angle),
            np.cos(minute_angle),
            np.sin(hour_angle),
            np.cos(hour_angle),
            np.sin(weekday_angle),
            np.cos(weekday_angle),
            ((hour >= 0) & (hour < 8)).astype(np.float32),
            ((hour >= 7) & (hour < 16)).astype(np.float32),
            ((hour >= 12) & (hour < 21)).astype(np.float32),
            ((hour >= 12) & (hour < 16)).astype(np.float32),
        ]
    ).astype(np.float32)
    names = [
        "minute_sin",
        "minute_cos",
        "hour_sin",
        "hour_cos",
        "weekday_sin",
        "weekday_cos",
        "asia_flag",
        "london_flag",
        "newyork_flag",
        "overlap_flag",
    ]
    return features, names


def gap_age_features(gap_before_seconds: np.ndarray, cooldown_bars: int, max_hold_bars: int) -> tuple[np.ndarray, np.ndarray]:
    bars_since_gap = np.zeros(len(gap_before_seconds), dtype=np.float32)
    post_gap_cooldown = np.zeros(len(gap_before_seconds), dtype=np.float32)
    age = 0
    cooldown = 0
    for idx, gap_value in enumerate(gap_before_seconds):
        if idx == 0 or gap_value > 0:
            age = 0
            cooldown = cooldown_bars
        else:
            age += 1
        if cooldown > 0:
            post_gap_cooldown[idx] = 1.0
            cooldown -= 1
        bars_since_gap[idx] = min(age / float(max_hold_bars), 1.0)
    return bars_since_gap, post_gap_cooldown


def process_segment(segment: dict[str, np.ndarray], config: TransformerConfig) -> dict[str, np.ndarray]:
    if config.market_observation_schema not in MARKET_OBSERVATION_SCHEMAS:
        raise ValueError(
            "Unsupported market_observation_schema: "
            f"{config.market_observation_schema!r}"
        )
    point = np.float32(config.point_size)
    stop_points = np.float32(config.stop_points)
    target_points = np.float32(config.target_points)

    open_values = segment["open"]
    high_values = segment["high"]
    low_values = segment["low"]
    close_values = segment["close"]
    tick_volume = segment["tick_volume"]
    spread = segment["spread"]
    time_real = segment["time_real"]
    gap_before_seconds = segment["gap_before_seconds"]

    bar_range = np.maximum(high_values - low_values, 1e-6)
    close_delta_points = (close_values - shift(close_values, 1, float(close_values[0]))) / point
    tr_points = true_range(high_values, low_values, close_values) / point
    atr14 = wilder(tr_points, 14)
    atr60 = wilder(tr_points, 60)
    ema20 = ema(close_values, 20)
    ema50 = ema(close_values, 50)
    ema200 = ema(close_values, 200)
    rsi14 = rsi(close_values, 14)
    rsi42 = rsi(close_values, 42)

    close_mean_20 = rolling_mean(close_values, 20)
    close_std_20 = rolling_std(close_values, 20)
    close_mean_60 = rolling_mean(close_values, 60)
    close_std_60 = rolling_std(close_values, 60)
    close_mean_240 = rolling_mean(close_values, 240)
    close_std_240 = rolling_std(close_values, 240)
    tick_mean_20 = rolling_mean(tick_volume, 20)
    tick_std_20 = rolling_std(tick_volume, 20)
    tick_mean_60 = rolling_mean(tick_volume, 60)
    tick_std_60 = rolling_std(tick_volume, 60)
    tick_mean_240 = rolling_mean(tick_volume, 240)
    tick_std_240 = rolling_std(tick_volume, 240)
    spread_mean_60 = rolling_mean(spread, 60)
    spread_std_60 = rolling_std(spread, 60)
    range_high_60 = rolling_max(high_values, 60)
    range_low_60 = rolling_min(low_values, 60)
    range_high_240 = rolling_max(high_values, 240)
    range_low_240 = rolling_min(low_values, 240)
    eff30 = efficiency_ratio(close_values, 30)
    eff120 = efficiency_ratio(close_values, 120)
    dir30 = directional_persistence(close_values, 30)
    dir120 = directional_persistence(close_values, 120)
    realized_vol_20 = rolling_std(close_delta_points, 20)
    realized_vol_60 = rolling_std(close_delta_points, 60)
    realized_vol_240 = rolling_std(close_delta_points, 240)
    realized_vol_20_clean = np.nan_to_num(realized_vol_20, nan=0.0, posinf=0.0, neginf=0.0)
    realized_vol_60_clean = np.nan_to_num(realized_vol_60, nan=0.0, posinf=0.0, neginf=0.0)
    realized_vol_240_clean = np.nan_to_num(realized_vol_240, nan=0.0, posinf=0.0, neginf=0.0)
    compression_ratio = realized_vol_20_clean / np.maximum(realized_vol_240_clean, 1e-6)
    atr14_ratio = atr14 / stop_points
    atr60_ratio = atr60 / target_points
    local_atr_anchor_raw = np.nan_to_num(rolling_mean(atr14, 1440), nan=0.0, posinf=0.0, neginf=0.0)
    local_vol_anchor_raw = np.nan_to_num(
        rolling_mean(realized_vol_240_clean, 1440),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    local_atr_anchor = np.where(local_atr_anchor_raw > 1e-6, local_atr_anchor_raw, atr14)
    local_vol_anchor = np.where(local_vol_anchor_raw > 1e-6, local_vol_anchor_raw, np.maximum(atr14, 1e-6))
    local_atr_anchor = np.maximum(local_atr_anchor, 1e-6)
    local_vol_anchor = np.maximum(local_vol_anchor, 1e-6)
    if config.stationary_risk_features:
        atr14_to_stop = positive_log1p_scale(safe_positive_ratio(atr14, local_atr_anchor), 0.25)
        atr60_to_target = positive_log1p_scale(safe_positive_ratio(atr60, local_atr_anchor), 0.25)
        realized_vol_20_to_stop = positive_log1p_scale(safe_positive_ratio(realized_vol_20_clean, local_vol_anchor), 0.25)
        realized_vol_60_to_stop = positive_log1p_scale(safe_positive_ratio(realized_vol_60_clean, local_vol_anchor), 0.25)
        realized_vol_240_to_stop = positive_log1p_scale(safe_positive_ratio(realized_vol_240_clean, local_vol_anchor), 0.25)
    else:
        if config.volatility_log_scale:
            atr14_to_stop = positive_log1p_scale(atr14_ratio, 0.05)
            atr60_to_target = positive_log1p_scale(atr60_ratio, 0.05)
        else:
            atr14_to_stop = atr14_ratio
            atr60_to_target = positive_log1p_scale(atr60_ratio, 0.05)
        realized_vol_20_to_stop = positive_log1p_scale(realized_vol_20 / stop_points, 0.10)
        realized_vol_60_to_stop = positive_log1p_scale(realized_vol_60 / stop_points, 0.10)
        realized_vol_240_to_stop = positive_log1p_scale(realized_vol_240 / stop_points, 0.10)
    atr14_vol_pct_240 = rolling_percentile_approx(atr14_ratio, 240)
    atr14_vol_pct_1440 = rolling_percentile_approx(atr14_ratio, 1440)
    realized_vol_240_pct_1440 = rolling_percentile_approx(realized_vol_240 / stop_points, 1440)

    body_fraction = (close_values - open_values) / bar_range
    upper_wick_fraction = (high_values - np.maximum(open_values, close_values)) / bar_range
    lower_wick_fraction = (np.minimum(open_values, close_values) - low_values) / bar_range
    close_location_value = 2.0 * ((close_values - low_values) / bar_range) - 1.0
    tick_z20 = (tick_volume - tick_mean_20) / np.maximum(tick_std_20, 1e-6)
    tick_z60 = (tick_volume - tick_mean_60) / np.maximum(tick_std_60, 1e-6)
    tick_z240 = (tick_volume - tick_mean_240) / np.maximum(tick_std_240, 1e-6)
    spread_z60 = (spread - spread_mean_60) / np.maximum(spread_std_60, 1e-6)
    price_to_ema20 = ((close_values - ema20) / point) / np.maximum(atr14, 1e-6)
    price_to_ema50 = ((close_values - ema50) / point) / np.maximum(atr14, 1e-6)
    price_to_ema200 = ((close_values - ema200) / point) / np.maximum(atr14, 1e-6)
    ema_gap_20_50 = ((ema20 - ema50) / point) / np.maximum(atr14, 1e-6)
    ema_gap_50_200 = ((ema50 - ema200) / point) / np.maximum(atr14, 1e-6)
    ema_slope_20 = ((ema20 - shift(ema20, 10, float(ema20[0]))) / point) / np.maximum(atr14, 1e-6)
    ema_slope_50 = ((ema50 - shift(ema50, 20, float(ema50[0]))) / point) / np.maximum(atr14, 1e-6)
    bollinger_bandwidth_20 = (4.0 * close_std_20 / np.maximum(close_mean_20, 1e-6)) * 100.0
    distance_denominator = np.maximum(atr60, 1e-6) if config.stationary_risk_features else target_points
    breakout_distance_high_60 = signed_log1p_scale(
        safe_signed_ratio((range_high_60 - close_values) / point, distance_denominator),
        0.25,
    )
    breakout_distance_low_60 = signed_log1p_scale(
        safe_signed_ratio((close_values - range_low_60) / point, distance_denominator),
        0.25,
    )
    breakout_distance_high_240 = signed_log1p_scale(
        safe_signed_ratio((range_high_240 - close_values) / point, distance_denominator),
        0.25,
    )
    breakout_distance_low_240 = signed_log1p_scale(
        safe_signed_ratio((close_values - range_low_240) / point, distance_denominator),
        0.25,
    )
    breakout_pressure_60 = (
        ((close_values - range_low_60) - (range_high_60 - close_values))
        / np.maximum(range_high_60 - range_low_60, 1e-6)
    )
    breakout_pressure_240 = (
        ((close_values - range_low_240) - (range_high_240 - close_values))
        / np.maximum(range_high_240 - range_low_240, 1e-6)
    )
    rejection_bull = lower_wick_fraction - upper_wick_fraction
    rejection_bear = upper_wick_fraction - lower_wick_fraction
    rejection_pressure_10 = rolling_mean(rejection_bull, 10)
    rejection_pressure_30 = rolling_mean(rejection_bull, 30)
    bearish_rejection_10 = rolling_mean(rejection_bear, 10)
    bearish_rejection_30 = rolling_mean(rejection_bear, 30)
    session_position, session_range_to_target_raw = session_features(
        time_real, high_values, low_values, close_values, float(target_points), float(point)
    )
    if config.stationary_risk_features:
        session_range_points = session_range_to_target_raw * float(target_points)
        session_range_to_target = positive_log1p_scale(
            safe_positive_ratio(session_range_points, np.maximum(atr60, 1e-6)),
            1.0,
        )
    else:
        session_range_to_target = session_range_to_target_raw
    zscore_60 = (close_values - close_mean_60) / np.maximum(close_std_60, 1e-6)
    zscore_240 = (close_values - close_mean_240) / np.maximum(close_std_240, 1e-6)
    bars_since_gap_to_48h, post_gap_cooldown = gap_age_features(
        gap_before_seconds,
        config.segment_cooldown_bars,
        config.max_hold_bars,
    )

    micro_tail_name = "spread_to_stop"
    micro_tail_values = spread / stop_points
    if config.market_observation_schema == MARKET_OBSERVATION_SCHEMA_RAW_MICRO_BREAKOUT240:
        micro_tail_name = MICRO_BREAKOUT240_HISTORY_FEATURE
        micro_tail_values = breakout_pressure_240
    elif config.market_observation_schema == MARKET_OBSERVATION_SCHEMA_RAW_MICRO_HTF_TREND:
        sma192 = rolling_mean(close_values, 192)
        sma576 = rolling_mean(close_values, 576)
        sma192_slope_atr = signed_log1p_scale(
            safe_signed_ratio((sma192 - sma576) / point, atr14),
            1.0,
        )
        micro_tail_name = MICRO_HTF_TREND_HISTORY_FEATURE
        micro_tail_values = sma192_slope_atr

    micro_names = [
        "close_return_to_stop",
        "range_to_atr",
        "body_fraction",
        "upper_wick_fraction",
        "lower_wick_fraction",
        "close_location_value",
        "tick_volume_z60",
        micro_tail_name,
    ]
    micro_columns = [
        signed_log1p_scale(
            safe_signed_ratio(close_delta_points, np.maximum(atr14, 1e-6))
            if config.stationary_risk_features
            else close_delta_points / stop_points,
            0.05,
        ),
        tr_points / np.maximum(atr14, 1e-6),
        body_fraction,
        upper_wick_fraction,
        lower_wick_fraction,
        close_location_value,
        tick_z60,
        micro_tail_values,
    ]
    if config.market_observation_schema == MARKET_OBSERVATION_SCHEMA_RAW_COMPACT:
        micro_names.pop()
        micro_columns.pop()
    micro_features = np.column_stack(micro_columns).astype(np.float32)

    indicator_names = [
        "atr14_to_stop",
        "atr60_to_target",
        "realized_vol_20_to_stop",
        "realized_vol_60_to_stop",
        "realized_vol_240_to_stop",
        "compression_ratio",
        "bollinger_bandwidth_20",
        "efficiency_ratio_30",
        "efficiency_ratio_120",
        "directional_persistence_30",
        "directional_persistence_120",
        "price_to_ema20",
        "price_to_ema50",
        "price_to_ema200",
        "ema_gap_20_50",
        "ema_gap_50_200",
        "ema_slope_20",
        "ema_slope_50",
        "rsi14_centered",
        "rsi42_centered",
        "breakout_distance_high_60",
        "breakout_distance_low_60",
        "breakout_distance_high_240",
        "breakout_distance_low_240",
        "breakout_pressure_60",
        "breakout_pressure_240",
        "rejection_pressure_10",
        "rejection_pressure_30",
        "bearish_rejection_10",
        "bearish_rejection_30",
        "session_position",
        "session_range_to_target",
        "tick_volume_z20",
        "tick_volume_z240",
        "spread_z60",
        "zscore_60",
        "zscore_240",
        "bars_since_gap_to_48h",
        "post_gap_cooldown",
    ]
    indicator_columns = [
        atr14_to_stop,
        atr60_to_target,
        realized_vol_20_to_stop,
        realized_vol_60_to_stop,
        realized_vol_240_to_stop,
        compression_ratio,
        bollinger_bandwidth_20,
        eff30,
        eff120,
        dir30,
        dir120,
        price_to_ema20,
        price_to_ema50,
        price_to_ema200,
        ema_gap_20_50,
        ema_gap_50_200,
        ema_slope_20,
        ema_slope_50,
        (rsi14 - 50.0) / 50.0,
        (rsi42 - 50.0) / 50.0,
        breakout_distance_high_60,
        breakout_distance_low_60,
        breakout_distance_high_240,
        breakout_distance_low_240,
        breakout_pressure_60,
        breakout_pressure_240,
        rejection_pressure_10,
        rejection_pressure_30,
        bearish_rejection_10,
        bearish_rejection_30,
        session_position,
        session_range_to_target,
        tick_z20,
        tick_z240,
        spread_z60,
        zscore_60,
        zscore_240,
        bars_since_gap_to_48h,
        post_gap_cooldown,
    ]
    if config.market_observation_schema == MARKET_OBSERVATION_SCHEMA_RAW_COMPACT:
        spread_indicator_index = indicator_names.index("spread_z60")
        indicator_names.pop(spread_indicator_index)
        indicator_columns.pop(spread_indicator_index)
    if config.volatility_percentile_features:
        indicator_names.extend(
            [
                "atr14_vol_percentile_240",
                "atr14_vol_percentile_1440",
                "realized_vol_240_percentile_1440",
            ]
        )
        indicator_columns.extend([atr14_vol_pct_240, atr14_vol_pct_1440, realized_vol_240_pct_1440])
    indicator_features = np.column_stack(
        indicator_columns
    ).astype(np.float32)

    bypass_names = [
        "atr14_to_stop",
        "atr60_to_target",
        "efficiency_ratio_120",
        "price_to_ema20",
        "price_to_ema50",
        "ema_gap_20_50",
        "ema_gap_50_200",
        "breakout_pressure_60",
        "rejection_pressure_30",
        "rsi14_centered",
        "session_position",
    ]
    if config.volatility_percentile_features:
        bypass_names.extend(["atr14_vol_percentile_1440", "realized_vol_240_percentile_1440"])
    indicator_index = {name: idx for idx, name in enumerate(indicator_names)}
    bypass_indices = [indicator_index[name] for name in bypass_names]
    bypass_features = indicator_features[:, bypass_indices]

    time_features, time_names = cyclical_time_features(time_real)

    return {
        "micro_features": np.nan_to_num(micro_features, nan=0.0, posinf=0.0, neginf=0.0),
        "indicator_features": np.nan_to_num(indicator_features, nan=0.0, posinf=0.0, neginf=0.0),
        "time_features": np.nan_to_num(time_features, nan=0.0, posinf=0.0, neginf=0.0),
        "bypass_features": np.nan_to_num(bypass_features, nan=0.0, posinf=0.0, neginf=0.0),
        "micro_feature_names": np.array(micro_names),
        "indicator_feature_names": np.array(indicator_names),
        "time_feature_names": np.array(time_names),
        "bypass_feature_names": np.array(bypass_names),
        "atr14_points": np.nan_to_num(atr14, nan=0.0),
        "close_delta_points": np.nan_to_num(close_delta_points, nan=0.0),
        "ema_gap_20_50": np.nan_to_num(ema_gap_20_50, nan=0.0),
        "rsi14_centered": np.nan_to_num((rsi14 - 50.0) / 50.0, nan=0.0),
        "breakout_pressure_60": np.nan_to_num(breakout_pressure_60, nan=0.0),
        "rejection_pressure_30": np.nan_to_num(rejection_pressure_30, nan=0.0),
        "session_position": np.nan_to_num(session_position, nan=0.0),
    }


def build_future_excursions(
    high_values: np.ndarray,
    low_values: np.ndarray,
    close_values: np.ndarray,
    point_size: float,
    horizon: int,
) -> dict[str, np.ndarray]:
    future_high = future_rolling_max(high_values, horizon)
    future_low = future_rolling_min(low_values, horizon)
    long_up = (future_high - close_values) / point_size
    long_down = (close_values - future_low) / point_size
    short_up = (close_values - future_low) / point_size
    short_down = (future_high - close_values) / point_size
    return {
        "long_up": np.nan_to_num(long_up, nan=0.0).astype(np.float32),
        "long_down": np.nan_to_num(long_down, nan=0.0).astype(np.float32),
        "short_up": np.nan_to_num(short_up, nan=0.0).astype(np.float32),
        "short_down": np.nan_to_num(short_down, nan=0.0).astype(np.float32),
    }


def build_future_close_return(
    close_values: np.ndarray,
    point_size: float,
    horizon: int,
) -> np.ndarray:
    if horizon <= 0:
        return np.zeros_like(close_values, dtype=np.float32)
    future_close = np.empty_like(close_values, dtype=np.float32)
    if horizon >= len(close_values):
        future_close[:] = close_values[-1]
    else:
        future_close[:-horizon] = close_values[horizon:]
        future_close[-horizon:] = close_values[-1]
    future_return = (future_close - close_values) / point_size
    return np.nan_to_num(future_return, nan=0.0).astype(np.float32)


def rolling_past_std(values: np.ndarray, window: int) -> np.ndarray:
    """Standard deviation over the past `window` bars (ex-ante, inclusive of current bar).

    Returns zeros for indices before the window fills up, and for degenerate
    (zero-variance) windows. Fully vectorized via cumulative sums.
    """
    values = np.asarray(values, dtype=np.float64)
    n = values.size
    if window <= 1 or n == 0:
        return np.zeros(n, dtype=np.float32)
    cs = np.concatenate(([0.0], np.cumsum(values)))
    cs2 = np.concatenate(([0.0], np.cumsum(values * values)))
    idx = np.arange(n)
    lo = np.clip(idx + 1 - window, 0, None)
    hi = idx + 1
    counts = hi - lo
    s = cs[hi] - cs[lo]
    s2 = cs2[hi] - cs2[lo]
    mean = s / counts
    var = np.maximum(s2 / counts - mean * mean, 0.0)
    out = np.sqrt(var).astype(np.float32)
    out[counts < window] = 0.0
    return out


def oracle_directional_target_per_horizon(
    close_values: np.ndarray,
    *,
    point_size: float,
    horizon: int,
    sigma_threshold: float,
) -> np.ndarray:
    """3-class directional oracle target normalized by ex-ante realized vol.

    Classes: 0 = short, 1 = neutral, 2 = long.

    Normalization uses per-bar realized sigma from the past `horizon` bars,
    scaled by sqrt(horizon) to match the spread of an h-bar drift under a
    random-walk null. Thresholding is symmetric in |z| units.
    """
    close_values = np.asarray(close_values, dtype=np.float32)
    n = close_values.size
    target = np.full(n, 1, dtype=np.int8)
    if horizon <= 0 or n == 0:
        return target
    future_return = build_future_close_return(close_values, point_size, horizon)
    bar_return = np.zeros(n, dtype=np.float64)
    if n > 1:
        bar_return[1:] = (close_values[1:].astype(np.float64) - close_values[:-1].astype(np.float64)) / max(
            float(point_size), 1e-9
        )
    per_bar_sigma = rolling_past_std(bar_return, horizon).astype(np.float64)
    scale = per_bar_sigma * np.sqrt(max(horizon, 1))
    vol_floor = max(float(point_size) * 1e-3, 1e-6)
    safe_scale = np.maximum(scale, vol_floor)
    z = future_return.astype(np.float64) / safe_scale
    # Undefined (pre-warmup) z stays neutral.
    invalid = per_bar_sigma <= 0.0
    target[np.asarray(z <= -sigma_threshold)] = 0
    target[np.asarray(z >= sigma_threshold)] = 2
    target[invalid] = 1
    return target.astype(np.int8)


def build_oracle_directional_targets(
    close_values: np.ndarray,
    *,
    point_size: float,
    fast_horizon: int,
    mid_horizon: int,
    slow_horizon: int,
    sigma_threshold: float,
) -> dict[str, np.ndarray]:
    return {
        "fast": oracle_directional_target_per_horizon(
            close_values, point_size=point_size, horizon=fast_horizon, sigma_threshold=sigma_threshold
        ),
        "mid": oracle_directional_target_per_horizon(
            close_values, point_size=point_size, horizon=mid_horizon, sigma_threshold=sigma_threshold
        ),
        "slow": oracle_directional_target_per_horizon(
            close_values, point_size=point_size, horizon=slow_horizon, sigma_threshold=sigma_threshold
        ),
    }


def oracle_edge_target_from_excursions(
    excursions: dict[str, np.ndarray],
    *,
    stop_points: float,
    target_points: float,
    adverse_weight: float,
    mfe_to_target: float,
    max_mae_to_stop: float,
    edge_margin: float,
    min_edge_score: float,
) -> np.ndarray:
    """3-class operational side-edge target from future MFE/MAE.

    Classes:
      0 = short_edge, 1 = no_edge, 2 = long_edge.

    This deliberately predicts whether a side had tradable excursion quality,
    not whether the future close ended higher/lower. A side needs enough
    favorable excursion, bounded adverse excursion, and a margin over the
    opposite side. That makes the oracle compatible with the 14pt SL / 32pt TP
    economics the policy actually trades.
    """
    stop_den = max(float(stop_points), 1e-6)
    target_den = max(float(target_points), 1e-6)
    long_mfe = np.asarray(excursions["long_up"], dtype=np.float32) / target_den
    long_mae = np.asarray(excursions["long_down"], dtype=np.float32) / stop_den
    short_mfe = np.asarray(excursions["short_up"], dtype=np.float32) / target_den
    short_mae = np.asarray(excursions["short_down"], dtype=np.float32) / stop_den

    long_score = long_mfe - float(adverse_weight) * long_mae
    short_score = short_mfe - float(adverse_weight) * short_mae
    long_candidate = (
        (long_mfe >= float(mfe_to_target))
        & (long_mae <= float(max_mae_to_stop))
        & (long_score >= float(min_edge_score))
    )
    short_candidate = (
        (short_mfe >= float(mfe_to_target))
        & (short_mae <= float(max_mae_to_stop))
        & (short_score >= float(min_edge_score))
    )

    target = np.full(long_score.shape, 1, dtype=np.int8)
    long_wins = long_candidate & ((long_score - short_score) >= float(edge_margin))
    short_wins = short_candidate & ((short_score - long_score) >= float(edge_margin))
    both = long_wins & short_wins
    target[short_wins & ~both] = 0
    target[long_wins & ~both] = 2
    target[both & (short_score > long_score)] = 0
    target[both & (long_score >= short_score)] = 2
    return target.astype(np.int8)


def build_oracle_edge_targets(
    excursions_fast: dict[str, np.ndarray],
    excursions_mid: dict[str, np.ndarray],
    excursions_slow: dict[str, np.ndarray],
    *,
    config: TransformerConfig,
) -> dict[str, np.ndarray]:
    common = {
        "stop_points": config.stop_points,
        "target_points": config.target_points,
        "adverse_weight": config.oracle_edge_adverse_weight,
    }
    return {
        "fast": oracle_edge_target_from_excursions(
            excursions_fast,
            **common,
            mfe_to_target=config.oracle_edge_fast_mfe_to_target,
            max_mae_to_stop=config.oracle_edge_fast_max_mae_to_stop,
            edge_margin=config.oracle_edge_fast_margin,
            min_edge_score=config.oracle_edge_fast_min_score,
        ),
        "mid": oracle_edge_target_from_excursions(
            excursions_mid,
            **common,
            mfe_to_target=config.oracle_edge_mid_mfe_to_target,
            max_mae_to_stop=config.oracle_edge_mid_max_mae_to_stop,
            edge_margin=config.oracle_edge_mid_margin,
            min_edge_score=config.oracle_edge_mid_min_score,
        ),
        "slow": oracle_edge_target_from_excursions(
            excursions_slow,
            **common,
            mfe_to_target=config.oracle_edge_slow_mfe_to_target,
            max_mae_to_stop=config.oracle_edge_slow_max_mae_to_stop,
            edge_margin=config.oracle_edge_slow_margin,
            min_edge_score=config.oracle_edge_slow_min_score,
        ),
    }


ORACLE_TF_INDICATOR_NAMES = (
    "ema20_gap",
    "ema50_gap",
    "atr14_rel",
    "rsi14_centered",
    "efficiency_ratio_60",
)


def load_raw_ohlcv_csv(path: Path) -> dict[str, np.ndarray]:
    """Load a plain MT5 OHLCV CSV (non-gapless).

    Expected header: time,open,high,low,close,tick_volume,spread,real_volume[,time_iso].
    The `time` column is taken as the ex-ante real timestamp in seconds (UTC).
    """
    raw = np.loadtxt(
        path,
        delimiter=",",
        skiprows=1,
        usecols=(0, 1, 2, 3, 4, 5, 6, 7),
        dtype=np.float64,
    )
    if raw.ndim == 1:
        raw = raw[None, :]
    return {
        "time_real": raw[:, 0].astype(np.int64),
        "open": raw[:, 1].astype(np.float32),
        "high": raw[:, 2].astype(np.float32),
        "low": raw[:, 3].astype(np.float32),
        "close": raw[:, 4].astype(np.float32),
        "tick_volume": raw[:, 5].astype(np.float32),
        "spread": raw[:, 6].astype(np.float32),
        "real_volume": raw[:, 7].astype(np.float32),
    }


def compute_oracle_tf_indicators(
    close_values: np.ndarray,
    high_values: np.ndarray,
    low_values: np.ndarray,
) -> np.ndarray:
    """Compact multi-timeframe indicator set tailored for the Oracle encoder.

    Five scalars per bar, all scale-free so they transport across timeframes:
    EMA20/close-1, EMA50/close-1, ATR14/close, RSI14 centered, efficiency_ratio_60.
    """
    close = close_values.astype(np.float32)
    high = high_values.astype(np.float32)
    low = low_values.astype(np.float32)
    safe_close = np.maximum(close, 1e-9)
    ema20 = ema(close, 20)
    ema50 = ema(close, 50)
    tr = true_range(high, low, close)
    atr14 = wilder(tr, 14)
    rsi14 = rsi(close, 14)
    eff_ratio = efficiency_ratio(close, 60)
    indicators = np.stack(
        [
            ema20 / safe_close - 1.0,
            ema50 / safe_close - 1.0,
            atr14 / safe_close,
            (rsi14 - 50.0) / 50.0,
            eff_ratio,
        ],
        axis=-1,
    ).astype(np.float32)
    return np.nan_to_num(indicators, nan=0.0, posinf=0.0, neginf=0.0)


def _expanding_past_std(values: np.ndarray) -> np.ndarray:
    """Expanding-window standard deviation using all past values up to i inclusive."""
    values = np.asarray(values, dtype=np.float64)
    n = values.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    cs = np.concatenate(([0.0], np.cumsum(values)))
    cs2 = np.concatenate(([0.0], np.cumsum(values * values)))
    counts = np.arange(1, n + 1, dtype=np.float64)
    s = cs[1:] - cs[0]
    s2 = cs2[1:] - cs2[0]
    mean = s / counts
    var = np.maximum(s2 / counts - mean * mean, 0.0)
    return np.sqrt(var)


def build_oracle_tf_context(
    m1_time_real: np.ndarray,
    tf_time_real: np.ndarray,
    tf_close: np.ndarray,
    tf_indicators: np.ndarray | None,
    lookback: int,
    clip_value: float,
    *,
    tf_bar_seconds: int,
    m1_decision_delay_seconds: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """For each M1 timestamp, build a lookback of z-scored log-returns from the
    target timeframe plus a snapshot of its indicators at the latest TF bar
    with time ≤ M1 time. The normalization uses only past data (expanding σ)
    so the features are ex-ante and safe to use at inference.
    """
    m1_time = np.asarray(m1_time_real, dtype=np.int64)
    tf_time = np.asarray(tf_time_real, dtype=np.int64)
    close = np.asarray(tf_close, dtype=np.float64)
    n_tf = close.size
    n_m1 = m1_time.size

    tf_log_returns = np.zeros(n_tf, dtype=np.float64)
    if n_tf > 1:
        tf_log_returns[1:] = np.log(np.maximum(close[1:], 1e-9)) - np.log(
            np.maximum(close[:-1], 1e-9)
        )

    sigma_expanding = np.maximum(_expanding_past_std(tf_log_returns), 1e-9)

    # For each M1 timestamp, select the latest TF bar that is closed by the
    # decision time. TF timestamps are bar opens; close/indicators are only
    # available once the TF bar has closed. The M1 decision happens after the M1
    # bar closes.
    tf_close_time = tf_time + int(tf_bar_seconds)
    decision_time = m1_time + int(m1_decision_delay_seconds)
    tf_idx_raw = np.searchsorted(tf_close_time, decision_time, side="right") - 1
    valid_ref = tf_idx_raw >= 0
    tf_idx = np.clip(tf_idx_raw, 0, n_tf - 1)

    offsets = np.arange(-lookback + 1, 1)[None, :]
    idx_matrix = tf_idx[:, None] + offsets
    valid_mask = (idx_matrix >= 0) & valid_ref[:, None]
    idx_clipped = np.clip(idx_matrix, 0, n_tf - 1)
    returns_raw = tf_log_returns[idx_clipped]
    sigma_at_ref = sigma_expanding[tf_idx][:, None]
    returns_z = (returns_raw / sigma_at_ref).astype(np.float32)
    returns_z = np.where(valid_mask, returns_z, 0.0).astype(np.float32)
    returns_z = np.clip(returns_z, -float(clip_value), float(clip_value))

    if tf_indicators is None or tf_indicators.size == 0:
        indicator_snapshot = np.zeros((n_m1, 0), dtype=np.float32)
    else:
        indicator_snapshot = tf_indicators[tf_idx].astype(np.float32)
        if not np.all(valid_ref):
            indicator_snapshot[~valid_ref] = 0.0

    return returns_z, indicator_snapshot


def build_oracle_multitf_contexts(
    m1_time_real: np.ndarray,
    m1_close: np.ndarray,
    m5_data: dict[str, np.ndarray],
    m15_data: dict[str, np.ndarray],
    *,
    fast_lookback: int,
    mid_lookback: int,
    slow_lookback: int,
    clip_value: float,
) -> dict[str, np.ndarray]:
    """Produce per-M1-bar oracle context vectors for each horizon.

    fast → M1 log-return lookback (no extra indicators; the M1 indicators
           already reach the actor via the main feature path).
    mid  → M5 log-return lookback + M5 indicator snapshot.
    slow → M15 log-return lookback + M15 indicator snapshot.
    """
    m1_returns, _ = build_oracle_tf_context(
        m1_time_real,
        m1_time_real,
        m1_close,
        None,
        lookback=fast_lookback,
        clip_value=clip_value,
        tf_bar_seconds=60,
    )
    m5_indicators = compute_oracle_tf_indicators(m5_data["close"], m5_data["high"], m5_data["low"])
    m5_returns, m5_ind_snap = build_oracle_tf_context(
        m1_time_real,
        m5_data["time_real"],
        m5_data["close"],
        m5_indicators,
        lookback=mid_lookback,
        clip_value=clip_value,
        tf_bar_seconds=300,
    )
    m15_indicators = compute_oracle_tf_indicators(m15_data["close"], m15_data["high"], m15_data["low"])
    m15_returns, m15_ind_snap = build_oracle_tf_context(
        m1_time_real,
        m15_data["time_real"],
        m15_data["close"],
        m15_indicators,
        lookback=slow_lookback,
        clip_value=clip_value,
        tf_bar_seconds=900,
    )
    fast_ctx = m1_returns
    mid_ctx = np.concatenate([m5_returns, m5_ind_snap], axis=-1).astype(np.float32)
    slow_ctx = np.concatenate([m15_returns, m15_ind_snap], axis=-1).astype(np.float32)
    return {"fast": fast_ctx, "mid": mid_ctx, "slow": slow_ctx}


def oracle_target_from_future_excursions(
    excursions_fast: dict[str, np.ndarray],
    excursions_mid: dict[str, np.ndarray],
    excursions_slow: dict[str, np.ndarray],
    *,
    stop_points: float,
    target_points: float,
    long_fast_weight: float,
    long_mid_weight: float,
    long_slow_weight: float,
    short_fast_weight: float,
    short_mid_weight: float,
    short_slow_weight: float,
    long_adverse_weight: float,
    short_adverse_weight: float,
    weak_threshold: float,
    strong_threshold: float,
) -> np.ndarray:
    long_den = max(float(long_fast_weight + long_mid_weight + long_slow_weight), 1e-6)
    short_den = max(float(short_fast_weight + short_mid_weight + short_slow_weight), 1e-6)
    long_up = (
        float(long_fast_weight) * (excursions_fast["long_up"] / max(target_points, 1e-6))
        + float(long_mid_weight) * (excursions_mid["long_up"] / max(target_points, 1e-6))
        + float(long_slow_weight) * (excursions_slow["long_up"] / max(target_points, 1e-6))
    ) / long_den
    long_down = (
        float(long_fast_weight) * (excursions_fast["long_down"] / max(stop_points, 1e-6))
        + float(long_mid_weight) * (excursions_mid["long_down"] / max(stop_points, 1e-6))
        + float(long_slow_weight) * (excursions_slow["long_down"] / max(stop_points, 1e-6))
    ) / long_den
    short_up = (
        float(short_fast_weight) * (excursions_fast["short_up"] / max(target_points, 1e-6))
        + float(short_mid_weight) * (excursions_mid["short_up"] / max(target_points, 1e-6))
        + float(short_slow_weight) * (excursions_slow["short_up"] / max(target_points, 1e-6))
    ) / short_den
    short_down = (
        float(short_fast_weight) * (excursions_fast["short_down"] / max(stop_points, 1e-6))
        + float(short_mid_weight) * (excursions_mid["short_down"] / max(stop_points, 1e-6))
        + float(short_slow_weight) * (excursions_slow["short_down"] / max(stop_points, 1e-6))
    ) / short_den
    long_strength = long_up - float(long_adverse_weight) * long_down
    short_strength = short_up - float(short_adverse_weight) * short_down
    score = long_strength - short_strength

    oracle_target = np.full(score.shape, 2, dtype=np.int8)
    oracle_target[score <= -weak_threshold] = 1
    oracle_target[score <= -strong_threshold] = 0
    oracle_target[score >= weak_threshold] = 3
    oracle_target[score >= strong_threshold] = 4
    return oracle_target


def oracle_and_quality(
    excursions_fast: dict[str, np.ndarray],
    excursions_mid: dict[str, np.ndarray],
    excursions_slow_or_stop: dict[str, np.ndarray] | float,
    config_or_target: TransformerConfig | float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(config_or_target, TransformerConfig):
        excursions_slow = excursions_slow_or_stop
        if not isinstance(excursions_slow, dict):
            raise TypeError("oracle_and_quality expected slow excursions dict when a TransformerConfig is provided.")
        config = config_or_target
    else:
        stop_points = float(excursions_slow_or_stop)
        target_points = float(config_or_target)
        config = TransformerConfig(
            input_path="",
            output_dir="",
            stop_points=stop_points,
            target_points=target_points,
        )
        excursions_slow = excursions_mid
    long_den = max(
        float(config.oracle_long_fast_weight + config.oracle_long_mid_weight + config.oracle_long_slow_weight),
        1e-6,
    )
    short_den = max(
        float(config.oracle_short_fast_weight + config.oracle_short_mid_weight + config.oracle_short_slow_weight),
        1e-6,
    )
    long_quality = (
        float(config.oracle_long_fast_weight) * (excursions_fast["long_up"] / max(config.target_points, 1e-6))
        + float(config.oracle_long_mid_weight) * (excursions_mid["long_up"] / max(config.target_points, 1e-6))
        + float(config.oracle_long_slow_weight) * (excursions_slow["long_up"] / max(config.target_points, 1e-6))
    ) / long_den
    long_quality -= float(config.oracle_long_adverse_weight) * (
        (
            float(config.oracle_long_fast_weight) * (excursions_fast["long_down"] / max(config.stop_points, 1e-6))
            + float(config.oracle_long_mid_weight) * (excursions_mid["long_down"] / max(config.stop_points, 1e-6))
            + float(config.oracle_long_slow_weight) * (excursions_slow["long_down"] / max(config.stop_points, 1e-6))
        )
        / long_den
    )
    short_quality = (
        float(config.oracle_short_fast_weight) * (excursions_fast["short_up"] / max(config.target_points, 1e-6))
        + float(config.oracle_short_mid_weight) * (excursions_mid["short_up"] / max(config.target_points, 1e-6))
        + float(config.oracle_short_slow_weight) * (excursions_slow["short_up"] / max(config.target_points, 1e-6))
    ) / short_den
    short_quality -= float(config.oracle_short_adverse_weight) * (
        (
            float(config.oracle_short_fast_weight) * (excursions_fast["short_down"] / max(config.stop_points, 1e-6))
            + float(config.oracle_short_mid_weight) * (excursions_mid["short_down"] / max(config.stop_points, 1e-6))
            + float(config.oracle_short_slow_weight) * (excursions_slow["short_down"] / max(config.stop_points, 1e-6))
        )
        / short_den
    )
    oracle_target = oracle_target_from_future_excursions(
        excursions_fast,
        excursions_mid,
        excursions_slow,
        stop_points=config.stop_points,
        target_points=config.target_points,
        long_fast_weight=config.oracle_long_fast_weight,
        long_mid_weight=config.oracle_long_mid_weight,
        long_slow_weight=config.oracle_long_slow_weight,
        short_fast_weight=config.oracle_short_fast_weight,
        short_mid_weight=config.oracle_short_mid_weight,
        short_slow_weight=config.oracle_short_slow_weight,
        long_adverse_weight=config.oracle_long_adverse_weight,
        short_adverse_weight=config.oracle_short_adverse_weight,
        weak_threshold=0.08,
        strong_threshold=0.22,
    )
    return oracle_target, long_quality.astype(np.float32), short_quality.astype(np.float32)


def entry_semantics(
    feature_block: dict[str, np.ndarray],
    long_quality: np.ndarray,
    short_quality: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    ind_names = feature_block["indicator_feature_names"].tolist()
    ind_idx = {name: idx for idx, name in enumerate(ind_names)}
    indicators = feature_block["indicator_features"]
    micro_names = feature_block["micro_feature_names"].tolist()
    micro_idx = {name: idx for idx, name in enumerate(micro_names)}
    micro = feature_block["micro_features"]

    def ind(name: str) -> np.ndarray:
        return indicators[:, ind_idx[name]]

    def mic(name: str) -> np.ndarray:
        return micro[:, micro_idx[name]]

    median_bandwidth = float(np.nanmedian(ind("bollinger_bandwidth_20")))

    trend_long = (
        (ind("ema_gap_20_50") > 0.20)
        & (ind("ema_gap_50_200") > 0.12)
        & (ind("ema_slope_20") > 0.02)
        & (ind("efficiency_ratio_120") > 0.16)
    )
    trend_short = (
        (ind("ema_gap_20_50") < -0.24)
        & (ind("ema_gap_50_200") < -0.16)
        & (ind("ema_slope_20") < -0.03)
        & (ind("efficiency_ratio_120") > 0.20)
    )
    breakout_long = (
        (ind("breakout_pressure_60") > 0.55)
        & (mic("close_location_value") > 0.30)
        & (mic("range_to_atr") > 0.80)
        & (long_quality > 0.20)
    )
    breakout_short = (
        (ind("breakout_pressure_60") < -0.75)
        & (mic("close_location_value") < -0.45)
        & (mic("range_to_atr") > 0.90)
        & (short_quality > 0.34)
    )
    pullback_long = (
        trend_long
        & (ind("price_to_ema20") < -0.10)
        & (ind("price_to_ema50") > -1.25)
        & (ind("rsi14_centered") < 0.10)
        & (long_quality > 0.12)
    )
    pullback_short = (
        trend_short
        & (ind("price_to_ema20") > 0.14)
        & (ind("price_to_ema50") < 1.10)
        & (ind("rsi14_centered") > -0.05)
        & (short_quality > 0.24)
    )
    continuation_long = trend_long & (ind("directional_persistence_30") > 0.16) & (long_quality > 0.10)
    continuation_short = trend_short & (ind("directional_persistence_30") < -0.22) & (short_quality > 0.22)
    reversal_long = (
        (ind("rejection_pressure_10") > 0.18)
        & (ind("session_position") < 0.25)
        & (ind("rsi14_centered") < -0.20)
        & (long_quality > 0.08)
    )
    reversal_short = (
        (ind("bearish_rejection_10") > 0.20)
        & (ind("session_position") > 0.82)
        & (ind("rsi14_centered") > 0.22)
        & (short_quality > 0.18)
    )
    range_long = (
        (ind("efficiency_ratio_120") < 0.12)
        & (ind("bollinger_bandwidth_20") < median_bandwidth)
        & (ind("session_position") < 0.30)
        & (long_quality > 0.05)
    )
    range_short = (
        (ind("efficiency_ratio_120") < 0.12)
        & (ind("bollinger_bandwidth_20") < median_bandwidth)
        & (ind("session_position") > 0.78)
        & (short_quality > 0.16)
    )

    long_labels = np.full(long_quality.shape, ENTRY_LABELS.index("no_edge"), dtype=np.int8)
    short_labels = np.full(short_quality.shape, ENTRY_LABELS.index("no_edge"), dtype=np.int8)
    long_labels[range_long] = ENTRY_LABELS.index("range_reversion")
    long_labels[reversal_long] = ENTRY_LABELS.index("reversal_rejection")
    short_labels[reversal_short] = ENTRY_LABELS.index("reversal_rejection")
    long_labels[continuation_long] = ENTRY_LABELS.index("continuation_momentum")
    long_labels[pullback_long] = ENTRY_LABELS.index("trend_pullback")
    long_labels[breakout_long] = ENTRY_LABELS.index("breakout_expansion")
    short_labels[breakout_short] = ENTRY_LABELS.index("breakout_expansion")
    return long_labels, short_labels


def management_semantics(
    feature_block: dict[str, np.ndarray],
    long_quality: np.ndarray,
    short_quality: np.ndarray,
    excursions_4h: dict[str, np.ndarray],
    excursions_48h: dict[str, np.ndarray],
    config: TransformerConfig,
) -> tuple[np.ndarray, np.ndarray]:
    ind_names = feature_block["indicator_feature_names"].tolist()
    ind_idx = {name: idx for idx, name in enumerate(ind_names)}
    indicators = feature_block["indicator_features"]

    def ind(name: str) -> np.ndarray:
        return indicators[:, ind_idx[name]]

    long_take_profit = (
        (ind("price_to_ema20") > 1.52)
        & (ind("rsi14_centered") > 0.44)
        & (ind("bearish_rejection_10") > 0.18)
        & (excursions_48h["long_up"] >= 1.02 * config.target_points)
        & (long_quality < 0.05)
    )
    short_take_profit = (
        (ind("price_to_ema20") < -1.15)
        & (ind("rsi14_centered") < -0.24)
        & (ind("rejection_pressure_10") > 0.12)
        & (excursions_4h["short_up"] >= 0.55 * config.target_points)
        & (short_quality < 0.22)
    )
    long_stop = (
        (ind("ema_gap_20_50") < -0.08)
        & (ind("directional_persistence_30") < -0.10)
        & (excursions_4h["long_down"] >= 0.68 * config.stop_points)
        & (long_quality < -0.02)
    )
    short_stop = (
        (ind("ema_gap_20_50") > 0.10)
        & (ind("directional_persistence_30") > 0.12)
        & (excursions_4h["short_down"] >= 0.80 * config.stop_points)
        & (short_quality < -0.05)
    )
    time_decay_long = (
        (ind("efficiency_ratio_30") < 0.07)
        & (ind("realized_vol_60_to_stop") < float(np.nanquantile(ind("realized_vol_60_to_stop"), 0.40)))
        & (np.abs(ind("price_to_ema20")) < 0.32)
    )
    time_decay_short = (
        (ind("efficiency_ratio_30") < 0.10)
        & (ind("realized_vol_60_to_stop") < float(np.nanmedian(ind("realized_vol_60_to_stop"))))
        & (np.abs(ind("price_to_ema20")) < 0.45)
    )
    regime_flip_long = (
        (ind("ema_gap_20_50") < -0.18)
        & (ind("ema_gap_50_200") < -0.08)
        & (ind("breakout_pressure_60") < -0.22)
    )
    regime_flip_short = (
        (ind("ema_gap_20_50") > 0.10)
        & (ind("ema_gap_50_200") > 0.04)
        & (ind("breakout_pressure_60") > 0.14)
    )
    risk_cut = (ind("atr14_to_stop") > 1.50) & (ind("post_gap_cooldown") > 0.0)

    long_labels = np.full(long_quality.shape, MANAGEMENT_LABELS.index("no_exit"), dtype=np.int8)
    short_labels = np.full(short_quality.shape, MANAGEMENT_LABELS.index("no_exit"), dtype=np.int8)
    long_labels[risk_cut] = MANAGEMENT_LABELS.index("risk_cut")
    short_labels[risk_cut] = MANAGEMENT_LABELS.index("risk_cut")
    long_labels[time_decay_long] = MANAGEMENT_LABELS.index("time_decay")
    short_labels[time_decay_short] = MANAGEMENT_LABELS.index("time_decay")
    long_labels[regime_flip_long] = MANAGEMENT_LABELS.index("regime_flip")
    short_labels[regime_flip_short] = MANAGEMENT_LABELS.index("regime_flip")
    long_labels[long_stop] = MANAGEMENT_LABELS.index("stop_out")
    short_labels[short_stop] = MANAGEMENT_LABELS.index("stop_out")
    long_labels[long_take_profit] = MANAGEMENT_LABELS.index("take_profit")
    short_labels[short_take_profit] = MANAGEMENT_LABELS.index("take_profit")
    return long_labels, short_labels


def valid_mask_for_segment(length: int, config: TransformerConfig) -> np.ndarray:
    mask = np.zeros(length, dtype=np.int8)
    start = min(config.warmup_bars, length)
    end = max(start, length - config.max_hold_bars)
    if end > start:
        mask[start:end] = 1
    return mask


def align_split_ranges(total_rows: int, ranges: list[tuple[int, int]], train_ratio: float, val_ratio: float) -> dict[str, list[int]]:
    ends = np.array([end for _, end in ranges], dtype=np.int64)
    train_target = int(total_rows * train_ratio)
    val_target = int(total_rows * (train_ratio + val_ratio))

    train_candidates = ends[ends <= train_target]
    train_end = int(train_candidates[-1]) if len(train_candidates) else int(ends[0])
    val_candidates = ends[ends <= val_target]
    val_candidates = val_candidates[val_candidates >= train_end]
    val_end = int(val_candidates[-1]) if len(val_candidates) else int(ends[-1])
    return {
        "train": [0, train_end],
        "val": [train_end, val_end],
        "test": [val_end, total_rows],
    }


def stats_for_group(features: np.ndarray, mask: np.ndarray) -> dict[str, list[float]]:
    data = features[mask]
    if len(data) == 0:
        data = features
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    clip_low = np.percentile(data, 0.1, axis=0)
    clip_high = np.percentile(data, 99.9, axis=0)
    clip_span = np.maximum(clip_high - clip_low, 1e-6)
    clip_pad = np.maximum(clip_span * 0.05, 1e-3)
    clip_low = clip_low - clip_pad
    clip_high = clip_high + clip_pad
    return {
        "mean": mean.astype(float).tolist(),
        "std": std.astype(float).tolist(),
        "clip_low": clip_low.astype(float).tolist(),
        "clip_high": clip_high.astype(float).tolist(),
    }


def build_bundle(
    raw_bundle: dict[str, np.ndarray],
    config: TransformerConfig,
    *,
    include_future_targets: bool = True,
    oracle_m5_data: dict[str, np.ndarray] | None = None,
    oracle_m15_data: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    features = process_segment(raw_bundle, config)
    n_rows = len(raw_bundle["time"])
    if include_future_targets:
        excursions_fast = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"], config.point_size, config.oracle_fast_horizon
        )
        excursions_mid = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"], config.point_size, config.oracle_mid_horizon
        )
        excursions_slow = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"], config.point_size, config.oracle_slow_horizon
        )
        excursions_4h = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"], config.point_size, config.min_hold_bars
        )
        excursions_48h = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"], config.point_size, config.max_hold_bars
        )
        _, long_quality, short_quality = oracle_and_quality(
            excursions_fast,
            excursions_mid,
            excursions_slow,
            config,
        )
        oracle_targets = build_oracle_edge_targets(
            excursions_fast,
            excursions_mid,
            excursions_slow,
            config=config,
        )
    else:
        no_edge = ORACLE_LABELS.index("no_edge")
        oracle_targets = {
            "fast": np.full(n_rows, no_edge, dtype=np.int8),
            "mid": np.full(n_rows, no_edge, dtype=np.int8),
            "slow": np.full(n_rows, no_edge, dtype=np.int8),
        }
        long_quality = np.zeros(n_rows, dtype=np.float32)
        short_quality = np.zeros(n_rows, dtype=np.float32)
    m5_data = oracle_m5_data if oracle_m5_data is not None else load_raw_ohlcv_csv(Path(config.oracle_m5_input_path))
    m15_data = (
        oracle_m15_data if oracle_m15_data is not None else load_raw_ohlcv_csv(Path(config.oracle_m15_input_path))
    )
    oracle_contexts = build_oracle_multitf_contexts(
        raw_bundle["time_real"],
        raw_bundle["close"],
        m5_data,
        m15_data,
        fast_lookback=config.oracle_fast_lookback,
        mid_lookback=config.oracle_mid_lookback,
        slow_lookback=config.oracle_slow_lookback,
        clip_value=config.oracle_context_clip,
    )
    if include_future_targets:
        entry_long, entry_short = entry_semantics(features, long_quality, short_quality)
        management_long, management_short = management_semantics(
            features, long_quality, short_quality, excursions_4h, excursions_48h, config
        )
    else:
        entry_long = np.full(n_rows, ENTRY_LABELS.index("no_edge"), dtype=np.int8)
        entry_short = np.full(n_rows, ENTRY_LABELS.index("no_edge"), dtype=np.int8)
        management_long = np.full(n_rows, MANAGEMENT_LABELS.index("no_exit"), dtype=np.int8)
        management_short = np.full(n_rows, MANAGEMENT_LABELS.index("no_exit"), dtype=np.int8)
    segment_start_mask = np.zeros(n_rows, dtype=np.int8)
    segment_start_mask[0] = 1
    segment_start_mask[1:] = (np.diff(raw_bundle["segment_id"]) != 0).astype(np.int8)
    valid_mask = np.zeros(n_rows, dtype=np.int8)
    start = min(config.warmup_bars, len(valid_mask))
    end = max(start, len(valid_mask) - config.max_hold_bars) if include_future_targets else len(valid_mask)
    if end > start:
        valid_mask[start:end] = 1

    bundle = {
        "time": raw_bundle["time"],
        "time_real": raw_bundle["time_real"],
        "open": raw_bundle["open"],
        "high": raw_bundle["high"],
        "low": raw_bundle["low"],
        "close": raw_bundle["close"],
        "tick_volume": raw_bundle["tick_volume"],
        "spread": raw_bundle["spread"],
        "real_volume": raw_bundle["real_volume"],
        "segment_id": raw_bundle["segment_id"],
        "gap_before_seconds": raw_bundle["gap_before_seconds"],
        "micro_features": features["micro_features"].astype(np.float32),
        "indicator_features": features["indicator_features"].astype(np.float32),
        "time_features": features["time_features"].astype(np.float32),
        "bypass_features": features["bypass_features"].astype(np.float32),
        "atr14_points": features["atr14_points"].astype(np.float32),
        "oracle_target_fast": oracle_targets["fast"].astype(np.int8),
        "oracle_target_mid": oracle_targets["mid"].astype(np.int8),
        "oracle_target_slow": oracle_targets["slow"].astype(np.int8),
        "oracle_context_fast": oracle_contexts["fast"].astype(np.float32),
        "oracle_context_mid": oracle_contexts["mid"].astype(np.float32),
        "oracle_context_slow": oracle_contexts["slow"].astype(np.float32),
        "entry_semantic_long": entry_long.astype(np.int8),
        "entry_semantic_short": entry_short.astype(np.int8),
        "management_semantic_long": management_long.astype(np.int8),
        "management_semantic_short": management_short.astype(np.int8),
        "long_quality": long_quality.astype(np.float32),
        "short_quality": short_quality.astype(np.float32),
        "valid_mask": valid_mask,
        "segment_start_mask": segment_start_mask,
    }
    bundle.update(
        {
            "micro_feature_names": features["micro_feature_names"],
            "indicator_feature_names": features["indicator_feature_names"],
            "time_feature_names": features["time_feature_names"],
            "bypass_feature_names": features["bypass_feature_names"],
        }
    )
    return bundle


def write_outputs(bundle: dict[str, np.ndarray], config: TransformerConfig) -> dict[str, object]:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    slices = segment_ranges(bundle["segment_id"])
    split_ranges = align_split_ranges(len(bundle["time"]), slices, config.train_ratio, config.val_ratio)

    bundle_path = output_dir / "dataset_bundle.npz"
    np.savez_compressed(
        bundle_path,
        time=bundle["time"],
        time_real=bundle["time_real"],
        open=bundle["open"],
        high=bundle["high"],
        low=bundle["low"],
        close=bundle["close"],
        tick_volume=bundle["tick_volume"],
        spread=bundle["spread"],
        real_volume=bundle["real_volume"],
        segment_id=bundle["segment_id"],
        gap_before_seconds=bundle["gap_before_seconds"],
        micro_features=bundle["micro_features"],
        indicator_features=bundle["indicator_features"],
        time_features=bundle["time_features"],
        bypass_features=bundle["bypass_features"],
        atr14_points=bundle["atr14_points"],
        oracle_target_fast=bundle["oracle_target_fast"],
        oracle_target_mid=bundle["oracle_target_mid"],
        oracle_target_slow=bundle["oracle_target_slow"],
        oracle_context_fast=bundle["oracle_context_fast"],
        oracle_context_mid=bundle["oracle_context_mid"],
        oracle_context_slow=bundle["oracle_context_slow"],
        entry_semantic_long=bundle["entry_semantic_long"],
        entry_semantic_short=bundle["entry_semantic_short"],
        management_semantic_long=bundle["management_semantic_long"],
        management_semantic_short=bundle["management_semantic_short"],
        long_quality=bundle["long_quality"],
        short_quality=bundle["short_quality"],
        valid_mask=bundle["valid_mask"],
        segment_start_mask=bundle["segment_start_mask"],
    )

    train_mask = np.zeros(len(bundle["time"]), dtype=bool)
    train_mask[split_ranges["train"][0] : split_ranges["train"][1]] = True
    train_mask &= bundle["valid_mask"].astype(bool)
    market_time_start = int(config.micro_window * bundle["micro_features"].shape[1] + bundle["indicator_features"].shape[1])
    market_time_indices = list(range(market_time_start, market_time_start + int(bundle["time_features"].shape[1])))
    normalization_passthrough_indices = {}
    if config.time_features_passthrough_normalizer:
        normalization_passthrough_indices["market_features"] = market_time_indices
    observation_schema_payload = {
        "name": str(config.market_observation_schema),
        "version": 1,
        "micro_window": int(config.micro_window),
        "feature_names": {
            "micro_features": bundle["micro_feature_names"].tolist(),
            "indicator_features": bundle["indicator_feature_names"].tolist(),
            "time_features": bundle["time_feature_names"].tolist(),
            "bypass_features": bundle["bypass_feature_names"].tolist(),
        },
        "shapes": {
            "micro_features": int(bundle["micro_features"].shape[1]),
            "indicator_features": int(bundle["indicator_features"].shape[1]),
            "time_features": int(bundle["time_features"].shape[1]),
            "bypass_features": int(bundle["bypass_features"].shape[1]),
        },
    }
    observation_schema_hash = hashlib.sha256(
        json.dumps(
            observation_schema_payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    observation_schema_payload["hash_sha256"] = observation_schema_hash
    metadata = {
        "schema_version": 1,
        "observation_schema": observation_schema_payload,
        "config": asdict(config),
        "labels": {
            "entry_semantic": ENTRY_LABELS,
            "management_semantic": MANAGEMENT_LABELS,
            "oracle": ORACLE_LABELS,
        },
        "shapes": {
            "rows": int(len(bundle["time"])),
            "micro_features": int(bundle["micro_features"].shape[1]),
            "indicator_features": int(bundle["indicator_features"].shape[1]),
            "time_features": int(bundle["time_features"].shape[1]),
            "bypass_features": int(bundle["bypass_features"].shape[1]),
        },
        "feature_names": {
            "micro_features": bundle["micro_feature_names"].tolist(),
            "indicator_features": bundle["indicator_feature_names"].tolist(),
            "time_features": bundle["time_feature_names"].tolist(),
            "bypass_features": bundle["bypass_feature_names"].tolist(),
        },
        "split_ranges": split_ranges,
        "stats": {
            "micro_features": stats_for_group(bundle["micro_features"], train_mask),
            "indicator_features": stats_for_group(bundle["indicator_features"], train_mask),
            "time_features": stats_for_group(bundle["time_features"], train_mask),
            "bypass_features": stats_for_group(bundle["bypass_features"], train_mask),
        },
        "notes": {
            "time_is_gapless": True,
            "time_real_keeps_session_context": True,
            "features_and_targets_follow_compacted_time": True,
            "segment_boundaries_are_preserved_for_runtime_control": True,
            "micro_window_runtime": config.micro_window,
            "market_observation_schema": str(config.market_observation_schema),
            "market_observation_schema_hash": observation_schema_hash,
            "bypass_feature_count": 11,
            "position_state_is_added_inside_revival_env": True,
            "oracle_sigma_threshold_legacy": float(config.oracle_sigma_threshold),
            "oracle_target_type": "side_edge_excursion_v1",
            "oracle_target_classes": list(ORACLE_LABELS),
            "oracle_horizons": {
                "fast": int(config.oracle_fast_horizon),
                "mid": int(config.oracle_mid_horizon),
                "slow": int(config.oracle_slow_horizon),
            },
            # Run20 schema clarity: fast/mid/slow are *target horizons* in M1
            # bars. The context fed to each head is multi-timeframe (M1 / M5 /
            # M15). This block makes the distinction explicit so downstream
            # readers do not confuse "fast head" with a pure M1 head.
            "oracle_schema_version": "mtf_context_m1_edge_targets_v2",
            "oracle_target_source_timeframe": "M1",
            "oracle_target_unit": "M1_bars",
            "oracle_target_economics": {
                "stop_points": float(config.stop_points),
                "target_points": float(config.target_points),
                "adverse_weight": float(config.oracle_edge_adverse_weight),
            },
            "oracle_edge_thresholds": {
                "fast": {
                    "mfe_to_target": float(config.oracle_edge_fast_mfe_to_target),
                    "max_mae_to_stop": float(config.oracle_edge_fast_max_mae_to_stop),
                    "edge_margin": float(config.oracle_edge_fast_margin),
                    "min_edge_score": float(config.oracle_edge_fast_min_score),
                },
                "mid": {
                    "mfe_to_target": float(config.oracle_edge_mid_mfe_to_target),
                    "max_mae_to_stop": float(config.oracle_edge_mid_max_mae_to_stop),
                    "edge_margin": float(config.oracle_edge_mid_margin),
                    "min_edge_score": float(config.oracle_edge_mid_min_score),
                },
                "slow": {
                    "mfe_to_target": float(config.oracle_edge_slow_mfe_to_target),
                    "max_mae_to_stop": float(config.oracle_edge_slow_max_mae_to_stop),
                    "edge_margin": float(config.oracle_edge_slow_margin),
                    "min_edge_score": float(config.oracle_edge_slow_min_score),
                },
            },
            "oracle_target_horizons": {
                "fast": {
                    "bars": int(config.oracle_fast_horizon),
                    "minutes": int(config.oracle_fast_horizon),
                },
                "mid": {
                    "bars": int(config.oracle_mid_horizon),
                    "minutes": int(config.oracle_mid_horizon),
                },
                "slow": {
                    "bars": int(config.oracle_slow_horizon),
                    "minutes": int(config.oracle_slow_horizon),
                },
            },
            "oracle_context_timeframes": {
                "fast": "M1",
                "mid": "M5",
                "slow": "M15",
            },
            "oracle_context_description": {
                "fast": "M1 log-return lookback",
                "mid": "M5 log-return lookback + M5 indicators",
                "slow": "M15 log-return lookback + M15 indicators",
            },
            "oracle_target_description": (
                "Operational side-edge class from future M1 favorable and adverse "
                "excursions over the same horizon: short_edge/no_edge/long_edge. "
                "Targets are tied to the configured SL/TP economics, not close-to-close direction."
            ),
            "oracle_target_fields": {
                "fast": "oracle_target_fast",
                "mid": "oracle_target_mid",
                "slow": "oracle_target_slow",
            },
            "oracle_context_fields": {
                "fast": "oracle_context_fast",
                "mid": "oracle_context_mid",
                "slow": "oracle_context_slow",
            },
            "oracle_context_dims": {
                "fast": int(bundle["oracle_context_fast"].shape[1]),
                "mid": int(bundle["oracle_context_mid"].shape[1]),
                "slow": int(bundle["oracle_context_slow"].shape[1]),
            },
            "oracle_context_lookbacks": {
                "fast": int(config.oracle_fast_lookback),
                "mid": int(config.oracle_mid_lookback),
                "slow": int(config.oracle_slow_lookback),
            },
            "oracle_context_clip": float(config.oracle_context_clip),
            "oracle_context_indicator_names": list(ORACLE_TF_INDICATOR_NAMES),
            "oracle_context_inputs": {
                "m5_input": str(config.oracle_m5_input_path),
                "m15_input": str(config.oracle_m15_input_path),
            },
            "oracle_quality_long_weights": {
                "fast": float(config.oracle_long_fast_weight),
                "mid": float(config.oracle_long_mid_weight),
                "slow": float(config.oracle_long_slow_weight),
            },
            "oracle_quality_short_weights": {
                "fast": float(config.oracle_short_fast_weight),
                "mid": float(config.oracle_short_mid_weight),
                "slow": float(config.oracle_short_slow_weight),
            },
            "oracle_quality_adverse_weights": {
                "long": float(config.oracle_long_adverse_weight),
                "short": float(config.oracle_short_adverse_weight),
            },
            "normalization_passthrough_indices": normalization_passthrough_indices,
            "normalization_passthrough_reason": (
                "Run82 keeps bounded cyclical/session time features outside EMA normalization "
                "when configured, while leaving them inside the shared market tensor."
            ),
            "volatility_feature_mode": {
                "log_scaled_ratios": bool(config.volatility_log_scale),
                "percentile_proxy_features": bool(config.volatility_percentile_features),
                "percentile_proxy": "2*sigmoid(1.702*rolling_z)-1",
                "stationary_risk_features": bool(config.stationary_risk_features),
                "stationary_risk_description": (
                    "When enabled, fixed SL/TP denominators are replaced by local ATR/vol "
                    "anchors for close_return_to_stop, atr*_to_*, realized_vol_*_to_stop, "
                    "breakout_distance_*, and session_range_to_target. Names and shapes are "
                    "kept stable; values become local-regime ratios to avoid live OOD clip saturation."
                ),
            },
        },
    }
    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "bundle_path": str(bundle_path),
        "metadata_path": str(metadata_path),
        "rows": int(len(bundle["time"])),
        "segments": int(len(slices)),
        "valid_rows": int(bundle["valid_mask"].sum()),
        "micro_features": int(bundle["micro_features"].shape[1]),
        "indicator_features": int(bundle["indicator_features"].shape[1]),
        "time_features": int(bundle["time_features"].shape[1]),
        "bypass_features": int(bundle["bypass_features"].shape[1]),
        "oracle_distribution": {
            "fast": np.bincount(bundle["oracle_target_fast"], minlength=len(ORACLE_LABELS)).astype(int).tolist(),
            "mid": np.bincount(bundle["oracle_target_mid"], minlength=len(ORACLE_LABELS)).astype(int).tolist(),
            "slow": np.bincount(bundle["oracle_target_slow"], minlength=len(ORACLE_LABELS)).astype(int).tolist(),
        },
    }


def main() -> int:
    args = parse_args()
    config = TransformerConfig(
        input_path=args.input,
        output_dir=args.output_dir,
        point_size=args.point_size,
        stop_points=args.stop_points,
        target_points=args.target_points,
        min_hold_bars=args.min_hold_bars,
        max_hold_bars=args.max_hold_bars,
        micro_window=args.micro_window,
        warmup_bars=args.warmup_bars,
        segment_cooldown_bars=args.segment_cooldown_bars,
        max_rows=args.max_rows,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        oracle_fast_horizon=args.oracle_fast_horizon,
        oracle_mid_horizon=args.oracle_mid_horizon,
        oracle_slow_horizon=args.oracle_slow_horizon,
        oracle_long_fast_weight=args.oracle_long_fast_weight,
        oracle_long_mid_weight=args.oracle_long_mid_weight,
        oracle_long_slow_weight=args.oracle_long_slow_weight,
        oracle_short_fast_weight=args.oracle_short_fast_weight,
        oracle_short_mid_weight=args.oracle_short_mid_weight,
        oracle_short_slow_weight=args.oracle_short_slow_weight,
        oracle_long_adverse_weight=args.oracle_long_adverse_weight,
        oracle_short_adverse_weight=args.oracle_short_adverse_weight,
        oracle_sigma_threshold=args.oracle_sigma_threshold,
        oracle_edge_adverse_weight=args.oracle_edge_adverse_weight,
        oracle_edge_fast_mfe_to_target=args.oracle_edge_fast_mfe_to_target,
        oracle_edge_mid_mfe_to_target=args.oracle_edge_mid_mfe_to_target,
        oracle_edge_slow_mfe_to_target=args.oracle_edge_slow_mfe_to_target,
        oracle_edge_fast_max_mae_to_stop=args.oracle_edge_fast_max_mae_to_stop,
        oracle_edge_mid_max_mae_to_stop=args.oracle_edge_mid_max_mae_to_stop,
        oracle_edge_slow_max_mae_to_stop=args.oracle_edge_slow_max_mae_to_stop,
        oracle_edge_fast_margin=args.oracle_edge_fast_margin,
        oracle_edge_mid_margin=args.oracle_edge_mid_margin,
        oracle_edge_slow_margin=args.oracle_edge_slow_margin,
        oracle_edge_fast_min_score=args.oracle_edge_fast_min_score,
        oracle_edge_mid_min_score=args.oracle_edge_mid_min_score,
        oracle_edge_slow_min_score=args.oracle_edge_slow_min_score,
        oracle_m5_input_path=args.oracle_m5_input,
        oracle_m15_input_path=args.oracle_m15_input,
        oracle_fast_lookback=args.oracle_fast_lookback,
        oracle_mid_lookback=args.oracle_mid_lookback,
        oracle_slow_lookback=args.oracle_slow_lookback,
        oracle_context_clip=args.oracle_context_clip,
        volatility_log_scale=bool(args.volatility_log_scale),
        volatility_percentile_features=bool(args.volatility_percentile_features),
        time_features_passthrough_normalizer=bool(args.time_features_passthrough_normalizer),
        stationary_risk_features=bool(args.stationary_risk_features),
        market_observation_schema=str(args.market_observation_schema),
    )
    raw_bundle = load_gapless_csv(Path(config.input_path), config.max_rows)
    bundle = build_bundle(raw_bundle, config)
    summary = write_outputs(bundle, config)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
