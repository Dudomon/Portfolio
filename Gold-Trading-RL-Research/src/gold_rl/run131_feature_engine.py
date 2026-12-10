"""Versioned Run131 feature math; the deployed transformer is never modified."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

VERSION = "run131_stable_variance_excess_gap_v1"


def rolling_std(values, window):
    """Population std, with float64 centered moments and legacy warmup NaNs."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or window < 1:
        raise ValueError("Expected one-dimensional values and positive window")
    out = np.full(x.shape, np.nan, dtype=np.float32)
    if len(x) < window:
        return out
    # Center before squaring. Prefix sums remain float64 until the final result.
    finite = np.isfinite(x)
    center = x[np.flatnonzero(finite)[0]] if finite.any() else 0.0
    shifted = np.where(finite, x - center, 0.0)
    sums = np.r_[0.0, np.cumsum(shifted, dtype=np.float64)]
    squares = np.r_[0.0, np.cumsum(shifted * shifted, dtype=np.float64)]
    counts = np.r_[0, np.cumsum(finite, dtype=np.int64)]
    mean = (sums[window:] - sums[:-window]) / window
    variance = (squares[window:] - squares[:-window]) / window - mean * mean
    result = np.sqrt(np.maximum(variance, 0.0))
    result[counts[window:] - counts[:-window] != window] = np.nan
    out[window-1:] = result.astype(np.float32)
    return out


def engine():
    """Load the same implementation in a private namespace, not a global patch."""
    name = "_run131_transformer"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("transformer.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        module.rolling_std = rolling_std
    return sys.modules[name]


def raw_bundle(table, *, legacy=False):
    from gold_rl.extracted_helpers import FIELDS
    table = np.asarray(table)
    stamps = table[:, 0].astype(np.int64)
    if len(stamps) < 2 or np.any(np.diff(stamps) <= 0) or np.any(stamps % 300):
        raise ValueError("Invalid broker-raw M5 grid")
    result = {name: table[:, col].astype(np.float32) for col, name in enumerate(FIELDS)}
    elapsed = np.r_[0, np.diff(stamps)]
    result.update(time_real=stamps, time=stamps[0] + np.arange(len(stamps), dtype=np.int64)*300,
                  segment_id=np.cumsum(elapsed > 300, dtype=np.int32),
                  gap_before_seconds=np.maximum(elapsed - (0 if legacy else 300), 0).astype(np.int32))
    return result


def aggregate_m15(raw):
    """Only complete, exactly aligned triplets; never fill an absent M5 bar."""
    stamps = raw["time_real"]
    starts = np.flatnonzero(stamps % 900 == 0)
    starts = starts[starts + 2 < len(stamps)]
    starts = starts[(stamps[starts+1] == stamps[starts]+300) & (stamps[starts+2] == stamps[starts]+600)]
    return {"time_real": stamps[starts], "open": raw["open"][starts],
            "high": np.maximum.reduce([raw["high"][starts+i] for i in range(3)]),
            "low": np.minimum.reduce([raw["low"][starts+i] for i in range(3)]),
            "close": raw["close"][starts+2],
            "tick_volume": sum(raw["tick_volume"][starts+i] for i in range(3))}
