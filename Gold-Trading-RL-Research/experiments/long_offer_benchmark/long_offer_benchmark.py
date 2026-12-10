"""Sealed, family-wise controlled benchmark of causal LONG entry offers on GOLD M5.

Question: does ANY predeclared causal long-only entry rule beat matched random buys year by
year under the deployed 16/42 bracket? No neural policy, PPO, MT5, torch or GPU. Outcomes are
computed only by --mode run; rows after the Run132 TRAIN boundary (LATER windows, already
consumed) are read only after the DEV verdict is written to disk.
"""
from __future__ import annotations

import argparse
import calendar as _calendar
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parent
STUDY = "long_offer_benchmark_20261114"
OUT = ROOT / "analysis" / STUDY
PLAN = ROOT / "run_versions" / f"{STUDY}.json"
RESULTS_PLAN = ROOT / "run_versions" / "long_offer_benchmark_results_20261114.json"
RESULTS_DOC = ROOT / "docs" / "long_offer_benchmark_results_20261114.md"
BUNDLE = "data/holdout_20261113/long/dataset_bundle.npz"
OWN = ["long_offer_benchmark.py", "tests/test_long_offer_benchmark.py",
       "docs/long_offer_benchmark_20261114.md"]
REF_DEV = "analysis/run137_teacher_probe_20261031/A_ledger.json"
REF_LATER = ["analysis/teacher_continuous13w_probe_20261113/teacher_13w/ledger.json",
             "analysis/holdout_eval_20261113/long/teacher/ledger.json"]
CONFIRM = "RUN_LONG_OFFER_BENCHMARK_20261114"

DEV_END = 846718                       # exclusive Run132 TRAIN boundary
DEV_LAST_DAY, DEV_NEXT_DAY = (2026, 5, 29), (2026, 6, 1)
LATER_WINDOWS = [((2026, 6, 1), (2026, 8, 29)), ((2026, 9, 7), (2026, 11, 7))]
YEARS = list(range(2014, 2027))
BAR = 300
HORIZON = 288
COST = 0.20
FIXED_STOP, FIXED_TARGET = 16.0, 42.0
ATR_STOP, ATR_TARGET = 3.5, 9.1875
THIN_BARS = 12
MIN_SIGNALS_PER_YEAR = 30
MIN_YEARS = 11
MIN_ACTIVITY = 50
STD_ZERO_TOL = 1e-12                   # R units; std at or below is "zero" (float noise)
PLACEBO_DRAWS, PLACEBO_SEED, PLACEBO_MARGIN = 1000, 20261114, 2016
BOOTSTRAP_DRAWS, BOOTSTRAP_SEED = 10000, 20261115
TF_SECONDS = {"M5": BAR, "H1": 3600, "H4": 14400, "D1": 86400}
GRID_FAMILIES = ("F1", "F2", "F3", "F4", "F5")
GATES = [
    "G1_years: at least 11 eligible years (>= 30 signals) and excess_y > 0 in at least 10 of "
    "them (FIXED)",
    "G2_size: S >= +0.05 R (FIXED)",
    "G3_familywise: studentised max-T placebo p <= 0.05 (FIXED). T = mean(excess_y) / "
    "(std(excess_y, ddof=1) / sqrt(k)) over the rule's k eligible years; T undefined if k < 11 "
    "or std == 0 (std <= 1e-12 R, float noise). Family = gate-candidate rules whose OBSERVED "
    "(unrotated) signals give mean signals per eligible year >= 50 and >= 11 eligible years, decided once from counts only "
    "and recorded in the results; rules outside the family get p_fw = None and fail G3. Draw = "
    "circular shift of every family rule's signal array by the SAME offset, uniform in [2016, "
    "n_eligible_bars - 2016] positions of the eligible DEV bar sequence; 1000 draws, fixed seed; "
    "in each draw T of every family rule is recomputed on the rotated positions (k < 11 eligible "
    "years or zero std in the draw contributes -inf); maxima[t] = max over family rules of T; "
    "p_fw = (1 + #draws with maxima >= T_observed) / (1 + draws)",
    "G4_activity: mean signals per eligible year >= 50",
    "G5_atr_agrees: S in ATR geometry > 0",
    "G6_neighbour (families F1..F5 only): at least one other rule of the same family has S > 0 "
    "and excess_y > 0 in >= 8 years (FIXED)"]
VERDICTS = ["OFFER_BEATS_RANDOM", "NO_OFFER_BEATS_RANDOM"]


# ---------------------------------------------------------------- io helpers (only writers)
def sha256_file(path, mode="binary"):
    path = Path(path)
    if mode == "lf_text":
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False,
                      ensure_ascii=True)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def allowed_target(path):
    path = Path(path).resolve()
    if path in {PLAN.resolve(), RESULTS_PLAN.resolve(), RESULTS_DOC.resolve()}:
        return path
    try:
        path.relative_to(OUT.resolve())
    except ValueError:
        raise RuntimeError(f"Write outside the declared outputs refused: {path}") from None
    return path


def write_json_new(path, value):
    path = allowed_target(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, indent=2, allow_nan=False, ensure_ascii=True) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(data)


def write_text_new(path, text):
    path = allowed_target(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def write_npz_new(path, **arrays):
    path = allowed_target(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        np.savez_compressed(handle, **arrays)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_columns(path, names):
    """Decompress only the requested members of the bundle."""
    with zipfile.ZipFile(path) as archive:
        result = {}
        for name in names:
            with archive.open(name + ".npy") as handle:
                result[name] = np.lib.format.read_array(handle, allow_pickle=False)
    return result


def epoch(day):
    return _calendar.timegm((*day, 0, 0, 0))


def iso(stamp):
    return time.strftime("%Y-%m-%d %H:%M", time.gmtime(int(stamp)))


# ---------------------------------------------------------------- calendar helpers
def years_of(stamps):
    return np.asarray(stamps, dtype=np.int64).astype("datetime64[s]").astype(
        "datetime64[Y]").astype(np.int64) + 1970


def hours_of(stamps):
    return (np.asarray(stamps, dtype=np.int64) % 86400) // 3600


# ---------------------------------------------------------------- outcome engine
def eligible_bars(valid, atr, start, end, horizon=HORIZON):
    """Signal bars i in [start, end) whose entry i+1 and horizon i+horizon stay in the split."""
    last = int(end) - 1 - int(horizon)
    if last < start:
        return np.zeros(0, dtype=np.int64)
    idx = np.arange(int(start), last + 1, dtype=np.int64)
    valid = np.asarray(valid).astype(bool)
    atr = np.asarray(atr, dtype=np.float64)
    keep = valid[idx] & valid[idx + 1] & np.isfinite(atr[idx]) & (atr[idx] > 0)
    return idx[keep]


def first_touch(idx, open_, high, low, close, stop, target, horizon=HORIZON, cost=COST):
    """Long entry at open[i+1]; first touch over bars i+1..i+horizon; stop first on ties;
    otherwise exit at close[i+horizon]. Returns R = (pnl_points - cost) / stop."""
    idx = np.asarray(idx, dtype=np.int64)
    stop = np.broadcast_to(np.asarray(stop, dtype=np.float64), idx.shape).copy()
    target = np.broadcast_to(np.asarray(target, dtype=np.float64), idx.shape).copy()
    high, low = np.asarray(high, dtype=np.float64), np.asarray(low, dtype=np.float64)
    entry = np.asarray(open_, dtype=np.float64)[idx + 1]
    stop_level, target_level = entry - stop, entry + target
    pnl = np.full(idx.shape, np.nan)
    pending = np.arange(len(idx))
    for k in range(1, int(horizon) + 1):
        if not len(pending):
            break
        j = idx[pending] + k
        hit_stop = low[j] <= stop_level[pending]
        hit_target = high[j] >= target_level[pending]
        pnl[pending[hit_stop]] = -stop[pending[hit_stop]]
        only_target = hit_target & ~hit_stop
        pnl[pending[only_target]] = target[pending[only_target]]
        pending = pending[~(hit_stop | hit_target)]
    if len(pending):
        pnl[pending] = np.asarray(close, dtype=np.float64)[idx[pending] + int(horizon)] - entry[pending]
    return (pnl - cost) / stop


def outcome_table(idx, prices):
    atr = np.asarray(prices["atr14_points"], dtype=np.float64)[idx]
    args = (prices["open"], prices["high"], prices["low"], prices["close"])
    return {"R_fixed": first_touch(idx, *args, FIXED_STOP, FIXED_TARGET),
            "R_atr": first_touch(idx, *args, ATR_STOP * atr, ATR_TARGET * atr)}


# ---------------------------------------------------------------- causal building blocks
def edge(cond):
    cond = np.asarray(cond, dtype=bool)
    prev = np.concatenate(([False], cond[:-1]))
    return cond & ~prev


def thin(signal, gap=THIN_BARS):
    positions = np.flatnonzero(signal)
    keep, last = [], -10 ** 12
    for p in positions:
        if p - last >= gap:
            keep.append(p)
            last = p
    out = np.zeros(len(signal), dtype=bool)
    out[np.asarray(keep, dtype=np.int64)] = True
    return out


def finalize(cond):
    return thin(edge(cond))


def ema(values, n):
    """Standard EMA (alpha=2/(n+1)) seeded on the first value; nan before n observations."""
    values = np.asarray(values, dtype=np.float64)
    out = np.full(len(values), np.nan)
    if not len(values):
        return out
    alpha, level = 2.0 / (n + 1.0), float(values[0])
    for k in range(len(values)):
        level = level + alpha * (values[k] - level) if k else level
        out[k] = level
    out[: n - 1] = np.nan
    return out


def previous_max(values, n, chunk=50000):
    """max(values[i-n : i]) for each i (strictly previous n), nan for i < n."""
    values = np.asarray(values, dtype=np.float64)
    out = np.full(len(values), np.nan)
    if len(values) <= n:
        return out
    view = np.lib.stride_tricks.sliding_window_view(values, n)     # view[k] = values[k:k+n]
    rows = np.arange(n, len(values))
    for a in range(0, len(rows), chunk):
        part = rows[a:a + chunk]
        out[part] = view[part - n].max(axis=1)
    return out


def rolling_mean_std(values, n, chunk=50000):
    """Mean and population std of values[i-n+1 .. i], nan for i < n-1."""
    values = np.asarray(values, dtype=np.float64)
    mean, std = np.full(len(values), np.nan), np.full(len(values), np.nan)
    if len(values) < n:
        return mean, std
    view = np.lib.stride_tricks.sliding_window_view(values, n)
    rows = np.arange(n - 1, len(values))
    for a in range(0, len(rows), chunk):
        part = rows[a:a + chunk]
        window = view[part - n + 1]
        mean[part], std[part] = window.mean(axis=1), window.std(axis=1)
    return mean, std


def htf(prices, tf):
    """Buckets by floor(time_real/TF) (broker raw). completed[i] = number of buckets complete at
    the close of bar i: all earlier buckets, plus bar i's own bucket only if bar i closes at or
    after the bucket end by the clock. Bucket aggregates use only the bucket's own bars."""
    seconds = TF_SECONDS[tf]
    stamps = np.asarray(prices["time_real"], dtype=np.int64)
    key = stamps // seconds
    starts = np.flatnonzero(np.concatenate(([True], key[1:] != key[:-1])))
    bucket = np.cumsum(np.concatenate(([True], key[1:] != key[:-1]))) - 1
    complete_own = stamps + BAR >= (key + 1) * seconds
    high = np.asarray(prices["high"], dtype=np.float64)
    low = np.asarray(prices["low"], dtype=np.float64)
    close = np.asarray(prices["close"], dtype=np.float64)
    ends = np.concatenate((starts[1:], [len(stamps)])) - 1
    return {"completed": bucket + complete_own.astype(np.int64),
            "open": np.asarray(prices["open"], dtype=np.float64)[starts],
            "high": np.maximum.reduceat(high, starts), "low": np.minimum.reduceat(low, starts),
            "close": close[ends]}


def at_last_completed(series, completed):
    """series[c(i)-1] at each bar i, nan when no bucket is complete or series is nan there."""
    k = np.asarray(completed, dtype=np.int64) - 1
    out = np.full(len(k), np.nan)
    ok = k >= 0
    out[ok] = np.asarray(series, dtype=np.float64)[k[ok]]
    return out


def bucket_rolling_max(values, n):
    """max(values[k-n+1..k]) on the bucket series, nan for k < n-1."""
    values = np.asarray(values, dtype=np.float64)
    out = np.full(len(values), np.nan)
    if len(values) >= n:
        out[n - 1:] = np.lib.stride_tricks.sliding_window_view(values, n).max(axis=1)
    return out


# ---------------------------------------------------------------- rule list (predeclared)
def rule_list():
    rules = []
    for tf, n in [("M5", 48), ("M5", 144), ("M5", 288), ("H1", 24), ("H1", 72), ("H4", 10),
                  ("H4", 20), ("H4", 55), ("D1", 5), ("D1", 10), ("D1", 20)]:
        rules.append({"id": f"F1_{tf}_N{n}", "family": "F1", "tf": tf, "n": n})
    for tf, fast, slow in [("H1", 20, 50), ("H1", 50, 200), ("H4", 20, 50), ("H4", 50, 200)]:
        for k in (3, 12):
            rules.append({"id": f"F2_{tf}_E{fast}_{slow}_K{k}", "family": "F2", "tf": tf,
                          "fast": fast, "slow": slow, "k": k})
    for n in (12, 48, 144, 288):
        for q in (1.0, 2.0):
            rules.append({"id": f"F3_N{n}_Q{q:.1f}", "family": "F3", "n": n, "q": q})
    for n in (48, 240):
        for k in (2.0, 2.5):
            for flt in ("RAW", "H4UP"):
                rules.append({"id": f"F4_N{n}_K{k:.1f}_{flt}", "family": "F4", "n": n, "k": k,
                              "filter": flt})
    for hh, mm in ((10, 0), (16, 30)):
        for length in (30, 60):
            for window in (120, 240):
                rules.append({"id": f"F5_S{hh:02d}{mm:02d}_R{length}_W{window}", "family": "F5",
                              "start_seconds": hh * 3600 + mm * 60, "range_minutes": length,
                              "window_minutes": window})
    for name in ("LOW", "MID", "HIGH"):
        rules.append({"id": f"F6_{name}", "family": "F6", "state": name})
    for hh in range(24):
        rules.append({"id": f"F7_H{hh:02d}", "family": "F7", "hour": hh})
    for name in ("UP", "DOWN", "RISE3", "FALL3"):
        rules.append({"id": f"F8_{name}", "family": "F8", "state": name})
    return rules


# ---------------------------------------------------------------- signals
class Context:
    """Lazily cached causal series over one price prefix."""

    def __init__(self, prices):
        self.p = {k: np.asarray(v) for k, v in prices.items()}
        self.close = np.asarray(prices["close"], dtype=np.float64)
        self.high = np.asarray(prices["high"], dtype=np.float64)
        self.atr = np.asarray(prices["atr14_points"], dtype=np.float64)
        self.stamps = np.asarray(prices["time_real"], dtype=np.int64)
        self.valid = np.asarray(prices["valid_mask"]).astype(bool)
        self.cache = {}

    def get(self, key, build):
        if key not in self.cache:
            self.cache[key] = build()
        return self.cache[key]

    def htf(self, tf):
        return self.get(("htf", tf), lambda: htf(self.p, tf))

    def htf_trend(self, tf, fast, slow):
        def build():
            b = self.htf(tf)
            f = at_last_completed(ema(b["close"], fast), b["completed"])
            s = at_last_completed(ema(b["close"], slow), b["completed"])
            return np.where(np.isfinite(f) & np.isfinite(s), f > s, False)
        return self.get(("trend", tf, fast, slow), build)


def condition(rule, ctx):
    """Raw (pre-edge, pre-thinning) boolean condition of one rule; value at bar i uses bars <= i."""
    fam, close, n_bars = rule["family"], ctx.close, len(ctx.close)
    if fam == "F1":
        if rule["tf"] == "M5":
            level = ctx.get(("pmax", rule["n"]), lambda: previous_max(ctx.high, rule["n"]))
        else:
            b = ctx.htf(rule["tf"])
            level = at_last_completed(bucket_rolling_max(b["high"], rule["n"]), b["completed"])
        return np.where(np.isfinite(level), close > level, False)
    if fam == "F2":
        e20 = ctx.get(("ema_m5", 20), lambda: ema(close, 20))
        below = np.isfinite(e20) & (close < e20)
        pos = np.arange(n_bars)
        run = pos - np.maximum.accumulate(np.where(~below, pos, -1))
        prev_run = np.concatenate(([0], run[:-1]))
        cross = np.isfinite(e20) & (close > e20) & (prev_run >= rule["k"])
        return cross & ctx.htf_trend(rule["tf"], rule["fast"], rule["slow"])
    if fam == "F3":
        n = rule["n"]
        move = np.full(n_bars, np.nan)
        move[n:] = close[n:] - close[:-n]
        threshold = rule["q"] * ctx.atr * math.sqrt(n / 14.0)
        return np.where(np.isfinite(move), move > threshold, False)
    if fam == "F4":
        mean, std = ctx.get(("mstd", rule["n"]), lambda: rolling_mean_std(close, rule["n"]))
        band = mean - rule["k"] * std
        defined = np.isfinite(band)
        below = defined & (close < band)
        above = defined & (close > band)
        crosses = np.flatnonzero(edge(below))
        ups = np.flatnonzero(above)
        out = np.zeros(n_bars, dtype=bool)
        if len(crosses) and len(ups):
            nxt = np.searchsorted(ups, crosses, side="right")
            ok = nxt < len(ups)
            reclaim = ups[nxt[ok]]
            reclaim = reclaim[reclaim - crosses[ok] <= 48]
            out[reclaim] = True
        if rule["filter"] == "H4UP":
            out &= ctx.htf_trend("H4", 50, 200)
        return out
    if fam == "F5":
        tod, day = ctx.stamps % 86400, ctx.stamps // 86400
        s0, r0, w0 = rule["start_seconds"], rule["range_minutes"] * 60, rule["window_minutes"] * 60
        d0 = int(day[0]) if n_bars else 0
        slot = day - d0
        in_range = (tod >= s0) & (tod < s0 + r0)
        days = int(slot.max()) + 1 if n_bars else 0
        top = np.full(days, -np.inf)
        np.maximum.at(top, slot[in_range], ctx.high[in_range])
        count = np.bincount(slot[in_range], minlength=days)
        full = count == r0 // BAR
        in_window = (tod >= s0 + r0) & (tod < s0 + r0 + w0)
        cond = in_window & full[slot] & (close > top[slot])
        out = np.zeros(n_bars, dtype=bool)
        hits = np.flatnonzero(cond)
        if len(hits):
            _, first = np.unique(slot[hits], return_index=True)
            out[hits[first]] = True
        return out
    if fam == "F6":
        level = ctx.get(("pmax", 48), lambda: previous_max(ctx.high, 48))
        brk = np.where(np.isfinite(level), close > level, False)
        ratio = ctx.get(("atr_ratio",), lambda: atr_ratio(ctx.atr, brk))
        if rule["state"] == "LOW":
            state = ratio < 0.7
        elif rule["state"] == "MID":
            state = (ratio >= 0.7) & (ratio <= 1.3)
        else:
            state = ratio > 1.3
        return brk & np.where(np.isfinite(ratio), state, False)
    if fam == "F7":
        return (ctx.stamps % 86400) == rule["hour"] * 3600
    if fam == "F8":
        day = ctx.stamps // 86400
        out = np.zeros(n_bars, dtype=bool)
        candidates = np.flatnonzero(ctx.valid)
        if not len(candidates):
            return out
        _, first = np.unique(day[candidates], return_index=True)
        bars = candidates[first]
        b = ctx.htf("D1")
        k = b["completed"][bars] - 1
        c, o = b["close"], b["open"]
        if rule["state"] in ("UP", "DOWN"):
            ok = k >= 0
            kk = k[ok]
            hit = c[kk] > o[kk] if rule["state"] == "UP" else c[kk] < o[kk]
        else:
            ok = k >= 2
            kk = k[ok]
            if rule["state"] == "RISE3":
                hit = (c[kk - 2] < c[kk - 1]) & (c[kk - 1] < c[kk])
            else:
                hit = (c[kk - 2] > c[kk - 1]) & (c[kk - 1] > c[kk])
        out[bars[ok][hit]] = True
        return out
    raise ValueError(f"Unknown family {fam}")


def atr_ratio(atr, where, lookback=5760, chunk=500):
    """atr[i]/median(atr[i-lookback : i]) computed only where needed; nan elsewhere."""
    atr = np.asarray(atr, dtype=np.float64)
    out = np.full(len(atr), np.nan)
    rows = np.flatnonzero(np.asarray(where, dtype=bool))
    rows = rows[rows >= lookback]
    if not len(rows):
        return out
    view = np.lib.stride_tricks.sliding_window_view(atr, lookback)   # view[k] = atr[k:k+L]
    for a in range(0, len(rows), chunk):
        part = rows[a:a + chunk]
        median = np.median(view[part - lookback], axis=1)
        out[part] = np.where(median > 0, atr[part] / np.where(median > 0, median, 1.0), np.nan)
    return out


def signals(rules, prices):
    ctx = Context(prices)
    return {rule["id"]: finalize(condition(rule, ctx)) for rule in rules}


# ---------------------------------------------------------------- matched control
def terciles(atr, groups):
    """Tercile 0/1/2 of atr within each group (cut points: 1/3 and 2/3 quantiles of the group;
    atr <= q1 -> 0, q1 < atr <= q2 -> 1, atr > q2 -> 2)."""
    atr, groups = np.asarray(atr, dtype=np.float64), np.asarray(groups)
    out = np.zeros(len(atr), dtype=np.int64)
    for g in np.unique(groups):
        m = groups == g
        q = np.quantile(atr[m], [1 / 3, 2 / 3])
        out[m] = np.searchsorted(q, atr[m], side="left")
    return out


def cell_excess(R, cell):
    """d = R - mean R of the bar's cell (the matched random-buy expectation)."""
    R, cell = np.asarray(R, dtype=np.float64), np.asarray(cell, dtype=np.int64)
    sums = np.bincount(cell, weights=R)
    counts = np.bincount(cell)
    base = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    return R - base[cell]


def control_arrays(stamps_e, atr_e, R_fixed, R_atr, by_year=True):
    """Per eligible bar: year index, hour cell and ATR-only cell excess for both geometries."""
    year = years_of(stamps_e) if by_year else np.zeros(len(stamps_e), dtype=np.int64)
    terc = terciles(atr_e, year)
    hour = hours_of(stamps_e)
    year_code = year - year.min() if len(year) else year
    cell_h = (year_code * 24 + hour) * 3 + terc
    cell_t = year_code * 3 + terc
    return {"year": year, "terc": terc, "hour": hour,
            "d_fixed_h": cell_excess(R_fixed, cell_h), "d_fixed_t": cell_excess(R_fixed, cell_t),
            "d_atr_h": cell_excess(R_atr, cell_h), "d_atr_t": cell_excess(R_atr, cell_t)}


def yearly(positions, d, year, years=YEARS):
    rows = {}
    for y in years:
        m = year[positions] == y
        n = int(m.sum())
        rows[y] = (n, float(d[positions[m]].mean()) if n else None)
    return rows


def t_stat(values, min_years=MIN_YEARS):
    """mean / (std ddof=1 / sqrt(k)); None if k < min_years or std <= STD_ZERO_TOL."""
    values = np.asarray(values, dtype=np.float64)
    k = len(values)
    if k < min_years:
        return None
    mean = values.sum() / k
    sd = math.sqrt(((values - mean) ** 2).sum() / (k - 1))
    if not sd > STD_ZERO_TOL:
        return None
    return float(mean / (sd / math.sqrt(k)))


def rule_stats(positions, ctrl, R_fixed, R_atr, hour_cells=True, years=YEARS,
               min_signals=MIN_SIGNALS_PER_YEAR):
    tag = "h" if hour_cells else "t"
    fixed = yearly(positions, ctrl[f"d_fixed_{tag}"], ctrl["year"], years)
    atr = yearly(positions, ctrl[f"d_atr_{tag}"], ctrl["year"], years)
    eligible = [y for y in years if fixed[y][0] >= min_signals]
    ex_f = [fixed[y][1] for y in eligible]
    ex_a = [atr[y][1] for y in eligible]
    return {"n": int(len(positions)),
            "mean_R_fixed": float(R_fixed[positions].mean()) if len(positions) else None,
            "mean_R_atr": float(R_atr[positions].mean()) if len(positions) else None,
            "by_year": {str(y): {"n": fixed[y][0], "excess_fixed": fixed[y][1],
                                 "excess_atr": atr[y][1]} for y in years},
            "eligible_years": len(eligible), "eligible_year_list": eligible,
            "years_positive": int(sum(x > 0 for x in ex_f)),
            "S_fixed": float(np.mean(ex_f)) if eligible else None,
            "S_atr": float(np.mean(ex_a)) if eligible else None,
            "signals_per_eligible_year": (float(np.mean([fixed[y][0] for y in eligible]))
                                          if eligible else 0.0),
            "T_fixed": t_stat(ex_f),
            "excess_fixed_eligible": ex_f}


def in_family(stats_row):
    """G3 family membership from observed signal counts only (no outcome enters)."""
    return bool(stats_row["eligible_years"] >= MIN_YEARS
                and stats_row["signals_per_eligible_year"] >= MIN_ACTIVITY)


def bootstrap_ci(values, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return None
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    return [float(np.quantile(means, .025)), float(np.quantile(means, .975))]


# ---------------------------------------------------------------- family-wise placebo
def placebo_offsets(n_eligible, draws=PLACEBO_DRAWS, seed=PLACEBO_SEED, margin=PLACEBO_MARGIN):
    if n_eligible - margin < margin:
        raise RuntimeError("Eligible sequence too short for the placebo margin")
    return np.random.default_rng(seed).integers(margin, n_eligible - margin + 1, size=draws)


def rotate(positions, offset, n_eligible):
    return (np.asarray(positions, dtype=np.int64) + int(offset)) % int(n_eligible)


def placebo_max(rule_positions, hour_cells, ctrl, offsets, years=YEARS,
                min_signals=MIN_SIGNALS_PER_YEAR, min_years=MIN_YEARS):
    """Per draw: max over the given (family) rules of T_fixed after one common rotation."""
    n_e = len(ctrl["year"])
    listed = np.asarray(years)
    year_code = np.searchsorted(listed, ctrl["year"])
    year_code[~np.isin(ctrl["year"], listed)] = len(years)       # unlisted year: own column
    ny = len(years) + 1
    ids = list(rule_positions)
    if not ids:
        return np.full(len(offsets), -np.inf)
    P = np.concatenate([np.asarray(rule_positions[r], dtype=np.int64) for r in ids])
    rid = np.concatenate([np.full(len(rule_positions[r]), k, dtype=np.int64)
                          for k, r in enumerate(ids)])
    use_t = np.concatenate([np.full(len(rule_positions[r]), not hour_cells[r]) for r in ids])
    maxima = np.full(len(offsets), -np.inf)
    for t, o in enumerate(offsets):
        Q = rotate(P, o, n_e)
        w = np.where(use_t, ctrl["d_fixed_t"][Q], ctrl["d_fixed_h"][Q])
        key = rid * ny + year_code[Q]
        sums = np.bincount(key, weights=w, minlength=len(ids) * ny).reshape(len(ids), ny)
        counts = np.bincount(key, minlength=len(ids) * ny).reshape(len(ids), ny)
        sums, counts = sums[:, :-1], counts[:, :-1]
        ok = counts >= min_signals
        ex = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
        k = ok.sum(axis=1)
        mean = (ex * ok).sum(axis=1) / np.maximum(k, 1)
        var = (((ex - mean[:, None]) ** 2) * ok).sum(axis=1) / np.maximum(k - 1, 1)
        sd = np.sqrt(var)
        good = (k >= min_years) & (sd > STD_ZERO_TOL)
        T = np.full(len(ids), -np.inf)
        T[good] = mean[good] / (sd[good] / np.sqrt(k[good]))
        maxima[t] = T.max()
    return maxima


def familywise_p(observed, maxima):
    if observed is None or not np.isfinite(observed):
        return None
    maxima = np.asarray(maxima, dtype=np.float64)
    return float((1 + int((maxima >= observed).sum())) / (1 + len(maxima)))


# ---------------------------------------------------------------- gates
def gates_for(rule, stats, family_stats):
    s = stats[rule["id"]]
    S, Sa, p = s["S_fixed"], s["S_atr"], s.get("p_fw")
    g = {"G1_years": bool(s["eligible_years"] >= 11 and s["years_positive"] >= 10),
         "G2_size": bool(S is not None and S >= 0.05),
         "G3_familywise": bool(p is not None and p <= 0.05),
         "G4_activity": bool(s["signals_per_eligible_year"] >= 50),
         "G5_atr_agrees": bool(Sa is not None and Sa > 0)}
    if rule["family"] in GRID_FAMILIES:
        g["G6_neighbour"] = bool(any(
            other["id"] != rule["id"] and stats[other["id"]]["S_fixed"] is not None
            and stats[other["id"]]["S_fixed"] > 0 and stats[other["id"]]["years_positive"] >= 8
            for other in family_stats[rule["family"]]))
    return g


def decide(rules, stats):
    by_family = {}
    for rule in rules:
        by_family.setdefault(rule["family"], []).append(rule)
    table = {r["id"]: gates_for(r, stats, by_family) for r in rules}
    passing = [rid for rid, g in table.items() if all(g.values())]
    return {"gates": table, "passing": passing,
            "verdict": VERDICTS[0] if passing else VERDICTS[1]}


def ranking(stats, ids):
    key = lambda r: (stats[r]["S_fixed"] is None, -(stats[r]["S_fixed"] or 0.0), r)
    return sorted(ids, key=key)


# ---------------------------------------------------------------- teacher reference
def ledger_signal_bars(ledger, stamps):
    """Signal bar = (entry bar - 1), entry bar found by exact time_real match."""
    stamps = np.asarray(stamps, dtype=np.int64)
    times = np.array([int(e["time_real"]) for e in ledger["entries"]], dtype=np.int64)
    pos = np.searchsorted(stamps, times)
    ok = (pos < len(stamps)) & (stamps[np.minimum(pos, len(stamps) - 1)] == times)
    if not ok.all():
        raise RuntimeError(f"Teacher entries without an exact bundle timestamp: {int((~ok).sum())}")
    if any(int(e.get("side", 1)) != 1 for e in ledger["entries"]):
        raise RuntimeError("Teacher ledger contains a non-LONG entry")
    return pos - 1


# ---------------------------------------------------------------- plan
def build_spec():
    rules = rule_list()
    return {
        "study": STUDY,
        "question": "does any predeclared causal long-only entry rule on GOLD M5 beat matched "
                    "random buys year by year under the deployed 16/42 bracket?",
        "data": {"bundle": BUNDLE, "columns": ["time_real", "open", "high", "low", "close",
                                               "atr14_points", "valid_mask"],
                 "dev": {"end_index_exclusive": DEV_END, "years": YEARS},
                 "later_windows_broker_raw": [[epoch(a), epoch(b)] for a, b in LATER_WINDOWS],
                 "clock": "time_real broker raw epoch seconds of bar open, M5"},
        "outcome": {"entry": "open[i+1] for a signal on the close of bar i",
                    "skip": "i+1 out of range, valid_mask false at i or i+1, atr14[i] non-finite "
                            "or <= 0, or i+horizon at/after the end of the bar's split",
                    "horizon_bars": HORIZON, "resolution": "first touch from bar i+1 inclusive; "
                    "stop first when stop and target touch on the same bar; fills at the level; "
                    "else close of bar i+horizon", "cost_points": COST,
                    "geometry_fixed": [FIXED_STOP, FIXED_TARGET],
                    "geometry_atr_multiples": [ATR_STOP, ATR_TARGET], "R": "pnl/stop_distance",
                    "control": "every eligible bar (buy at every bar)"},
        "signals": {"edge_triggered": True, "thinning_bars": THIN_BARS,
                    "htf": "floor(time_real/TF) broker raw; a bucket is complete at bar i if it "
                           "is earlier than bar i's bucket, or it is bar i's bucket and "
                           "time_real[i]+300 >= bucket end",
                    "ema": "alpha 2/(n+1), seeded on first value, undefined before n values",
                    "std": "population std of the last n closes including bar i"},
        "rules": rules, "gate_candidate_rules": len(rules),
        "reference": {"id": "REF_TEACHER", "dev_ledger": REF_DEV, "later_ledgers": REF_LATER,
                      "rule": "signal = entry bar - 1; no edge or thinning; never a gate candidate"},
        "control": {"cells": "within each calendar year: server hour of the signal bar (0..23) x "
                             "ATR14 tercile among that year's eligible bars; F7: tercile only",
                    "excess_y": "mean R of signals in y - sum_cells share * mean R of all "
                                "eligible bars of the cell and year",
                    "eligible_year_min_signals": MIN_SIGNALS_PER_YEAR,
                    "S": "equal-weight mean of excess_y over eligible years (FIXED primary)"},
        "gates": GATES, "verdicts": VERDICTS,
        "placebo": {"draws": PLACEBO_DRAWS, "seed": PLACEBO_SEED, "margin": PLACEBO_MARGIN,
                    "statistic": "T = mean(excess_y)/(std(excess_y, ddof=1)/sqrt(k)), FIXED",
                    "family": "observed mean signals per eligible year >= 50 and >= 11 "
                              "eligible years; counts only; decided once, unrotated"},
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED,
                      "unit": "eligible years with replacement", "interval": "2.5/97.5"},
        "later": "read only after VERDICT.json exists; passing rules, else the single best gate "
                 "candidate by S (descriptive), plus REF; cells = hour x ATR tercile pooled over "
                 "the LATER eligible bars; consumed windows, not confirmation",
        "limits": ["single asset", "first touch without management", "fixed cost 0.20",
                   "multiplicity handled only by the max-statistic placebo",
                   "LATER windows already consumed", "no promotion, no training decision"],
        "confirm": CONFIRM}


def input_files():
    """(relative path, required). Teacher ledgers are git-ignored and optional."""
    return [(BUNDLE, True), (REF_DEV, False), *[(p, False) for p in REF_LATER]]


def data_facts():
    """Clock-only facts (no prices, no outcomes): DEV boundary and teacher timestamp matches."""
    stamps = read_columns(ROOT / BUNDLE, ("time_real",))["time_real"].astype(np.int64)
    last, nxt = int(stamps[DEV_END - 1]), int(stamps[DEV_END])
    if time.gmtime(last)[:3] != DEV_LAST_DAY or nxt < epoch(DEV_NEXT_DAY) or \
            int(stamps[DEV_END - 1]) >= epoch(DEV_NEXT_DAY):
        raise RuntimeError(f"DEV boundary assertion failed: {iso(last)} / {iso(nxt)}")
    facts = {"rows": int(len(stamps)), "dev_last_bar": iso(last), "dev_next_bar": iso(nxt),
             "later_windows_index": [[int(np.searchsorted(stamps, epoch(a))),
                                      int(np.searchsorted(stamps, epoch(b)))]
                                     for a, b in LATER_WINDOWS], "reference": {}}
    for name in [REF_DEV, *REF_LATER]:
        path = ROOT / name
        if not path.exists():
            facts["reference"][name] = {"present": False, "note": "absent: REF row skipped"}
            continue
        bars = ledger_signal_bars(read_json(path), stamps)
        facts["reference"][name] = {"present": True, "entries": int(len(bars)),
                                    "all_timestamps_matched": True,
                                    "first_signal_bar": iso(stamps[bars.min()]),
                                    "last_signal_bar": iso(stamps[bars.max()])}
    if facts["reference"][REF_DEV]["present"]:
        entries = read_json(ROOT / REF_DEV)["entries"]
        if entries and max(int(e["time_real"]) for e in entries) >= nxt:
            raise RuntimeError("DEV teacher ledger has entries after the DEV boundary")
    return facts


def build_plan():
    spec = build_spec()
    hashes = {name: {"sha256": sha256_file(ROOT / name, "lf_text"), "mode": "lf_text"}
              for name in OWN}
    for name, required in input_files():
        path = ROOT / name
        if path.exists():
            hashes[name] = {"sha256": sha256_file(path), "mode": "binary"}
        elif required:
            raise RuntimeError(f"Required input missing: {name}")
    return {"study": STUDY, "state": "SEALED_BEFORE_RESULTS", "spec_sha256": canonical_hash(spec),
            "spec": spec, "facts": data_facts(), "hashes": hashes}


def prepare():
    plan = build_plan()
    if PLAN.exists():
        if read_json(PLAN) != plan:
            raise RuntimeError("Refuse to overwrite a divergent plan")
    else:
        write_json_new(PLAN, plan)
    print("LONG_OFFER_PREPARED", PLAN, "rules", plan["spec"]["gate_candidate_rules"],
          "spec", plan["spec_sha256"], flush=True)
    return plan


def git_bytes(spec):
    try:
        return subprocess.check_output(["git", "show", spec], cwd=ROOT,
                                       stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, OSError):
        raise RuntimeError(f"Uncommitted source or plan: {spec}") from None


def verify(require_git=False):
    if not PLAN.exists():
        raise RuntimeError("No sealed plan; run --mode prepare first")
    plan = read_json(PLAN)
    spec = build_spec()
    if plan["spec"] != spec or plan["spec_sha256"] != canonical_hash(spec):
        raise RuntimeError("Spec differs from the sealed plan")
    for name, record in plan["hashes"].items():
        path = ROOT / name
        if not path.exists() or sha256_file(path, record["mode"]) != record["sha256"]:
            raise RuntimeError(f"Sealed file mismatch: {name}")
    required = {n for n, r in input_files() if r}
    if not required <= set(plan["hashes"]):
        raise RuntimeError("Required input not sealed")
    if require_git:
        for name in [*OWN, PLAN.relative_to(ROOT).as_posix()]:
            current = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
            for ref in (f"HEAD:{name}", f":{name}"):
                if git_bytes(ref).replace(b"\r\n", b"\n") != current:
                    raise RuntimeError(f"Uncommitted source or plan: {name} ({ref})")
    return plan


def show_plan():
    plan = verify()
    for rule in plan["spec"]["rules"]:
        print(rule["id"], json.dumps({k: v for k, v in rule.items() if k != "id"}))
    print("gate-candidate rules", plan["spec"]["gate_candidate_rules"])
    print("facts", json.dumps(plan["facts"]))
    for gate in plan["spec"]["gates"]:
        print("gate", gate)
    print(f"python -B -u long_offer_benchmark.py --mode run --confirm {CONFIRM}")


# ---------------------------------------------------------------- run
PRICE_COLUMNS = ("time_real", "open", "high", "low", "close", "atr14_points", "valid_mask")


def load_prices(stop=None):
    """Bundle columns; with stop, truncated to [0, stop) before anything else sees them."""
    data = read_columns(ROOT / BUNDLE, PRICE_COLUMNS)
    if stop is not None:
        data = {k: v[:stop].copy() for k, v in data.items()}
    return data


def cached_outcomes(name, plan_sha, idx, prices):
    path = OUT / name
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if str(z["plan_sha256"]) != plan_sha or not np.array_equal(z["idx"], idx):
                raise RuntimeError(f"Outcome cache {name} belongs to another plan; preserve it")
            return {"R_fixed": z["R_fixed"].copy(), "R_atr": z["R_atr"].copy()}
    table = outcome_table(idx, prices)
    write_npz_new(path, plan_sha256=np.array(plan_sha), idx=idx, **table)
    return table


def dev_stage(plan, plan_sha):
    rules = plan["spec"]["rules"]
    prices = load_prices(DEV_END)
    idx = eligible_bars(prices["valid_mask"], prices["atr14_points"], 0, DEV_END)
    R = cached_outcomes("outcomes_dev.npz", plan_sha, idx, prices)
    stamps_e, atr_e = prices["time_real"][idx], prices["atr14_points"][idx].astype(np.float64)
    ctrl = control_arrays(stamps_e, atr_e, R["R_fixed"], R["R_atr"])
    lookup = np.full(DEV_END, -1, dtype=np.int64)
    lookup[idx] = np.arange(len(idx))
    sig = signals(rules, prices)
    positions = {}
    for rule in rules:
        p = lookup[np.flatnonzero(sig[rule["id"]])]
        positions[rule["id"]] = p[p >= 0]
    hour_cells = {r["id"]: r["family"] != "F7" for r in rules}
    stats = {rid: rule_stats(p, ctrl, R["R_fixed"], R["R_atr"], hour_cells[rid])
             for rid, p in positions.items()}
    offsets = placebo_offsets(len(idx))
    family = [rid for rid in positions if in_family(stats[rid])]
    maxima = placebo_max({rid: positions[rid] for rid in family}, hour_cells, ctrl, offsets)
    for rid, s in stats.items():
        s["in_g3_family"] = rid in family
        s["p_fw"] = familywise_p(s["T_fixed"], maxima) if rid in family else None
        s["ci95_S_fixed"] = bootstrap_ci(s["excess_fixed_eligible"])
        s["raw_signals"] = int(sig[rid].sum())
    reference = None
    if plan["facts"]["reference"].get(REF_DEV, {}).get("present"):
        bars = ledger_signal_bars(read_json(ROOT / REF_DEV), prices["time_real"])
        p = lookup[bars[(bars >= 0) & (bars < DEV_END)]]
        reference = rule_stats(p[p >= 0], ctrl, R["R_fixed"], R["R_atr"], True)
        reference.update({"ledger_entries": int(len(bars)), "ineligible_dropped": int((p < 0).sum()),
                          "p_fw": familywise_p(reference["T_fixed"], maxima),
                          "in_g3_family": in_family(reference),
                          "ci95_S_fixed": bootstrap_ci(reference["excess_fixed_eligible"])})
    decision = decide(rules, stats)
    control = {str(y): {"bars": int((ctrl["year"] == y).sum()),
                        "mean_R_fixed": float(R["R_fixed"][ctrl["year"] == y].mean())
                        if (ctrl["year"] == y).any() else None,
                        "mean_R_atr": float(R["R_atr"][ctrl["year"] == y].mean())
                        if (ctrl["year"] == y).any() else None} for y in YEARS}
    return {"eligible_bars": int(len(idx)), "stats": stats, "reference": reference,
            "placebo": {"statistic": "studentised max-T", "family": family,
                        "family_size": len(family),
                        "offsets_first5": [int(x) for x in offsets[:5]],
                        "draws_with_a_defined_max": int(np.isfinite(maxima).sum()),
                        "max_T_mean": float(np.mean(maxima[np.isfinite(maxima)]))
                        if np.isfinite(maxima).any() else None,
                        "max_T_p95": float(np.quantile(maxima[np.isfinite(maxima)], .95))
                        if np.isfinite(maxima).any() else None},
            "control_by_year": control, "ranking": ranking(stats, list(stats)),
            **decision, "_signals": sig}


def later_stage(plan, plan_sha, dev, selected):
    rules = {r["id"]: r for r in plan["spec"]["rules"]}
    prices = load_prices()
    full = signals([rules[r] for r in selected], prices)
    for rid in selected:                                 # causality check on the real series
        if not np.array_equal(full[rid][:DEV_END], dev["_signals"][rid]):
            raise RuntimeError(f"Signals on the full series differ inside DEV: {rid}")
    stamps = prices["time_real"].astype(np.int64)
    parts = [eligible_bars(prices["valid_mask"], prices["atr14_points"],
                           int(np.searchsorted(stamps, epoch(a))),
                           int(np.searchsorted(stamps, epoch(b)))) for a, b in LATER_WINDOWS]
    idx = np.concatenate(parts)
    window = np.concatenate([np.full(len(p), k) for k, p in enumerate(parts)])
    R = cached_outcomes("outcomes_later.npz", plan_sha, idx, prices)
    ctrl = control_arrays(stamps[idx], prices["atr14_points"][idx].astype(np.float64),
                          R["R_fixed"], R["R_atr"], by_year=False)
    lookup = np.full(len(stamps), -1, dtype=np.int64)
    lookup[idx] = np.arange(len(idx))

    def describe(p, hour_cells):
        tag = "h" if hour_cells else "t"
        return {"n": int(len(p)), "n_by_window": [int((window[p] == k).sum())
                                                  for k in range(len(LATER_WINDOWS))],
                "mean_R_fixed": float(R["R_fixed"][p].mean()) if len(p) else None,
                "mean_R_atr": float(R["R_atr"][p].mean()) if len(p) else None,
                "excess_fixed": float(ctrl[f"d_fixed_{tag}"][p].mean()) if len(p) else None,
                "excess_atr": float(ctrl[f"d_atr_{tag}"][p].mean()) if len(p) else None}

    rows = {}
    for rid in selected:
        p = lookup[np.flatnonzero(full[rid])]
        rows[rid] = describe(p[p >= 0], rules[rid]["family"] != "F7")
    ref = []
    for name in REF_LATER:
        if (ROOT / name).exists():
            ref.append(ledger_signal_bars(read_json(ROOT / name), stamps))
    if ref:
        p = lookup[np.concatenate(ref)]
        rows["REF_TEACHER"] = {**describe(p[p >= 0], True), "ineligible_dropped": int((p < 0).sum())}
    return {"label": "LATER: consumed windows, descriptive, not confirmation",
            "eligible_bars": int(len(idx)), "control_mean_R_fixed": float(R["R_fixed"].mean()),
            "control_mean_R_atr": float(R["R_atr"].mean()), "rows": rows}


def fmt(x, digits=3):
    return "n/a" if x is None else f"{x:+.{digits}f}"


def results_markdown(results):
    dev = results["dev"]
    rows = ["# Long offer benchmark: resultados (gerado pelo run)", "",
            f"Veredito: **{dev['verdict']}**. Commit {results['code_commit']}.", "",
            "DEV = TRAIN da Run132 (2014..2026-05). Excesso contra compras aleatorias pareadas por "
            "(ano, hora, terco de ATR). Nao e promocao nem decisao de treino.", "",
            "| Regra | n | Anos eleg. | Anos + | S fixo | IC95 S | S ATR | T | p_fw | Gates |",
            "|---|---:|---:|---:|---:|---|---:|---:|---:|---|"]
    show = dev["ranking"][:15]
    for rid in show:
        s, g = dev["stats"][rid], dev["gates"][rid]
        ci = s["ci95_S_fixed"]
        ci_text = "n/a" if ci is None else f"[{ci[0]:+.3f}; {ci[1]:+.3f}]"
        passed = "".join("1" if v else "0" for v in g.values())
        rows.append(f"| {rid} | {s['n']} | {s['eligible_years']} | {s['years_positive']} "
                    f"| {fmt(s['S_fixed'])} | {ci_text} | {fmt(s['S_atr'])} "
                    f"| {fmt(s['T_fixed'], 2)} | {fmt(s['p_fw'], 4)} | {passed} |")
    ref = dev["reference"]
    if ref is None:
        rows.append("| REF_TEACHER | ausente | | | | | | | | |")
    else:
        ci = ref["ci95_S_fixed"]
        ci_text = "n/a" if ci is None else f"[{ci[0]:+.3f}; {ci[1]:+.3f}]"
        rows.append(f"| REF_TEACHER | {ref['n']} | {ref['eligible_years']} "
                    f"| {ref['years_positive']} | {fmt(ref['S_fixed'])} | {ci_text} "
                    f"| {fmt(ref['S_atr'])} | {fmt(ref['T_fixed'], 2)} | {fmt(ref['p_fw'], 4)} "
                    f"| referencia |")
    pl = dev["placebo"]
    rows += ["", "Colunas de gates na ordem G1..G6 (G6 so para F1..F5).",
             f"Familia do G3 (max-T studentizado): {pl['family_size']} regras; placebo max-T "
             f"media {fmt(pl['max_T_mean'], 2)}, p95 {fmt(pl['max_T_p95'], 2)}.", "",
             "Melhor regra por familia (S fixo):", ""]
    for fam, rid in results["best_per_family"].items():
        rows.append(f"- {fam}: {rid} S={fmt(dev['stats'][rid]['S_fixed'])}")
    later = results["later"]
    rows += ["", f"LATER ({later['label']}), controle R fixo medio "
             f"{fmt(later['control_mean_R_fixed'])}:", "",
             "| Regra | n | R fixo | excesso fixo | R ATR | excesso ATR |",
             "|---|---:|---:|---:|---:|---:|"]
    for rid, r in later["rows"].items():
        rows.append(f"| {rid} | {r['n']} | {fmt(r['mean_R_fixed'])} | {fmt(r['excess_fixed'])} "
                    f"| {fmt(r['mean_R_atr'])} | {fmt(r['excess_atr'])} |")
    rows += ["", "Limites: um unico ativo; primeiro toque sem gestao; custo fixo 0,20; "
             "multiplicidade tratada so pelo placebo de estatistica maxima; janelas LATER ja "
             "consumidas; nenhuma promocao nem decisao de treino.", "",
             f"Detalhes: analysis/{STUDY}/RESULTS.json."]
    return "\n".join(rows) + "\n"


def run(confirm):
    if confirm != CONFIRM:
        raise RuntimeError(f"Run requires --confirm {CONFIRM}")
    plan = verify(require_git=True)
    if (OUT / "RESULTS.json").exists():
        raise RuntimeError("Results already exist; do not overwrite")
    plan_sha = sha256_file(PLAN, "lf_text")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dev = dev_stage(plan, plan_sha)
    verdict = {"plan_sha256": plan_sha, "verdict": dev["verdict"], "passing": dev["passing"],
               "gates": dev["gates"]}
    if (OUT / "VERDICT.json").exists():
        if read_json(OUT / "VERDICT.json") != verdict:
            raise RuntimeError("Stored verdict differs; preserve for review")
    else:
        write_json_new(OUT / "VERDICT.json", verdict)
    print("LONG_OFFER_VERDICT", dev["verdict"], dev["passing"], flush=True)
    candidates = [r for r in dev["ranking"] if dev["stats"][r]["S_fixed"] is not None]
    selected = dev["passing"] or candidates[:1]
    later = later_stage(plan, plan_sha, dev, selected)
    later["selection"] = "passing rules" if dev["passing"] else "best rule by S (descriptive)"
    best = {}
    for rule in plan["spec"]["rules"]:
        s = dev["stats"][rule["id"]]["S_fixed"]
        cur = best.get(rule["family"])
        if s is not None and (cur is None or s > dev["stats"][cur]["S_fixed"]):
            best[rule["family"]] = rule["id"]
    dev.pop("_signals")
    results = {"plan_sha256": plan_sha, "code_commit": commit,
               "completed_utc": datetime.now(timezone.utc).isoformat(), "dev": dev,
               "best_per_family": best, "later": later}
    write_json_new(OUT / "RESULTS.json", results)
    write_text_new(RESULTS_DOC, results_markdown(results))
    write_json_new(RESULTS_PLAN, {
        "study": STUDY, "state": "RESULTS_SEALED", "verdict": dev["verdict"],
        "passing": dev["passing"], "code_commit": commit, "plan_sha256": plan_sha,
        "results_sha256": sha256_file(OUT / "RESULTS.json", "lf_text"),
        "results_doc_sha256": sha256_file(RESULTS_DOC, "lf_text")})
    print("LONG_OFFER_COMPLETE", dev["verdict"], flush=True)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare", "verify", "plan", "run"), required=True)
    parser.add_argument("--confirm", default="")
    parser.add_argument("--no-git", action="store_true", help="verify without the git check")
    args = parser.parse_args(argv)
    if args.mode == "prepare":
        prepare()
    elif args.mode == "verify":
        verify(require_git=not args.no_git)
        print("LONG_OFFER_VERIFIED", "git" if not args.no_git else "no-git")
    elif args.mode == "plan":
        show_plan()
    else:
        run(args.confirm)


if __name__ == "__main__":
    main()
