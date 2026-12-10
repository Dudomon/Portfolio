"""SYNTHETIC market data for tests and smoke runs. NOT real market data.

Written for the public copy of this project (it is not part of the original
research code). The real research used broker-exported GOLD/XAUUSD M5 bars,
which are not redistributed. Everything produced here is a seeded random walk
with volatility clustering and an intraday activity cycle, shaped like an MT5
OHLCV export so the real pipeline code can run end to end offline.

Prices, volumes and spreads below carry no information about the gold market.
Any "result" obtained on this data is meaningless by construction.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

SYNTHETIC_LABEL = "SYNTHETIC_RANDOM_WALK_NOT_MARKET_DATA"
COLUMNS = ("time", "open", "high", "low", "close", "tick_volume", "spread", "real_volume")


def synthetic_ohlcv(
    start: int,
    end: int,
    bar_seconds: int,
    *,
    seed: int = 7,
    price: float = 2000.0,
    skip_weekends: bool = False,
) -> np.ndarray:
    """Return an (n, 8) float64 table with MT5 columns (time, o, h, l, c, tick_volume, spread, real_volume).

    ``time`` is aligned to ``bar_seconds``. With ``skip_weekends`` the Saturday
    and Sunday bars are dropped so the table contains real calendar gaps.
    """
    if bar_seconds <= 0 or end <= start:
        raise ValueError("Expected positive bar_seconds and end > start")
    first = (int(start) // bar_seconds + 1) * bar_seconds if start % bar_seconds else int(start)
    stamps = np.arange(first, int(end), bar_seconds, dtype=np.int64)
    if skip_weekends:
        weekday = ((stamps // 86400) + 3) % 7  # 1970-01-01 was a Thursday (3)
        stamps = stamps[weekday < 5]
    n = len(stamps)
    rng = np.random.default_rng(seed)
    hour = (stamps % 86400) / 3600.0
    activity = 0.6 + 0.4 * np.sin((hour - 8.0) / 24.0 * 2 * np.pi) ** 2
    # GARCH-like volatility clustering, in price points per bar.
    vol = np.empty(n)
    v = 0.35 * np.sqrt(bar_seconds / 60.0)
    shocks = rng.standard_normal(n)
    for i in range(n):
        v = 0.02 * 0.35 * np.sqrt(bar_seconds / 60.0) + 0.97 * v + 0.01 * abs(shocks[i - 1] if i else 0.0)
        vol[i] = v * activity[i]
    returns = vol * shocks
    close = price + np.cumsum(returns)
    open_ = np.r_[price, close[:-1]] + rng.normal(0.0, 0.05, n) * vol
    wick_up = np.abs(rng.normal(0.0, 0.8, n)) * vol
    wick_dn = np.abs(rng.normal(0.0, 0.8, n)) * vol
    high = np.maximum(open_, close) + wick_up
    low = np.minimum(open_, close) - wick_dn
    tick_volume = np.maximum(1.0, rng.poisson(200.0 * activity * bar_seconds / 60.0)).astype(np.float64)
    spread = np.zeros(n)  # RAW-account contract: spread channels are zeroed in the research configs
    real_volume = np.zeros(n)
    table = np.column_stack([stamps.astype(np.float64), open_, high, low, close, tick_volume, spread, real_volume])
    return np.round(table, 2)


def write_mt5_csv(path: str | Path, table: np.ndarray) -> Path:
    """Write a table in the plain MT5 CSV layout read by ``transformer.load_raw_ohlcv_csv``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(",".join(COLUMNS) + "\n")
        for row in table:
            handle.write(f"{int(row[0])}," + ",".join(f"{value:.2f}" for value in row[1:]) + "\n")
    return path


def write_oracle_csvs(directory: str | Path, start: int, end: int, *, seed: int = 11) -> dict[str, Path]:
    """Write synthetic ``gold_m5.csv`` and ``gold_m15.csv`` covering [start, end)."""
    directory = Path(directory)
    m5 = write_mt5_csv(directory / "gold_m5.csv", synthetic_ohlcv(start, end, 300, seed=seed))
    m15 = write_mt5_csv(directory / "gold_m15.csv", synthetic_ohlcv(start, end, 900, seed=seed + 1))
    return {"m5": m5, "m15": m15}
