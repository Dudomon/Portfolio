#!/usr/bin/env python
"""Causal session-breakdown setup shared by probe, env, eval, and live paths."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Mapping
from zoneinfo import ZoneInfo

import numpy as np


@dataclass(frozen=True)
class SessionBreakdownSpec:
    timezone: str = "America/New_York"
    start_minute: int = 9 * 60 + 30
    range_minutes: int = 30
    trade_minutes: int = 120
    h4_bars: int = 48
    d1_bars: int = 288
    fast_sma_bars: int = 192
    slow_sma_bars: int = 576
    stop_atr_multiple: float = 2.50
    min_stop_points: float = 2.0
    max_hold_bars: int = 18

    @property
    def expected_range_bars(self) -> int:
        # Run110 is native M5. Requiring all six bars makes an incomplete
        # opening range ineligible instead of silently changing the setup.
        return max(int(self.range_minutes) // 5, 1)


@dataclass(frozen=True)
class SessionBreakdownSignals:
    signal_mask: np.ndarray
    strict_down_mask: np.ndarray
    local_minute: np.ndarray
    local_day: np.ndarray
    opening_range_low: np.ndarray
    opening_range_high: np.ndarray
    h4_delta: np.ndarray
    d1_delta: np.ndarray
    sma_fast: np.ndarray
    sma_slow: np.ndarray
    stop_points: np.ndarray

    def details(self, index: int) -> dict[str, float | int | bool]:
        i = int(index)
        return {
            "signal": bool(self.signal_mask[i]),
            "local_minute": int(self.local_minute[i]),
            "local_day": int(self.local_day[i]),
            "opening_range_low": float(self.opening_range_low[i]),
            "opening_range_high": float(self.opening_range_high[i]),
            "h4_delta": float(self.h4_delta[i]),
            "d1_delta": float(self.d1_delta[i]),
            "sma_fast": float(self.sma_fast[i]),
            "sma_slow": float(self.sma_slow[i]),
            "stop_points": float(self.stop_points[i]),
        }


@dataclass
class SessionBreakdownReentryState:
    """Mutable causal state for one post-exit short reentry."""

    phase: str = "idle"
    local_day: int = -1
    segment_id: int = -1
    tier_a_signal_index: int = -1
    tier_a_trade_id: int = 0
    tier_a_exit_index: int = -1
    opening_range_low: float = 0.0
    opening_range_high: float = 0.0
    tier_a_atr_points: float = 0.0
    pullback_seen: bool = False
    pullback_index: int = -1
    last_processed_index: int = -1
    reentry_signal_index: int = -1
    reentry_trade_id: int = 0
    entries_this_day: int = 0

    @classmethod
    def from_mapping(
        cls,
        payload: Mapping[str, object] | None,
    ) -> "SessionBreakdownReentryState":
        if not isinstance(payload, Mapping):
            return cls()
        defaults = cls()
        return cls(
            phase=str(payload.get("phase", defaults.phase)),
            local_day=int(payload.get("local_day", defaults.local_day)),
            segment_id=int(payload.get("segment_id", defaults.segment_id)),
            tier_a_signal_index=int(
                payload.get("tier_a_signal_index", defaults.tier_a_signal_index)
            ),
            tier_a_trade_id=int(payload.get("tier_a_trade_id", defaults.tier_a_trade_id)),
            tier_a_exit_index=int(
                payload.get("tier_a_exit_index", defaults.tier_a_exit_index)
            ),
            opening_range_low=float(
                payload.get("opening_range_low", defaults.opening_range_low)
            ),
            opening_range_high=float(
                payload.get("opening_range_high", defaults.opening_range_high)
            ),
            tier_a_atr_points=float(
                payload.get("tier_a_atr_points", defaults.tier_a_atr_points)
            ),
            pullback_seen=bool(payload.get("pullback_seen", defaults.pullback_seen)),
            pullback_index=int(payload.get("pullback_index", defaults.pullback_index)),
            last_processed_index=int(
                payload.get("last_processed_index", defaults.last_processed_index)
            ),
            reentry_signal_index=int(
                payload.get("reentry_signal_index", defaults.reentry_signal_index)
            ),
            reentry_trade_id=int(
                payload.get("reentry_trade_id", defaults.reentry_trade_id)
            ),
            entries_this_day=int(
                payload.get("entries_this_day", defaults.entries_this_day)
            ),
        )


@dataclass
class SessionBreakdownDiscoveryState:
    """Mutable execution budget for causal short-discovery windows."""

    local_day: int = -1
    entries_this_day: int = 0
    last_entry_index: int = -1

    @classmethod
    def from_mapping(
        cls,
        payload: Mapping[str, object] | None,
    ) -> "SessionBreakdownDiscoveryState":
        if not isinstance(payload, Mapping):
            return cls()
        defaults = cls()
        return cls(
            local_day=int(payload.get("local_day", defaults.local_day)),
            entries_this_day=int(
                payload.get("entries_this_day", defaults.entries_this_day)
            ),
            last_entry_index=int(
                payload.get("last_entry_index", defaults.last_entry_index)
            ),
        )


def session_breakdown_discovery_entry_allowed(
    state: SessionBreakdownDiscoveryState,
    *,
    local_day: int,
    index: int,
    max_entries_per_day: int,
    min_entry_gap_bars: int,
) -> tuple[bool, str | None]:
    """Check a discovery budget using only state known at the decision bar."""

    day = int(local_day)
    current = int(index)
    if int(state.local_day) != day:
        state.local_day = day
        state.entries_this_day = 0
        state.last_entry_index = -1
    if int(state.entries_this_day) >= max(int(max_entries_per_day), 1):
        return False, "session_discovery_daily_cap"
    gap = max(int(min_entry_gap_bars), 0)
    if int(state.last_entry_index) >= 0 and current - int(state.last_entry_index) < gap:
        return False, "session_discovery_entry_gap"
    return True, None


def mark_session_breakdown_discovery_open(
    state: SessionBreakdownDiscoveryState,
    *,
    local_day: int,
    index: int,
    max_entries_per_day: int,
    min_entry_gap_bars: int,
) -> None:
    """Consume one discovery opportunity only after an order actually opens."""

    allowed, reason = session_breakdown_discovery_entry_allowed(
        state,
        local_day=int(local_day),
        index=int(index),
        max_entries_per_day=int(max_entries_per_day),
        min_entry_gap_bars=int(min_entry_gap_bars),
    )
    if not allowed:
        raise RuntimeError(f"invalid session discovery open: {reason}")
    state.entries_this_day += 1
    state.last_entry_index = int(index)


def arm_session_breakdown_reentry(
    state: SessionBreakdownReentryState,
    *,
    signal_index: int,
    trade_id: int,
    local_day: int,
    segment_id: int,
    opening_range_low: float,
    opening_range_high: float,
    atr_points: float,
) -> None:
    """Arm tier B only after tier A was actually opened."""

    state.phase = "tier_a_open"
    state.local_day = int(local_day)
    state.segment_id = int(segment_id)
    state.tier_a_signal_index = int(signal_index)
    state.tier_a_trade_id = int(trade_id)
    state.tier_a_exit_index = -1
    state.opening_range_low = float(opening_range_low)
    state.opening_range_high = float(opening_range_high)
    state.tier_a_atr_points = max(float(atr_points), 1e-6)
    state.pullback_seen = False
    state.pullback_index = -1
    state.last_processed_index = -1
    state.reentry_signal_index = -1
    state.reentry_trade_id = 0
    state.entries_this_day = 1


def close_session_breakdown_teacher_trade(
    state: SessionBreakdownReentryState,
    *,
    setup: str,
    trade_id: int,
    exit_index: int,
) -> None:
    """Advance the state only for the matching live teacher trade."""

    if (
        setup == "ny_opening_range_breakdown"
        and state.phase == "tier_a_open"
        and int(trade_id) == int(state.tier_a_trade_id)
    ):
        state.tier_a_exit_index = int(exit_index)
        state.phase = "waiting"
        return
    if (
        setup == "ny_post_exit_pullback_rebreak"
        and state.phase == "reentry_open"
        and int(trade_id) == int(state.reentry_trade_id)
    ):
        state.phase = "complete"


def mark_session_breakdown_reentry_open(
    state: SessionBreakdownReentryState,
    *,
    signal_index: int,
    trade_id: int,
    max_entries_per_day: int,
) -> bool:
    """Consume a tier-B signal exactly once when its order is opened."""

    if (
        state.phase != "signaled"
        or int(signal_index) != int(state.reentry_signal_index)
        or int(state.entries_this_day) >= int(max_entries_per_day)
    ):
        return False
    state.phase = "reentry_open"
    state.reentry_trade_id = int(trade_id)
    state.entries_this_day += 1
    return True


def advance_session_breakdown_reentry(
    state: SessionBreakdownReentryState,
    *,
    index: int,
    open_price: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    segment_id: np.ndarray,
    valid_mask: np.ndarray,
    local_minute: np.ndarray,
    local_day: np.ndarray,
    start_minute: int,
    range_minutes: int,
    depth_atr: float,
    reentry_end_minutes: int,
    wait_bars_after_exit: int,
    max_entries_per_day: int,
    max_search_bars: int = 96,
) -> bool:
    """Observe one closed bar and emit at most one causal reentry signal."""

    current = int(index)
    if state.phase == "signaled":
        if current == int(state.reentry_signal_index):
            return True
        if current > int(state.reentry_signal_index):
            state.phase = "missed"
        return False
    if state.phase != "waiting":
        return False
    if int(state.entries_this_day) >= int(max_entries_per_day):
        state.phase = "complete"
        return False

    search_start = int(state.tier_a_exit_index) + int(wait_bars_after_exit)
    if current < search_start:
        return False
    if current >= search_start + max(int(max_search_bars), 1):
        state.phase = "expired"
        return False
    session_end = int(start_minute) + int(range_minutes) + int(reentry_end_minutes)
    if (
        current <= 0
        or current >= int(np.asarray(close).shape[0]) - 1
        or int(local_day[current]) != int(state.local_day)
        or int(segment_id[current]) != int(state.segment_id)
        or int(local_minute[current]) >= session_end
    ):
        state.phase = "expired"
        return False
    if current <= int(state.last_processed_index):
        return False
    state.last_processed_index = current
    if not bool(valid_mask[current]):
        return False

    level = float(state.opening_range_low)
    scale = max(float(state.tier_a_atr_points), 1e-6)
    pulled_back_now = bool(
        float(high[current]) >= level - float(depth_atr) * scale
        and float(close[current]) < level
    )
    if pulled_back_now and not state.pullback_seen:
        state.pullback_seen = True
        state.pullback_index = current
    confirmed = bool(
        state.pullback_seen
        and float(close[current]) < float(open_price[current])
        and float(close[current]) < float(low[current - 1])
        and float(close[current]) < level
    )
    if not confirmed:
        return False
    state.phase = "signaled"
    state.reentry_signal_index = current
    return True


@dataclass(frozen=True)
class ShortTeacherOutcome:
    signal_index: int
    entry_index: int
    exit_index: int
    entry_price: float
    exit_price: float
    stop_price: float
    stop_points: float
    gross_points: float
    hold_bars: int
    reason: str


def local_clock(time_real: np.ndarray, timezone: str) -> tuple[np.ndarray, np.ndarray]:
    """Convert UTC epochs to a DST-aware local clock without Pandas/PyArrow.

    This path runs once while the environment is built. Keeping it in the
    standard library avoids a native ``arrow.dll`` crash observed on
    Python 3.14 while preserving the exact timezone semantics used by the
    frozen Run110 teacher.
    """
    epochs = np.asarray(time_real, dtype=np.int64).reshape(-1)
    local_zone = ZoneInfo(str(timezone))
    minute = np.empty(epochs.shape, dtype=np.int32)
    day = np.empty(epochs.shape, dtype=np.int32)
    for index, epoch in enumerate(epochs):
        local = datetime.fromtimestamp(int(epoch), tz=UTC).astimezone(local_zone)
        minute[index] = local.hour * 60 + local.minute
        day[index] = local.year * 1000 + local.timetuple().tm_yday
    return minute, day


def day_groups(day: np.ndarray, start: int, end: int) -> list[np.ndarray]:
    subset = np.arange(int(start), int(end), dtype=np.int64)
    if subset.size == 0:
        return []
    selected_days = np.asarray(day, dtype=np.int32)[subset]
    if np.all(selected_days[1:] >= selected_days[:-1]):
        boundaries = np.flatnonzero(selected_days[1:] != selected_days[:-1]) + 1
        return list(np.split(subset, boundaries))
    return [subset[selected_days == value] for value in np.unique(selected_days)]


def _shift(values: np.ndarray, bars: int) -> np.ndarray:
    source = np.asarray(values, dtype=np.float64)
    output = np.full(source.shape, np.nan, dtype=np.float64)
    if int(bars) > 0:
        output[int(bars) :] = source[: -int(bars)]
    elif int(bars) < 0:
        output[: int(bars)] = source[-int(bars) :]
    else:
        output[:] = source
    return output


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    source = np.asarray(values, dtype=np.float64)
    width = int(window)
    output = np.full(source.shape, np.nan, dtype=np.float64)
    if width <= 0:
        raise ValueError(f"rolling window must be positive, got {width}")
    if source.size < width:
        return output

    finite = np.isfinite(source)
    safe = np.where(finite, source, 0.0)
    cumulative = np.concatenate(([0.0], np.cumsum(safe, dtype=np.float64)))
    counts = np.concatenate(([0], np.cumsum(finite, dtype=np.int64)))
    totals = cumulative[width:] - cumulative[:-width]
    valid_counts = counts[width:] - counts[:-width]
    rolling = totals / float(width)
    rolling[valid_counts != width] = np.nan
    output[width - 1 :] = rolling
    return output


def strict_down_context(
    close: np.ndarray,
    spec: SessionBreakdownSpec,
) -> Mapping[str, np.ndarray]:
    close64 = np.asarray(close, dtype=np.float64)
    h4_delta = close64 - _shift(close64, int(spec.h4_bars))
    d1_delta = close64 - _shift(close64, int(spec.d1_bars))
    sma_fast = _rolling_mean(close64, int(spec.fast_sma_bars))
    sma_slow = _rolling_mean(close64, int(spec.slow_sma_bars))
    mask = (
        (h4_delta < 0.0)
        & (d1_delta < 0.0)
        & (close64 < sma_fast)
        & (sma_fast < sma_slow)
    )
    return {
        "mask": np.asarray(mask, dtype=bool),
        "h4_delta": h4_delta,
        "d1_delta": d1_delta,
        "sma_fast": sma_fast,
        "sma_slow": sma_slow,
    }


def session_range_signal(
    *,
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    minute: np.ndarray,
    groups: list[np.ndarray],
    start_minute: int,
    range_minutes: int,
    trade_minutes: int,
    extra_mask: np.ndarray,
    min_range_bars: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    close64 = np.asarray(close, dtype=np.float64)
    high64 = np.asarray(high, dtype=np.float64)
    low64 = np.asarray(low, dtype=np.float64)
    minute32 = np.asarray(minute, dtype=np.int32)
    context = np.asarray(extra_mask, dtype=bool)
    signal = np.zeros(close64.shape, dtype=bool)
    range_low_at_signal = np.full(close64.shape, np.nan, dtype=np.float64)
    range_high_at_signal = np.full(close64.shape, np.nan, dtype=np.float64)
    range_end = int(start_minute) + int(range_minutes)
    trade_end = range_end + int(trade_minutes)
    for indices in groups:
        mins = minute32[indices]
        range_ix = indices[(mins >= int(start_minute)) & (mins < range_end)]
        if range_ix.size < int(min_range_bars):
            continue
        opening_low = float(np.min(low64[range_ix]))
        opening_high = float(np.max(high64[range_ix]))
        trade_ix = indices[(mins >= range_end) & (mins < trade_end)]
        # This preserves the frozen probe contract: the first closing break
        # that also satisfies the causal context is the only opportunity.
        hits = trade_ix[(close64[trade_ix] < opening_low) & context[trade_ix]]
        if hits.size == 0:
            continue
        signal_index = int(hits[0])
        signal[signal_index] = True
        range_low_at_signal[signal_index] = opening_low
        range_high_at_signal[signal_index] = opening_high
    return signal, range_low_at_signal, range_high_at_signal


def build_short_discovery_masks(
    *,
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    atr14_points: np.ndarray,
    local_minute: np.ndarray,
    local_day: np.ndarray,
    valid_mask: np.ndarray,
    start_minute: int = 480,
    end_minute: int = 810,
    impulse_bars: int = 3,
    impulse_atr_multiple: float = 0.40,
    breakout_lookback_bars: int = 12,
    armed_bars: int = 6,
    max_close_location: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a causal NY short-discovery arm and its triggering events.

    The event bar is already closed. The returned armed mask can therefore be
    consumed only for an entry at the next GOLD M5 open.
    """

    arrays = [close, high, low, atr14_points, local_minute, local_day, valid_mask]
    lengths = {int(np.asarray(value).shape[0]) for value in arrays}
    if len(lengths) != 1:
        raise ValueError(
            f"session discovery arrays must have equal length, got {sorted(lengths)}"
        )
    if int(end_minute) <= int(start_minute):
        raise ValueError("session discovery end_minute must be after start_minute")
    if int(impulse_bars) < 1 or int(breakout_lookback_bars) < 2:
        raise ValueError("session discovery lookbacks must be positive")
    if int(armed_bars) < 1:
        raise ValueError("session discovery armed_bars must be positive")
    if float(impulse_atr_multiple) <= 0.0:
        raise ValueError("session discovery impulse threshold must be positive")
    if not 0.0 <= float(max_close_location) <= 1.0:
        raise ValueError("session discovery close-location threshold must be in [0, 1]")

    close64 = np.asarray(close, dtype=np.float64)
    high64 = np.asarray(high, dtype=np.float64)
    low64 = np.asarray(low, dtype=np.float64)
    atr64 = np.asarray(atr14_points, dtype=np.float64)
    minute32 = np.asarray(local_minute, dtype=np.int32)
    day64 = np.asarray(local_day, dtype=np.int64)
    valid = np.asarray(valid_mask, dtype=bool)
    event_mask = np.zeros(close64.shape, dtype=bool)
    armed_mask = np.zeros(close64.shape, dtype=bool)

    for indices in day_groups(day64, 0, close64.shape[0]):
        armed_until_position = -1
        for position, raw_index in enumerate(indices):
            index = int(raw_index)
            minute = int(minute32[index])
            in_window = int(start_minute) <= minute < int(end_minute)
            if not in_window or not bool(valid[index]) or not np.isfinite(atr64[index]):
                continue

            bar_range = float(high64[index] - low64[index])
            close_location = (
                float((close64[index] - low64[index]) / bar_range)
                if bar_range > 1e-12
                else 0.5
            )
            bearish_close = bool(
                position > 0
                and close64[index] < close64[int(indices[position - 1])]
                and close_location <= float(max_close_location)
            )

            impulse = False
            if position >= int(impulse_bars):
                path = indices[position - int(impulse_bars) : position + 1]
                impulse = bool(
                    np.all(valid[path])
                    and close64[index] - close64[int(path[0])]
                    <= -float(impulse_atr_multiple) * max(float(atr64[index]), 1e-6)
                )

            breakdown = False
            if position >= int(breakout_lookback_bars):
                history = indices[position - int(breakout_lookback_bars) : position]
                breakdown = bool(
                    np.all(valid[history])
                    and close64[index] < float(np.min(low64[history]))
                )

            if bearish_close and (impulse or breakdown):
                event_mask[index] = True
                armed_until_position = max(
                    armed_until_position,
                    position + int(armed_bars) - 1,
                )
            if position <= armed_until_position:
                armed_mask[index] = True

    return armed_mask, event_mask


def build_session_breakdown_signals(
    *,
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    atr14_points: np.ndarray,
    time_real: np.ndarray,
    valid_mask: np.ndarray,
    spec: SessionBreakdownSpec | None = None,
) -> SessionBreakdownSignals:
    effective = spec or SessionBreakdownSpec()
    arrays = [close, high, low, atr14_points, time_real, valid_mask]
    lengths = {int(np.asarray(value).shape[0]) for value in arrays}
    if len(lengths) != 1:
        raise ValueError(f"session setup arrays must have equal length, got {sorted(lengths)}")
    local_minute, local_day = local_clock(time_real, effective.timezone)
    groups = day_groups(local_day, 0, int(np.asarray(close).shape[0]))
    context = strict_down_context(close, effective)
    signal, opening_low, opening_high = session_range_signal(
        close=close,
        high=high,
        low=low,
        minute=local_minute,
        groups=groups,
        start_minute=int(effective.start_minute),
        range_minutes=int(effective.range_minutes),
        trade_minutes=int(effective.trade_minutes),
        extra_mask=np.asarray(context["mask"], dtype=bool),
        min_range_bars=int(effective.expected_range_bars),
    )
    valid = np.asarray(valid_mask, dtype=bool)
    atr = np.asarray(atr14_points, dtype=np.float64)
    stop_points = np.maximum(
        float(effective.stop_atr_multiple) * atr,
        float(effective.min_stop_points),
    )
    signal &= valid & np.isfinite(stop_points)
    opening_low[~signal] = np.nan
    opening_high[~signal] = np.nan
    return SessionBreakdownSignals(
        signal_mask=signal,
        strict_down_mask=np.asarray(context["mask"], dtype=bool),
        local_minute=local_minute,
        local_day=local_day,
        opening_range_low=opening_low,
        opening_range_high=opening_high,
        h4_delta=np.asarray(context["h4_delta"], dtype=np.float64),
        d1_delta=np.asarray(context["d1_delta"], dtype=np.float64),
        sma_fast=np.asarray(context["sma_fast"], dtype=np.float64),
        sma_slow=np.asarray(context["sma_slow"], dtype=np.float64),
        stop_points=stop_points,
    )


def resolve_short_teacher_outcome(
    *,
    signal_index: int,
    open_price: np.ndarray,
    high: np.ndarray,
    close: np.ndarray,
    stop_points: float,
    max_hold_bars: int,
    point_size: float = 1.0,
) -> ShortTeacherOutcome:
    signal_index = int(signal_index)
    entry_index = signal_index + 1
    horizon = max(int(max_hold_bars), 1)
    final_index = signal_index + horizon
    n = int(np.asarray(close).shape[0])
    if entry_index >= n or final_index >= n:
        raise IndexError("teacher outcome extends beyond available bars")
    unit = max(float(point_size), 1e-12)
    entry_price = float(np.asarray(open_price)[entry_index])
    stop_distance_price = float(stop_points) * unit
    stop_price = entry_price + stop_distance_price
    exit_index = final_index
    exit_price = float(np.asarray(close)[final_index])
    reason = "horizon"
    gross_points = (entry_price - exit_price) / unit
    highs = np.asarray(high, dtype=np.float64)
    for offset in range(horizon):
        path_index = entry_index + offset
        if float(highs[path_index]) >= stop_price:
            exit_index = path_index
            exit_price = stop_price
            reason = "stop"
            gross_points = -float(stop_points)
            break
    return ShortTeacherOutcome(
        signal_index=signal_index,
        entry_index=entry_index,
        exit_index=exit_index,
        entry_price=entry_price,
        exit_price=exit_price,
        stop_price=stop_price,
        stop_points=float(stop_points),
        gross_points=float(gross_points),
        hold_bars=int(exit_index - entry_index + 1),
        reason=reason,
    )
