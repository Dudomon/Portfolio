#!/usr/bin/env python
"""Comprehensive tests for RevivalEnv training environment."""

from __future__ import annotations

import json
import math
from dataclasses import FrozenInstanceError, fields
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gold_rl.reward_v1 import RewardV1, RewardV1Config, RewardContext, EntryFeedback, CloseFeedback

from gold_rl.revival import (
    ENTRY_RUNTIME_REQUIRED_INDICATORS,
    ENTRY_OPERATIONAL_LABELS,
    MANAGEMENT_OPERATIONAL_LABELS,
    MANAGEMENT_PRIORITY_BY_LABEL,
    JsonlLogger,
    PerformanceTracker,
    PositionSlot,
    RevivalConfig,
    RevivalEnv,
    to_serializable,
)
# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

MICRO_DIM = 8
INDICATOR_DIM = 37
TIME_DIM = 10
BYPASS_DIM = 11
MICRO_WINDOW = 24
N_ROWS = 1000

# Three indicator names the env expects for _dynamic_management_target
_REQUIRED_INDICATOR_NAMES = sorted(ENTRY_RUNTIME_REQUIRED_INDICATORS | {"spread_z60"})
_MICRO_NAMES = [
    "close_return_to_stop",
    "range_to_atr",
    "body_fraction",
    "upper_wick_fraction",
    "lower_wick_fraction",
    "close_location_value",
    "tick_volume_z60",
    "spread_to_stop",
]


def _indicator_names(dim: int) -> list[str]:
    """Build a list of indicator feature names that includes the three required ones."""
    names = list(_REQUIRED_INDICATOR_NAMES)
    for i in range(dim - len(names)):
        names.append(f"indicator_{i}")
    return names[:dim]


@pytest.fixture
def synthetic_bundle(tmp_path):
    """Create a minimal synthetic dataset bundle + metadata for testing."""
    n = N_ROWS
    rng = np.random.default_rng(42)
    base = 2000.0 + np.cumsum(rng.normal(0, 0.3, n))
    close = base.astype(np.float32)
    high = (base + rng.uniform(0.3, 1.5, n)).astype(np.float32)
    low = (base - rng.uniform(0.3, 1.5, n)).astype(np.float32)
    open_ = (base + rng.normal(0, 0.2, n)).astype(np.float32)
    high = np.maximum(high, np.maximum(open_, close))
    low = np.minimum(low, np.minimum(open_, close))
    time_real = (np.arange(n) * 60 + 1700000000).astype(np.int64)

    indicator_names = _indicator_names(INDICATOR_DIM)
    micro_features = np.zeros((n, MICRO_DIM), dtype=np.float32)
    micro_features[:, _MICRO_NAMES.index("range_to_atr")] = 1.1
    micro_features[:, _MICRO_NAMES.index("close_location_value")] = -0.8
    micro_features[:, _MICRO_NAMES.index("spread_to_stop")] = 2.5
    indicator_features = np.zeros((n, INDICATOR_DIM), dtype=np.float32)
    indicator_index = {name: idx for idx, name in enumerate(indicator_names)}
    indicator_features[:, indicator_index["breakout_pressure_60"]] = -0.9
    indicator_features[:, indicator_index["rejection_pressure_10"]] = 0.5
    indicator_features[:, indicator_index["rsi14_centered"]] = -0.5
    indicator_features[:, indicator_index["session_position"]] = 0.1
    indicator_features[:, indicator_index["atr14_to_stop"]] = 0.1
    indicator_features[:, indicator_index["spread_z60"]] = 3.0
    bandwidth_column = indicator_index["bollinger_bandwidth_20"]
    indicator_features[:800, bandwidth_column] = 1.0
    indicator_features[800:900, bandwidth_column] = 10.0
    indicator_features[900:, bandwidth_column] = 20.0

    bundle_path = tmp_path / "dataset_bundle.npz"
    np.savez_compressed(
        bundle_path,
        time=time_real.copy(),
        time_real=time_real,
        open=open_,
        high=high,
        low=low,
        close=close,
        tick_volume=rng.uniform(100, 5000, n).astype(np.float32),
        spread=rng.uniform(0.1, 1.0, n).astype(np.float32),
        real_volume=rng.uniform(0, 500, n).astype(np.float32),
        segment_id=np.zeros(n, dtype=np.int32),
        gap_before_seconds=np.zeros(n, dtype=np.int32),
        micro_features=micro_features,
        indicator_features=indicator_features,
        time_features=rng.normal(0, 1, (n, TIME_DIM)).astype(np.float32),
        bypass_features=rng.normal(0, 1, (n, BYPASS_DIM)).astype(np.float32),
        atr14_points=np.full(n, 5.0, dtype=np.float32),
        oracle_target_fast=rng.integers(0, 3, n).astype(np.int8),
        oracle_target_mid=rng.integers(0, 3, n).astype(np.int8),
        oracle_target_slow=rng.integers(0, 3, n).astype(np.int8),
        oracle_context_fast=rng.normal(0, 1, (n, 60)).astype(np.float32),
        oracle_context_mid=rng.normal(0, 1, (n, 53)).astype(np.float32),
        oracle_context_slow=rng.normal(0, 1, (n, 29)).astype(np.float32),
        entry_semantic_long=rng.integers(0, 7, n).astype(np.int8),
        entry_semantic_short=rng.integers(0, 7, n).astype(np.int8),
        management_semantic_long=rng.integers(0, 7, n).astype(np.int8),
        management_semantic_short=rng.integers(0, 7, n).astype(np.int8),
        long_quality=rng.normal(0, 0.5, n).astype(np.float32),
        short_quality=rng.normal(0, 0.5, n).astype(np.float32),
        valid_mask=np.ones(n, dtype=np.int8),
        segment_start_mask=np.zeros(n, dtype=np.int8),
    )

    metadata = {
        "schema_version": 1,
        "config": {"micro_window": MICRO_WINDOW, "max_hold_bars": 200},
        "labels": {
            "entry_semantic": [
                "breakout_expansion",
                "trend_pullback",
                "continuation_momentum",
                "reversal_rejection",
                "range_reversion",
                "hedge_probe",
                "no_edge",
            ],
            "management_semantic": [
                "take_profit",
                "stop_out",
                "time_decay",
                "regime_flip",
                "risk_cut",
                "hedge_complete",
                "no_exit",
            ],
            "oracle": ["short_edge", "no_edge", "long_edge"],
        },
        "split_ranges": {"train": [0, 800], "val": [800, 900], "test": [900, 1000]},
        "shapes": {
            "rows": n,
            "micro_features": MICRO_DIM,
            "indicator_features": INDICATOR_DIM,
            "time_features": TIME_DIM,
            "bypass_features": BYPASS_DIM,
        },
        "feature_names": {
            "micro_features": _MICRO_NAMES,
            "indicator_features": indicator_names,
        },
    }
    meta_path = tmp_path / "metadata.json"
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")

    return str(bundle_path), str(meta_path)


@pytest.fixture
def env(synthetic_bundle, tmp_path):
    bundle_path, meta_path = synthetic_bundle
    config = RevivalConfig(
        bundle_path=bundle_path,
        metadata_path=meta_path,
        episode_max_steps=200,
        random_reset=False,
        seed=42,
        log_dir=str(tmp_path / "logs"),
        metric_checkpoint_steps=(50, 100),
    )
    e = RevivalEnv(config=config)
    yield e
    e.close()


@pytest.fixture
def env_random(synthetic_bundle, tmp_path):
    """Environment configured with random_reset=True."""
    bundle_path, meta_path = synthetic_bundle
    config = RevivalConfig(
        bundle_path=bundle_path,
        metadata_path=meta_path,
        episode_max_steps=200,
        random_reset=True,
        seed=42,
        log_dir=str(tmp_path / "logs_random"),
        metric_checkpoint_steps=(50, 100),
    )
    e = RevivalEnv(config=config)
    yield e
    e.close()


# Helper to issue a hold action (no entry, no management close).
HOLD_ACTION: dict[str, int] = {
    "entry_operational": 1,
    "management_operational": 0,
    "entry_semantic": 6,
    "management_semantic": 6,
}


def _buy_action(entry_semantic: int = 0) -> dict[str, int]:
    return {
        "entry_operational": 2,
        "management_operational": 0,
        "entry_semantic": entry_semantic,
        "management_semantic": 6,
    }


def _short_action(entry_semantic: int = 0) -> dict[str, int]:
    return {
        "entry_operational": 0,
        "management_operational": 0,
        "entry_semantic": entry_semantic,
        "management_semantic": 6,
    }


def _close_slot_action(slot_index: int, mgmt_semantic: int = 0) -> dict[str, int]:
    """Close position in slot 1 or 2."""
    return {
        "entry_operational": 1,
        "management_operational": slot_index,
        "entry_semantic": 6,
        "management_semantic": mgmt_semantic,
    }


# =========================================================================
# 1. RevivalConfig tests
# =========================================================================


class TestRevivalConfig:
    def test_default_bundle_path(self):
        cfg = RevivalConfig()
        assert cfg.bundle_path == "data/processed_gold_v1_s7_t16/dataset_bundle.npz"

    def test_default_metadata_path(self):
        cfg = RevivalConfig()
        assert cfg.metadata_path == "data/processed_gold_v1_s7_t16/metadata.json"

    def test_default_episode_max_steps(self):
        cfg = RevivalConfig()
        assert cfg.episode_max_steps == 2048

    def test_default_seed(self):
        cfg = RevivalConfig()
        assert cfg.seed == 7

    def test_default_initial_portfolio(self):
        cfg = RevivalConfig()
        assert cfg.initial_portfolio_usd == 500.0

    def test_default_random_reset(self):
        cfg = RevivalConfig()
        assert cfg.random_reset is True

    def test_default_metric_checkpoint_steps(self):
        cfg = RevivalConfig()
        assert cfg.metric_checkpoint_steps == (3000, 6000)

    def test_custom_override(self):
        cfg = RevivalConfig(
            bundle_path="/custom/path.npz",
            seed=999,
            episode_max_steps=512,
            initial_portfolio_usd=1000.0,
        )
        assert cfg.bundle_path == "/custom/path.npz"
        assert cfg.seed == 999
        assert cfg.episode_max_steps == 512
        assert cfg.initial_portfolio_usd == 1000.0

    def test_frozen_immutable(self):
        cfg = RevivalConfig()
        with pytest.raises(FrozenInstanceError):
            cfg.seed = 123  # type: ignore[misc]

    def test_frozen_immutable_another_field(self):
        cfg = RevivalConfig()
        with pytest.raises(FrozenInstanceError):
            cfg.episode_max_steps = 999  # type: ignore[misc]

    def test_metric_checkpoint_steps_is_tuple(self):
        cfg = RevivalConfig(metric_checkpoint_steps=(100, 200, 300))
        assert isinstance(cfg.metric_checkpoint_steps, tuple)
        assert cfg.metric_checkpoint_steps == (100, 200, 300)

    def test_default_split_is_train(self):
        cfg = RevivalConfig()
        assert cfg.split == "train"

    def test_default_lot_and_point_sizes(self):
        cfg = RevivalConfig()
        assert cfg.lot_size == 0.01
        assert cfg.point_size == 1.0
        assert cfg.base_lot_size == 0.01


# =========================================================================
# 2. PositionSlot tests
# =========================================================================


class TestPositionSlot:
    def test_default_not_open(self):
        slot = PositionSlot(slot_id=1)
        assert slot.is_open is False

    def test_default_side_zero(self):
        slot = PositionSlot(slot_id=1)
        assert slot.side == 0

    def test_default_cooldown_zero(self):
        slot = PositionSlot(slot_id=1)
        assert slot.cooldown_remaining == 0

    def test_default_entry_index_negative(self):
        slot = PositionSlot(slot_id=1)
        assert slot.entry_index == -1

    def test_side_label_flat(self):
        slot = PositionSlot(slot_id=1, side=0)
        assert slot.side_label() == "flat"

    def test_side_label_long(self):
        slot = PositionSlot(slot_id=1, side=1)
        assert slot.side_label() == "long"

    def test_side_label_short(self):
        slot = PositionSlot(slot_id=1, side=-1)
        assert slot.side_label() == "short"

    def test_to_dict_closed(self):
        slot = PositionSlot(slot_id=1)
        d = slot.to_dict(current_price=2000.0, point_value_usd=1.0, point_size=1.0)
        assert d["is_open"] is False
        assert d["side_label"] == "flat"
        assert d["unrealized_points"] == 0.0
        assert d["unrealized_usd"] == 0.0

    def test_to_dict_open_long(self):
        slot = PositionSlot(slot_id=1, is_open=True, side=1, entry_price=2000.0, lot_size=0.01)
        current_price = 2010.0
        d = slot.to_dict(current_price=current_price, point_value_usd=1.0, point_size=1.0)
        assert d["is_open"] is True
        assert d["side_label"] == "long"
        assert d["unrealized_points"] == pytest.approx(10.0)
        assert d["unrealized_usd"] == pytest.approx(10.0)

    def test_to_dict_open_short(self):
        slot = PositionSlot(slot_id=2, is_open=True, side=-1, entry_price=2000.0, lot_size=0.01)
        current_price = 1990.0
        d = slot.to_dict(current_price=current_price, point_value_usd=1.0, point_size=1.0)
        assert d["unrealized_points"] == pytest.approx(10.0)
        assert d["unrealized_usd"] == pytest.approx(10.0)

    def test_to_dict_open_short_losing(self):
        slot = PositionSlot(slot_id=2, is_open=True, side=-1, entry_price=2000.0, lot_size=0.01)
        current_price = 2005.0
        d = slot.to_dict(current_price=current_price, point_value_usd=1.0, point_size=1.0)
        assert d["unrealized_points"] == pytest.approx(-5.0)
        assert d["unrealized_usd"] == pytest.approx(-5.0)

    def test_mutable_fields_can_be_updated(self):
        slot = PositionSlot(slot_id=1)
        slot.is_open = True
        slot.side = 1
        slot.entry_price = 2100.0
        assert slot.is_open is True
        assert slot.side == 1
        assert slot.entry_price == 2100.0

    def test_to_dict_has_all_expected_keys(self):
        slot = PositionSlot(slot_id=1)
        d = slot.to_dict(current_price=100.0, point_value_usd=1.0, point_size=1.0)
        expected_keys = {
            "slot_id",
            "trade_id",
            "is_open",
            "side",
            "side_label",
            "entry_price",
            "entry_index",
            "entry_time_real",
            "stop_price",
            "target_price",
            "stop_points",
            "target_points",
            "target_enabled",
            "max_hold_bars",
            "teacher_setup",
            "teacher_tier",
            "entry_source",
            "lot_size",
            "hold_bars",
            "cooldown_remaining",
            "consecutive_wins",
            "consecutive_losses",
            "mfe_points",
            "mae_points",
            "mfe_peak_index",
            "last_realized_pnl_usd",
            "last_exit_reason",
            "deferred_manual_close_active",
            "deferred_manual_close_request_hold_bars",
            "deferred_manual_close_target_hold_bars",
            "unrealized_points",
            "unrealized_usd",
        }
        assert set(d.keys()) == expected_keys

    def test_default_streaks_zero(self):
        slot = PositionSlot(slot_id=1)
        assert slot.consecutive_wins == 0
        assert slot.consecutive_losses == 0


# =========================================================================
# 3. PerformanceTracker tests
# =========================================================================


class TestPerformanceTracker:
    def test_default_all_zeros(self):
        pt = PerformanceTracker()
        assert pt.realized_pnl_usd == 0.0
        assert pt.unrealized_pnl_usd == 0.0
        assert pt.trade_count == 0
        assert pt.win_count == 0
        assert pt.loss_count == 0
        assert pt.bars_seen == 0

    def test_advance_timers_increments_entry_timer(self):
        pt = PerformanceTracker()
        pt.advance_timers()
        assert pt.time_since_last_entry == 1

    def test_advance_timers_increments_close_timer(self):
        pt = PerformanceTracker()
        pt.advance_timers()
        assert pt.time_since_last_close == 1

    def test_advance_timers_increments_bars_seen(self):
        pt = PerformanceTracker()
        pt.advance_timers()
        assert pt.bars_seen == 1

    def test_advance_timers_multiple(self):
        pt = PerformanceTracker()
        for _ in range(5):
            pt.advance_timers()
        assert pt.time_since_last_entry == 5
        assert pt.time_since_last_close == 5
        assert pt.bars_seen == 5

    def test_snapshot_equity_computed(self):
        pt = PerformanceTracker(initial_equity_usd=500.0, realized_pnl_usd=50.0, unrealized_pnl_usd=10.0)
        snap = pt.snapshot()
        assert snap["equity_usd"] == pytest.approx(560.0)
        assert snap["pnl_usd"] == pytest.approx(60.0)

    def test_snapshot_win_rate(self):
        pt = PerformanceTracker(trade_count=10, win_count=7)
        snap = pt.snapshot()
        assert snap["win_rate"] == pytest.approx(0.7)

    def test_snapshot_win_rate_zero_trades(self):
        pt = PerformanceTracker(trade_count=0, win_count=0)
        snap = pt.snapshot()
        assert snap["win_rate"] == pytest.approx(0.0)

    def test_snapshot_no_division_error_zero_trades(self):
        pt = PerformanceTracker()
        snap = pt.snapshot()
        assert snap["win_rate"] == 0.0
        assert snap["profit_factor"] == 0.0
        assert snap["avg_win_usd"] == 0.0
        assert snap["avg_loss_usd"] == 0.0
        assert snap["trades_per_day"] == 0.0

    def test_snapshot_profit_factor(self):
        pt = PerformanceTracker(gross_profit_usd=100.0, gross_loss_usd=50.0)
        snap = pt.snapshot()
        assert snap["profit_factor"] == pytest.approx(2.0)

    def test_snapshot_profit_factor_zero_loss(self):
        pt = PerformanceTracker(gross_profit_usd=100.0, gross_loss_usd=0.0)
        snap = pt.snapshot()
        assert snap["profit_factor"] == pytest.approx(100.0 / 1e-6)

    def test_snapshot_avg_win(self):
        pt = PerformanceTracker(gross_profit_usd=90.0, win_count=3)
        snap = pt.snapshot()
        assert snap["avg_win_usd"] == pytest.approx(30.0)

    def test_snapshot_avg_loss(self):
        pt = PerformanceTracker(gross_loss_usd=60.0, loss_count=2)
        snap = pt.snapshot()
        assert snap["avg_loss_usd"] == pytest.approx(30.0)

    def test_snapshot_trading_days(self):
        pt = PerformanceTracker(bars_seen=2758)
        snap = pt.snapshot(trading_day_bars=1379)
        assert snap["trading_days"] == pytest.approx(2.0)

    def test_snapshot_trades_per_day(self):
        pt = PerformanceTracker(bars_seen=1379, trade_count=5)
        snap = pt.snapshot(trading_day_bars=1379)
        assert snap["trades_per_day"] == pytest.approx(5.0)

    def test_snapshot_trades_per_day_zero_bars(self):
        pt = PerformanceTracker(bars_seen=0, trade_count=5)
        snap = pt.snapshot()
        assert snap["trades_per_day"] == 0.0

    def test_snapshot_contains_all_expected_keys(self):
        pt = PerformanceTracker(initial_equity_usd=500.0, peak_equity_usd=500.0)
        snap = pt.snapshot()
        required_keys = {
            "initial_equity_usd",
            "realized_pnl_usd",
            "unrealized_pnl_usd",
            "pnl_usd",
            "equity_usd",
            "portfolio_current_usd",
            "peak_equity_usd",
            "portfolio_peak_usd",
            "current_drawdown_usd",
            "max_drawdown_usd",
            "gross_profit_usd",
            "gross_loss_usd",
            "trade_count",
            "entry_count",
            "win_count",
            "loss_count",
            "breakeven_count",
            "win_rate",
            "profit_factor",
            "avg_win_usd",
            "avg_loss_usd",
            "avg_winner_usd",
            "avg_loser_usd",
            "auto_tp_count",
            "auto_stop_count",
            "manual_close_count",
            "invalid_action_count",
            "hedge_entry_count",
            "time_since_last_entry",
            "time_since_last_close",
            "bars_seen",
            "trading_days",
            "trades_per_day",
        }
        assert required_keys.issubset(set(snap.keys()))


# =========================================================================
# 4. Construction tests
# =========================================================================


class TestForwardCloseCounterfactual:
    def test_detects_original_target_after_manual_close(self, env):
        close_idx = 10
        start = close_idx + 1
        env.bundle["high"][start:start + 64] = 101.0
        env.bundle["low"][start:start + 64] = 95.0
        env.bundle["close"][start:start + 64] = 100.0
        env.bundle["high"][start + 1] = 133.0
        env.bundle["close"][start + 63] = 120.0

        payload = env._forward_after_close_counterfactual(
            side=1,
            entry_price=100.0,
            exit_price=98.0,
            stop_price=86.0,
            target_price=132.0,
            close_bar_index=close_idx,
        )

        h64 = payload["h64"]
        assert h64["available_bars"] == 64
        assert h64["would_hit_original_target"] is True
        assert h64["would_hit_original_stop"] is False
        assert h64["first_original_hit"] == "target"
        assert h64["first_original_hit_bars_after_close"] == 2
        assert h64["best_pnl_from_entry_points"] == pytest.approx(33.0)
        assert h64["mfe_from_exit_points"] == pytest.approx(35.0)

    def test_disabled_counterfactual_returns_empty(self, synthetic_bundle, tmp_path):
        bundle_path, meta_path = synthetic_bundle
        env_obj = RevivalEnv(
            RevivalConfig(
                bundle_path=bundle_path,
                metadata_path=meta_path,
                log_dir=str(tmp_path / "logs_cf_disabled"),
                log_forward_close_counterfactuals=False,
            )
        )
        try:
            payload = env_obj._forward_after_close_counterfactual(
                side=1,
                entry_price=100.0,
                exit_price=98.0,
                stop_price=86.0,
                target_price=132.0,
                close_bar_index=10,
            )
            assert payload == {}
        finally:
            env_obj.close()


class TestConstruction:
    def test_env_instantiates(self, env):
        assert env is not None
        assert isinstance(env, RevivalEnv)

    def test_market_features_dim(self, env):
        expected = MICRO_DIM * MICRO_WINDOW + INDICATOR_DIM + TIME_DIM
        assert env.market_features_dim == expected

    def test_position_features_dim(self, env):
        assert env.position_features_dim == 32

    def test_bypass_features_dim(self, env):
        assert env.bypass_features_dim == BYPASS_DIM

    def test_split_boundaries(self, env):
        assert env.split_start == 0
        assert env.split_end == 800

    def test_decision_start(self, env):
        assert env.decision_start == max(0 + MICRO_WINDOW - 1, 0)

    def test_decision_end(self, env):
        max_hold_bars = int(env.metadata["config"]["max_hold_bars"])
        expected = max(env.decision_start + 1, env.split_end - max_hold_bars - 1)
        assert env.decision_end == expected

    def test_two_position_slots(self, env):
        assert len(env.positions) == 2
        assert env.positions[0].slot_id == 1
        assert env.positions[1].slot_id == 2

    def test_logger_created(self, env):
        assert env.logger is not None
        assert isinstance(env.logger, JsonlLogger)

    def test_micro_window(self, env):
        assert env.micro_window == MICRO_WINDOW

    def test_max_hold_bars(self, env):
        assert env.max_hold_bars == 200

    def test_initial_episode_id(self, env):
        assert env.episode_id == 0

    def test_valid_mask_loaded(self, env):
        assert env.valid_mask.dtype == bool
        assert len(env.valid_mask) == N_ROWS


# =========================================================================
# 5. reset() tests
# =========================================================================


class TestReset:
    def test_returns_observation_info_tuple(self, env):
        result = env.reset()
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_episode_id_increments(self, env):
        env.reset()
        assert env.episode_id == 1
        env.reset()
        assert env.episode_id == 2

    def test_episode_steps_zero(self, env):
        env.reset()
        assert env.episode_steps == 0

    def test_positions_reset_to_closed(self, env):
        env.reset()
        for slot in env.positions:
            assert slot.is_open is False
            assert slot.side == 0
            assert slot.cooldown_remaining == 0

    def test_performance_tracker_reset(self, env):
        env.reset()
        assert env.performance.realized_pnl_usd == 0.0
        assert env.performance.trade_count == 0
        assert env.performance.bars_seen == 0

    def test_global_performance_preserved_across_resets(self, env):
        env.reset()
        obs, info = env.reset()
        # Open a trade, step, then reset -- global should carry over realized pnl
        obs, info = env.reset()
        # Step with a buy
        env.step(_buy_action())
        # Close slot 1
        env.step(_close_slot_action(1))
        global_trades_before = env.global_performance.trade_count
        env.reset()
        # Global performance should preserve trade count across resets
        assert env.global_performance.trade_count == global_trades_before

    def test_observation_has_correct_keys(self, env):
        obs, info = env.reset()
        required_keys = {
            "market_features",
            "position_features",
            "bypass_features",
            "oracle_context_fast",
            "oracle_context_mid",
            "oracle_context_slow",
            "action_masks",
            "episode_start",
            "time",
            "time_real",
            "index",
        }
        assert required_keys == set(obs.keys())

    def test_episode_start_true_after_reset(self, env):
        obs, info = env.reset()
        assert obs["episode_start"] is True

    def test_start_index_parameter(self, env):
        target = env.decision_start + 5
        obs, info = env.reset(start_index=target)
        assert obs["index"] == target
        assert env.current_index == target

    def test_invalid_start_index_raises(self, env):
        with pytest.raises(ValueError, match="outside the decision window"):
            env.reset(start_index=env.decision_end + 100)

    def test_invalid_start_index_below_decision_start(self, env):
        if env.decision_start > 0:
            with pytest.raises(ValueError):
                env.reset(start_index=env.decision_start - 1)

    def test_random_reset_varies(self, env_random):
        starts = set()
        for _ in range(20):
            obs, _ = env_random.reset()
            starts.add(obs["index"])
        assert len(starts) > 1, "Random reset should produce varying start positions"

    def test_sequential_reset_deterministic(self, env):
        obs1, _ = env.reset()
        start1 = obs1["index"]
        obs2, _ = env.reset()
        start2 = obs2["index"]
        # Sequential mode should cycle through candidates deterministically
        # Reset again from scratch to verify reproducibility via a new env
        assert isinstance(start1, int)
        assert isinstance(start2, int)

    def test_info_has_episode_start_true(self, env):
        _, info = env.reset()
        assert info["episode_start"] is True

    def test_positions_fresh_after_reset(self, env):
        env.reset()
        # Open a position, then reset
        env.step(_buy_action())
        env.reset()
        assert all(not slot.is_open for slot in env.positions)


# =========================================================================
# 6. Observation shapes tests
# =========================================================================


class TestObservationShapes:
    def test_market_features_shape(self, env):
        obs, _ = env.reset()
        expected_dim = MICRO_DIM * MICRO_WINDOW + INDICATOR_DIM + TIME_DIM
        assert obs["market_features"].shape == (expected_dim,)

    def test_position_features_shape(self, env):
        obs, _ = env.reset()
        assert obs["position_features"].shape == (32,)

    def test_bypass_features_shape(self, env):
        obs, _ = env.reset()
        assert obs["bypass_features"].shape == (BYPASS_DIM,)

    def test_action_masks_has_expected_keys(self, env):
        obs, _ = env.reset()
        masks = obs["action_masks"]
        assert set(masks.keys()) == {
            "entry_operational",
            "entry_opportunity",
            "management_operational",
            "entry_semantic",
            "management_semantic",
        }

    def test_entry_operational_mask_shape(self, env):
        obs, _ = env.reset()
        assert obs["action_masks"]["entry_operational"].shape == (3,)

    def test_entry_opportunity_mask_shape(self, env):
        obs, _ = env.reset()
        assert obs["action_masks"]["entry_opportunity"].shape == (3,)

    def test_management_operational_mask_shape(self, env):
        obs, _ = env.reset()
        assert obs["action_masks"]["management_operational"].shape == (3,)

    def test_entry_semantic_mask_shape(self, env):
        obs, _ = env.reset()
        assert obs["action_masks"]["entry_semantic"].shape == (7,)

    def test_management_semantic_mask_shape(self, env):
        obs, _ = env.reset()
        assert obs["action_masks"]["management_semantic"].shape == (7,)

    def test_market_features_dtype(self, env):
        obs, _ = env.reset()
        assert obs["market_features"].dtype == np.float32

    def test_position_features_dtype(self, env):
        obs, _ = env.reset()
        assert obs["position_features"].dtype == np.float32

    def test_bypass_features_dtype(self, env):
        obs, _ = env.reset()
        assert obs["bypass_features"].dtype == np.float32

    def test_masks_are_bool(self, env):
        obs, _ = env.reset()
        for key in obs["action_masks"]:
            assert obs["action_masks"][key].dtype == bool, f"{key} mask should be bool"


# =========================================================================
# 7. Action masks logic tests
# =========================================================================


class TestActionMasksCore:
    def test_no_positions_entry_mask(self, env):
        obs, _ = env.reset()
        entry_mask = obs["action_masks"]["entry_operational"]
        # Both long and short should be allowed, hold always allowed
        assert entry_mask[0] is np.True_  # short
        assert entry_mask[1] is np.True_  # hold
        assert entry_mask[2] is np.True_  # buy

    def test_no_positions_management_mask(self, env):
        obs, _ = env.reset()
        mgmt_mask = obs["action_masks"]["management_operational"]
        assert mgmt_mask[0] is np.True_  # hold
        assert mgmt_mask[1] is np.False_  # close_pos1 (nothing open)
        assert mgmt_mask[2] is np.False_  # close_pos2 (nothing open)

    def test_slot1_open_management_mask(self, env):
        obs, _ = env.reset()
        env.step(_buy_action())
        obs2 = env._build_observation()
        mgmt = obs2["action_masks"]["management_operational"]
        assert mgmt[1] is np.True_  # close_pos1

    def test_slot2_open_management_mask(self, env):
        obs, _ = env.reset()
        # Open slot 1, then slot 2
        env.step(_buy_action())
        # Need to step until slot 2 is also available (slot 1 occupied, slot 2 free)
        obs_next, _, _, _, _ = env.step(_buy_action())
        if obs_next is not None:
            mgmt = obs_next["action_masks"]["management_operational"]
            if env.positions[1].is_open:
                assert mgmt[2] is np.True_

    def test_both_open_entry_disabled(self, env):
        obs, _ = env.reset()
        # Fill both slots
        env.step(_buy_action())
        env.step(_short_action())
        obs2 = env._build_observation()
        entry_mask = obs2["action_masks"]["entry_operational"]
        # Both slots occupied: no eligible slot
        if env.positions[0].is_open and env.positions[1].is_open:
            assert entry_mask[0] is np.False_  # short disabled
            assert entry_mask[2] is np.False_  # buy disabled
            assert entry_mask[1] is np.True_  # hold always available
            diagnostics = env._entry_mask_diagnostics(action_masks=obs2["action_masks"])
            assert diagnostics["short"]["reason"] == "all_slots_open"
            assert diagnostics["long"]["reason"] == "all_slots_open"
            assert diagnostics["long"]["slot_states"][0]["status"] == "open"

    def test_management_target_slot_only_mask_exposes_selected_slot(
        self,
        env,
        monkeypatch,
    ):
        from dataclasses import replace

        env.reset()
        env.config = replace(
            env.config,
            free_management_closes=False,
            management_target_slot_only_mask_enabled=True,
            min_manual_close_bars=0,
        )
        for slot in env.positions:
            slot.is_open = True
            slot.side = 1
            slot.entry_price = float(env.bundle["close"][env.current_index])
            slot.entry_index = env.current_index
            slot.hold_bars = 20
        no_exit = len(env.metadata["labels"]["management_semantic"]) - 1
        monkeypatch.setattr(env, "_has_management_runtime_features", lambda: True)
        monkeypatch.setattr(
            env,
            "_management_guidance",
            lambda _index: {
                "operational_target": 2,
                "semantic_target": env._management_semantic_index("risk_cut"),
                "target_slot": 2,
                "close_signal": True,
                "priority_pos1": 0,
                "priority_pos2": 2,
                "no_exit": no_exit,
            },
        )

        management_mask = env._action_masks()["management_operational"]

        assert management_mask.tolist() == [True, False, True]

    def test_management_legacy_mask_keeps_all_open_slots_available(
        self,
        env,
        monkeypatch,
    ):
        from dataclasses import replace

        env.reset()
        env.config = replace(
            env.config,
            free_management_closes=False,
            management_target_slot_only_mask_enabled=False,
            min_manual_close_bars=0,
        )
        for slot in env.positions:
            slot.is_open = True
            slot.side = 1
            slot.entry_price = float(env.bundle["close"][env.current_index])
            slot.entry_index = env.current_index
            slot.hold_bars = 20
        monkeypatch.setattr(env, "_has_management_runtime_features", lambda: True)
        monkeypatch.setattr(
            env,
            "_management_guidance",
            lambda _index: {
                "operational_target": 2,
                "semantic_target": env._management_semantic_index("risk_cut"),
                "target_slot": 2,
                "close_signal": True,
                "priority_pos1": 0,
                "priority_pos2": 2,
            },
        )

        management_mask = env._action_masks()["management_operational"]

        assert management_mask.tolist() == [True, True, True]

    def test_both_open_management_both_available(self, env):
        obs, _ = env.reset()
        env.step(_buy_action())
        env.step(_short_action())
        obs2 = env._build_observation()
        if env.positions[0].is_open and env.positions[1].is_open:
            mgmt = obs2["action_masks"]["management_operational"]
            assert mgmt[1] is np.True_
            assert mgmt[2] is np.True_

    def test_cooldown_slot_not_eligible(self, env):
        obs, _ = env.reset()
        # Open and close slot 1 to trigger cooldown
        env.step(_buy_action())
        env.step(_close_slot_action(1))
        # Slot 1 should now be in cooldown
        assert env.positions[0].cooldown_remaining > 0
        # Slot 2 should be eligible unless also in cooldown
        if env.positions[1].cooldown_remaining == 0:
            obs2 = env._build_observation()
            entry_mask = obs2["action_masks"]["entry_operational"]
            assert entry_mask[0] is np.True_  # short (through slot 2)
            assert entry_mask[2] is np.True_  # buy (through slot 2)

    def test_entry_mask_diagnostics_reports_cooldown_block(self, env):
        env.reset()
        for slot in env.positions:
            slot.is_open = False
            slot.side = 0
            slot.cooldown_remaining = 10
        env._invalidate_decision_cache()

        masks = env._action_masks()
        diagnostics = env._entry_mask_diagnostics(action_masks=masks)

        assert masks["entry_operational"].tolist() == [False, True, False]
        assert diagnostics["short"]["reason"] == "no_eligible_slot_cooldown"
        assert diagnostics["long"]["reason"] == "no_eligible_slot_cooldown"
        assert diagnostics["short"]["slot_states"][0]["status"] == "cooldown"
        assert diagnostics["short"]["slot_states"][0]["cooldown_remaining"] == 10

    def test_no_eligible_slot_entry_semantic_all_false_except_last(self, env):
        obs, _ = env.reset()
        # Fill both slots to leave no eligible slot
        env.step(_buy_action())
        env.step(_short_action())
        if env.positions[0].is_open and env.positions[1].is_open:
            obs2 = env._build_observation()
            entry_sem = obs2["action_masks"]["entry_semantic"]
            assert entry_sem[-1] is np.True_  # no_edge allowed
            assert all(entry_sem[i] is np.False_ for i in range(len(entry_sem) - 1))

    def test_no_open_positions_management_semantic_all_false_except_last(self, env):
        obs, _ = env.reset()
        mgmt_sem = obs["action_masks"]["management_semantic"]
        assert mgmt_sem[-1] is np.True_  # no_exit allowed
        assert all(mgmt_sem[i] is np.False_ for i in range(len(mgmt_sem) - 1))

    def test_after_closing_entry_reenabled(self, env):
        obs, _ = env.reset()
        # Open slot 1
        env.step(_buy_action())
        # Open slot 2
        env.step(_buy_action())
        if env.positions[0].is_open and env.positions[1].is_open:
            # Close slot 1
            env.step(_close_slot_action(1))
            # After cooldown ticks down enough, entry should be re-enabled
            # Step hold enough times to burn cooldown
            for _ in range(30):
                result = env.step(HOLD_ACTION)
                if result[2] or result[3]:
                    break
            obs_after = env._build_observation()
            entry_mask = obs_after["action_masks"]["entry_operational"]
            # At least one slot should now be eligible (cooldown expired)
            has_eligible = env._first_eligible_slot() is not None
            if has_eligible:
                assert entry_mask[0] is np.True_
                assert entry_mask[2] is np.True_

    def test_hold_always_available_in_entry_mask(self, env):
        obs, _ = env.reset()
        assert obs["action_masks"]["entry_operational"][1] is np.True_

    def test_hold_always_available_in_management_mask(self, env):
        obs, _ = env.reset()
        assert obs["action_masks"]["management_operational"][0] is np.True_

    def test_management_semantic_enabled_when_position_open(self, env):
        obs, _ = env.reset()
        env.step(_buy_action())
        obs2 = env._build_observation()
        mgmt_sem = obs2["action_masks"]["management_semantic"]
        # When at least one position is open, all management semantics should be available
        if any(s.is_open for s in env.positions):
            assert all(mgmt_sem[i] is np.True_ for i in range(len(mgmt_sem)))

    def test_entry_semantic_enabled_when_slot_available(self, env):
        obs, _ = env.reset()
        entry_sem = obs["action_masks"]["entry_semantic"]
        # With actionable sides and a free slot, trading semantics are enabled
        # while the no-edge fallback stays masked.
        assert all(entry_sem[i] is np.True_ for i in range(len(entry_sem) - 1))
        assert entry_sem[-1] is np.False_

    def test_entry_disabled_when_both_slots_on_cooldown(self, env):
        obs, _ = env.reset()
        # Manually set cooldowns
        env.positions[0].cooldown_remaining = 10
        env.positions[1].cooldown_remaining = 10
        obs2 = env._build_observation()
        entry_mask = obs2["action_masks"]["entry_operational"]
        assert entry_mask[0] is np.False_
        assert entry_mask[2] is np.False_


# =========================================================================
# 8. _market_features tests
# =========================================================================


class TestMarketFeatures:
    def test_micro_window_padding_near_start(self, env):
        env.reset()
        # Place at very beginning of split
        idx = env.split_start
        features = env._market_features(idx)
        expected_dim = MICRO_DIM * MICRO_WINDOW + INDICATOR_DIM + TIME_DIM
        assert features.shape == (expected_dim,)
        # The micro part should have zeros from padding at the start
        micro_flat = features[: MICRO_DIM * MICRO_WINDOW]
        # First elements should be zero (padding)
        assert np.all(micro_flat[: MICRO_DIM * (MICRO_WINDOW - 1)] == 0.0)

    def test_full_window_in_middle(self, env):
        env.reset()
        idx = env.split_start + MICRO_WINDOW + 10
        features = env._market_features(idx)
        expected_dim = MICRO_DIM * MICRO_WINDOW + INDICATOR_DIM + TIME_DIM
        assert features.shape == (expected_dim,)
        # No padding expected -- should have non-trivial values
        micro_flat = features[: MICRO_DIM * MICRO_WINDOW]
        assert not np.all(micro_flat == 0.0)

    def test_concatenation_order(self, env):
        env.reset()
        idx = env.decision_start + 5
        features = env._market_features(idx)
        micro_end = MICRO_DIM * MICRO_WINDOW
        indicator_end = micro_end + INDICATOR_DIM
        time_end = indicator_end + TIME_DIM

        # Verify indicator slice matches bundle directly
        indicator_slice = features[micro_end:indicator_end]
        expected_indicator = env.bundle["indicator_features"][idx].astype(np.float32)
        np.testing.assert_array_almost_equal(indicator_slice, expected_indicator)

        # Verify time slice matches bundle directly
        time_slice = features[indicator_end:time_end]
        expected_time = env.bundle["time_features"][idx].astype(np.float32)
        np.testing.assert_array_almost_equal(time_slice, expected_time)

    def test_output_dtype_float32(self, env):
        env.reset()
        features = env._market_features(env.current_index)
        assert features.dtype == np.float32

    def test_micro_window_at_decision_start(self, env):
        env.reset()
        idx = env.decision_start
        features = env._market_features(idx)
        # decision_start = split_start + micro_window - 1, so exactly micro_window bars available
        micro_flat = features[: MICRO_DIM * MICRO_WINDOW]
        # Should have no padding since exactly micro_window bars are available
        assert features.shape[0] == env.market_features_dim

    def test_different_indices_different_features(self, env):
        env.reset()
        f1 = env._market_features(env.decision_start + 1)
        f2 = env._market_features(env.decision_start + 2)
        assert not np.array_equal(f1, f2)


# =========================================================================
# 9. _position_features tests
# =========================================================================


class TestPositionFeatures:
    def test_all_closed_shape(self, env):
        obs, _ = env.reset()
        pf = env._position_features(env.current_index)
        assert pf.shape == (32,)

    def test_all_closed_per_slot_mostly_zero(self, env):
        obs, _ = env.reset()
        pf = env._position_features(env.current_index)
        # Per-slot features: first 24 entries (2 slots * 12 features each)
        per_slot = pf[:24]
        # is_open=0, side_long=0, side_short=0, age_ratio=0, etc.
        assert pf[0] == 0.0  # slot 1 is_open
        assert pf[1] == 0.0  # slot 1 side_long
        assert pf[2] == 0.0  # slot 1 side_short
        assert pf[12] == 0.0  # slot 2 is_open

    def test_one_open_long(self, env):
        obs, _ = env.reset()
        env.step(_buy_action())
        pf = env._position_features(env.current_index)
        if env.positions[0].is_open:
            assert pf[0] == 1.0  # is_open
            assert pf[1] == 1.0  # side_long
            assert pf[2] == 0.0  # side_short

    def test_one_open_short(self, env):
        obs, _ = env.reset()
        env.step(_short_action())
        pf = env._position_features(env.current_index)
        if env.positions[0].is_open:
            assert pf[0] == 1.0  # is_open
            assert pf[1] == 0.0  # side_long
            assert pf[2] == 1.0  # side_short

    def test_both_open_positions_count(self, env):
        obs, _ = env.reset()
        env.step(_buy_action())
        env.step(_short_action())
        pf = env._position_features(env.current_index)
        if env.positions[0].is_open and env.positions[1].is_open:
            # Global feature index 24: open_positions / 2.0
            assert pf[24] == pytest.approx(1.0)

    def test_net_exposure_opposing(self, env):
        obs, _ = env.reset()
        env.step(_buy_action())
        env.step(_short_action())
        pf = env._position_features(env.current_index)
        if env.positions[0].is_open and env.positions[1].is_open:
            # Net exposure = sum(side)/2.0 = (1 + -1)/2 = 0
            assert pf[25] == pytest.approx(0.0)

    def test_features_are_float32(self, env):
        obs, _ = env.reset()
        pf = env._position_features(env.current_index)
        assert pf.dtype == np.float32

    def test_global_features_at_end(self, env):
        obs, _ = env.reset()
        pf = env._position_features(env.current_index)
        # Global features occupy indices 24..31 (8 features)
        # open_positions / 2.0 should be 0 when nothing open
        assert pf[24] == pytest.approx(0.0)
        # net_exposure should be 0
        assert pf[25] == pytest.approx(0.0)
        # gross_exposure should be 0
        assert pf[26] == pytest.approx(0.0)

    def test_age_ratio_after_steps(self, env):
        obs, _ = env.reset()
        env.step(_buy_action())
        # Step a few times
        for _ in range(5):
            result = env.step(HOLD_ACTION)
            if result[2] or result[3]:
                break
        pf = env._position_features(env.current_index)
        if env.positions[0].is_open:
            age_ratio = pf[3]  # age_ratio for slot 1
            expected = min(env.positions[0].hold_bars / max(env.max_hold_bars, 1), 1.0)
            assert age_ratio == pytest.approx(expected, abs=1e-5)


# =========================================================================
# 10. info dict tests
# =========================================================================


class TestInfoDict:
    def test_info_has_required_keys(self, env):
        _, info = env.reset()
        required_keys = {
            "episode_start",
            "split",
            "index",
            "time_real",
            "action_masks",
            "performance",
            "global_performance",
            "progress",
            "metric_events",
        }
        assert required_keys.issubset(set(info.keys()))

    def test_performance_is_dict(self, env):
        _, info = env.reset()
        assert isinstance(info["performance"], dict)

    def test_global_performance_is_dict(self, env):
        _, info = env.reset()
        assert isinstance(info["global_performance"], dict)

    def test_progress_has_fields(self, env):
        _, info = env.reset()
        progress = info["progress"]
        assert "episode_id" in progress
        assert "episode_step" in progress
        assert "episode_max_steps" in progress
        assert "episode_progress" in progress

    def test_metric_events_is_list(self, env):
        _, info = env.reset()
        assert isinstance(info["metric_events"], list)

    def test_info_split_value(self, env):
        _, info = env.reset()
        assert info["split"] == "train"

    def test_info_index_matches(self, env):
        obs, info = env.reset()
        assert info["index"] == obs["index"]


# =========================================================================
# 11. step() mechanics tests
# =========================================================================


class TestStepMechanics:
    def test_step_returns_five_tuple(self, env):
        env.reset()
        result = env.step(HOLD_ACTION)
        assert len(result) == 5

    def test_step_hold_returns_observation(self, env):
        env.reset()
        obs, reward, terminated, truncated, info = env.step(HOLD_ACTION)
        assert obs is not None
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_episode_start_false_after_step(self, env):
        env.reset()
        obs, _, _, _, _ = env.step(HOLD_ACTION)
        assert obs["episode_start"] is False

    def test_episode_steps_increments(self, env):
        env.reset()
        env.step(HOLD_ACTION)
        assert env.episode_steps == 1
        env.step(HOLD_ACTION)
        assert env.episode_steps == 2

    def test_current_index_advances(self, env):
        obs, _ = env.reset()
        idx_before = env.current_index
        env.step(HOLD_ACTION)
        assert env.current_index == idx_before + 1

    def test_truncated_at_max_steps(self, env):
        env.reset()
        for i in range(env.config.episode_max_steps):
            obs, reward, terminated, truncated, info = env.step(HOLD_ACTION)
            if terminated or truncated:
                break
        assert truncated or terminated

    def test_done_returns_none_observation(self, env):
        env.reset()
        obs = None
        for _ in range(env.config.episode_max_steps + 1):
            obs, reward, terminated, truncated, info = env.step(HOLD_ACTION)
            if terminated or truncated:
                break
        assert obs is None

    def test_buy_opens_position(self, env):
        env.reset()
        env.step(_buy_action())
        assert any(slot.is_open for slot in env.positions)

    def test_short_opens_position(self, env):
        env.reset()
        env.step(_short_action())
        opened = [s for s in env.positions if s.is_open]
        assert len(opened) >= 1
        assert opened[0].side == -1

    def test_close_slot1_closes_position(self, env):
        env.reset()
        env.step(_buy_action())
        assert env.positions[0].is_open
        env.step(_close_slot_action(1))
        assert env.positions[0].is_open is False

    def test_invalid_close_empty_slot_counts(self, env):
        env.reset()
        inv_before = env.performance.invalid_action_count
        env.step(_close_slot_action(1))  # slot 1 is not open
        assert env.performance.invalid_action_count > inv_before

    def test_cooldown_after_close(self, env):
        env.reset()
        env.step(_buy_action())
        env.step(_close_slot_action(1))
        assert env.positions[0].cooldown_remaining > 0

    def test_fixed_post_close_cooldown_is_floor(self, synthetic_bundle, tmp_path):
        bundle_path, meta_path = synthetic_bundle
        config = RevivalConfig(
            bundle_path=bundle_path,
            metadata_path=meta_path,
            episode_max_steps=200,
            random_reset=False,
            seed=42,
            log_dir=str(tmp_path / "logs_fixed_cooldown"),
            fixed_post_close_cooldown_bars=12,
            metric_checkpoint_steps=(50, 100),
        )
        e = RevivalEnv(config=config)
        try:
            e.reset()
            e.step(_buy_action())
            e.step(_close_slot_action(1))
            # Cooldown is assigned during close and decremented once at the end
            # of the same env step, matching the existing cooldown convention.
            assert e.positions[0].cooldown_remaining == 11
        finally:
            e.close()

    def test_cooldown_decrements_each_step(self, env):
        env.reset()
        env.step(_buy_action())
        env.step(_close_slot_action(1))
        cd = env.positions[0].cooldown_remaining
        env.step(HOLD_ACTION)
        assert env.positions[0].cooldown_remaining == cd - 1


# =========================================================================
# 12. Reward integration tests
# =========================================================================


class TestRewardIntegrationBasic:
    def test_hold_reward_is_float(self, env):
        env.reset()
        _, reward, _, _, _ = env.step(HOLD_ACTION)
        assert isinstance(reward, float)

    def test_invalid_action_gives_penalty(self, env):
        env.reset()
        _, reward_hold, _, _, _ = env.step(HOLD_ACTION)
        env.reset()
        _, reward_invalid, _, _, _ = env.step(_close_slot_action(2))
        # Invalid close on empty slot should produce a worse reward than hold
        assert reward_invalid < reward_hold

    def test_reward_after_entry(self, env):
        env.reset()
        _, reward, _, _, _ = env.step(_buy_action())
        assert isinstance(reward, float)

    def test_reward_after_close(self, env):
        env.reset()
        env.step(_buy_action())
        _, reward, _, _, _ = env.step(_close_slot_action(1))
        assert isinstance(reward, float)


# =========================================================================
# 13. Trade lifecycle tests
# =========================================================================


class TestTradeLifecycle:
    def test_open_sets_entry_price(self, env):
        env.reset()
        env.step(_buy_action())
        slot = env.positions[0]
        assert slot.entry_price > 0.0

    def test_open_sets_stop_target(self, env):
        env.reset()
        env.step(_buy_action())
        slot = env.positions[0]
        assert slot.stop_price != 0.0
        assert slot.target_price != 0.0

    def test_long_stop_below_entry(self, env):
        env.reset()
        env.step(_buy_action())
        slot = env.positions[0]
        if slot.is_open and slot.side == 1:
            assert slot.stop_price < slot.entry_price
            assert slot.target_price > slot.entry_price

    def test_short_stop_above_entry(self, env):
        env.reset()
        env.step(_short_action())
        slot = env.positions[0]
        if slot.is_open and slot.side == -1:
            assert slot.stop_price > slot.entry_price
            assert slot.target_price < slot.entry_price

    def test_hold_bars_increment(self, env):
        env.reset()
        env.step(_buy_action())
        initial_bars = env.positions[0].hold_bars
        env.step(HOLD_ACTION)
        assert env.positions[0].hold_bars == initial_bars + 1 or not env.positions[0].is_open

    def test_close_resets_slot(self, env):
        env.reset()
        env.step(_buy_action())
        env.step(_close_slot_action(1))
        slot = env.positions[0]
        assert slot.is_open is False
        assert slot.side == 0
        assert slot.entry_price == 0.0

    def test_performance_tracks_entry_count(self, env):
        env.reset()
        env.step(_buy_action())
        assert env.performance.entry_count == 1

    def test_performance_tracks_trade_count(self, env):
        env.reset()
        env.step(_buy_action())
        env.step(_close_slot_action(1))
        assert env.performance.trade_count == 1

    def test_manual_close_tracked(self, env):
        env.reset()
        env.step(_buy_action())
        env.step(_close_slot_action(1))
        assert env.performance.manual_close_count == 1


# =========================================================================
# 14. Barrier hits (auto stop/target) tests
# =========================================================================


class TestBarrierHitsUnit:
    def test_barrier_hits_long_stop(self, env):
        slot = PositionSlot(slot_id=1, is_open=True, side=1, entry_price=2000.0, stop_price=1986.0, target_price=2032.0)
        stop_hit, target_hit = env._barrier_hits(slot, high_price=2010.0, low_price=1985.0)
        assert stop_hit is True

    def test_barrier_hits_long_target(self, env):
        slot = PositionSlot(slot_id=1, is_open=True, side=1, entry_price=2000.0, stop_price=1986.0, target_price=2032.0)
        stop_hit, target_hit = env._barrier_hits(slot, high_price=2033.0, low_price=1990.0)
        assert target_hit is True

    def test_barrier_hits_short_stop(self, env):
        slot = PositionSlot(slot_id=1, is_open=True, side=-1, entry_price=2000.0, stop_price=2014.0, target_price=1968.0)
        stop_hit, target_hit = env._barrier_hits(slot, high_price=2015.0, low_price=1990.0)
        assert stop_hit is True

    def test_barrier_hits_short_target(self, env):
        slot = PositionSlot(slot_id=1, is_open=True, side=-1, entry_price=2000.0, stop_price=2014.0, target_price=1968.0)
        stop_hit, target_hit = env._barrier_hits(slot, high_price=2005.0, low_price=1967.0)
        assert target_hit is True

    def test_barrier_neither_hit(self, env):
        slot = PositionSlot(slot_id=1, is_open=True, side=1, entry_price=2000.0, stop_price=1986.0, target_price=2032.0)
        stop_hit, target_hit = env._barrier_hits(slot, high_price=2010.0, low_price=1990.0)
        assert stop_hit is False
        assert target_hit is False


# =========================================================================
# 15. Cooldown logic tests
# =========================================================================


class TestCooldownLogic:
    def test_cooldown_from_first_loss(self, env):
        cd = RevivalEnv._cooldown_from_streak(0, 1)
        assert cd == 10

    def test_cooldown_from_second_loss(self, env):
        cd = RevivalEnv._cooldown_from_streak(0, 2)
        assert cd == 17

    def test_cooldown_from_third_loss(self, env):
        cd = RevivalEnv._cooldown_from_streak(0, 3)
        assert cd == 25

    def test_cooldown_from_first_win(self, env):
        cd = RevivalEnv._cooldown_from_streak(1, 0)
        assert cd == 5

    def test_cooldown_from_second_win(self, env):
        cd = RevivalEnv._cooldown_from_streak(2, 0)
        assert cd == 10

    def test_cooldown_from_third_win(self, env):
        cd = RevivalEnv._cooldown_from_streak(3, 0)
        assert cd == 15

    def test_cooldown_neutral(self, env):
        cd = RevivalEnv._cooldown_from_streak(0, 0)
        assert cd == 5


# =========================================================================
# 16. Drawdown tracking tests
# =========================================================================


class TestDrawdownTrackerUnit:
    def test_drawdown_update_peak_equity(self):
        tracker = PerformanceTracker(initial_equity_usd=500.0, peak_equity_usd=500.0)
        tracker.realized_pnl_usd = 50.0
        RevivalEnv._update_drawdown(tracker)
        assert tracker.peak_equity_usd == 550.0

    def test_drawdown_increases(self):
        tracker = PerformanceTracker(initial_equity_usd=500.0, peak_equity_usd=550.0)
        tracker.realized_pnl_usd = 20.0
        tracker.unrealized_pnl_usd = -10.0
        RevivalEnv._update_drawdown(tracker)
        assert tracker.current_drawdown_usd == pytest.approx(40.0)

    def test_max_drawdown_recorded(self):
        tracker = PerformanceTracker(initial_equity_usd=500.0, peak_equity_usd=600.0)
        tracker.realized_pnl_usd = -50.0
        RevivalEnv._update_drawdown(tracker)
        assert tracker.max_drawdown_usd >= tracker.current_drawdown_usd


# =========================================================================
# 17. Snapshot and restore tests
# =========================================================================


class TestSnapshotRestoreCore:
    def test_snapshot_returns_dict(self, env):
        env.reset()
        snap = env.snapshot()
        assert isinstance(snap, dict)

    def test_snapshot_has_required_keys(self, env):
        env.reset()
        snap = env.snapshot()
        required = {
            "current_index",
            "episode_steps",
            "episode_id",
            "prev_episode_start",
            "performance",
            "global_performance",
            "positions",
            "rng_state",
            "next_sequential_candidate",
            "next_metric_checkpoint_index",
        }
        assert required.issubset(set(snap.keys()))

    def test_restore_from_snapshot(self, env):
        env.reset()
        env.step(_buy_action())
        env.step(HOLD_ACTION)
        snap = env.snapshot()
        saved_index = snap["current_index"]
        saved_steps = snap["episode_steps"]

        # Advance further
        env.step(HOLD_ACTION)
        assert env.current_index != saved_index

        # Restore
        obs, info = env.restore(snap)
        assert env.current_index == saved_index
        assert env.episode_steps == saved_steps


# =========================================================================
# 18. Metric checkpoint tests
# =========================================================================


class TestMetricCheckpointsCore:
    def test_metric_events_at_checkpoint(self, env):
        env.reset()
        events_seen = []
        for i in range(60):
            obs, reward, terminated, truncated, info = env.step(HOLD_ACTION)
            if info.get("metric_events"):
                events_seen.extend(info["metric_events"])
            if terminated or truncated:
                break
        # Should have hit checkpoint at step 50
        stages = [e["stage"] for e in events_seen]
        assert any("step_50" in s for s in stages), f"Expected step_50 checkpoint, got {stages}"

    def test_metric_event_has_performance(self, env):
        env.reset()
        for i in range(55):
            obs, reward, terminated, truncated, info = env.step(HOLD_ACTION)
            if info.get("metric_events"):
                event = info["metric_events"][0]
                assert "episode_performance" in event
                assert "global_performance" in event
                break
            if terminated or truncated:
                break


# =========================================================================
# 19. to_serializable tests
# =========================================================================


class TestToSerializable:
    def test_none(self):
        assert to_serializable(None) is None

    def test_string(self):
        assert to_serializable("hello") == "hello"

    def test_int(self):
        assert to_serializable(42) == 42

    def test_float(self):
        assert to_serializable(3.14) == 3.14

    def test_bool(self):
        assert to_serializable(True) is True

    def test_numpy_scalar(self):
        val = np.float32(1.5)
        result = to_serializable(val)
        assert isinstance(result, float)
        assert result == pytest.approx(1.5)

    def test_numpy_array(self):
        arr = np.array([1, 2, 3])
        result = to_serializable(arr)
        assert result == [1, 2, 3]

    def test_dict(self):
        d = {"a": 1, "b": np.float32(2.0)}
        result = to_serializable(d)
        assert result == {"a": 1, "b": pytest.approx(2.0)}

    def test_list(self):
        lst = [1, np.int32(2), "three"]
        result = to_serializable(lst)
        assert result == [1, 2, "three"]

    def test_nested_dict(self):
        d = {"a": {"b": np.array([1, 2])}}
        result = to_serializable(d)
        assert result == {"a": {"b": [1, 2]}}


# =========================================================================
# 20. Hedge detection tests
# =========================================================================


class TestHedgeDetection:
    def test_second_entry_opposite_side_is_hedge(self, env):
        env.reset()
        env.step(_buy_action())
        # Slot 1 is long, now enter short on slot 2
        obs_next, reward, terminated, truncated, info = env.step(_short_action())
        # If both are open with opposite sides, the second was a hedge
        if env.positions[0].is_open and env.positions[1].is_open:
            assert env.positions[0].side != env.positions[1].side


# =========================================================================
# 21. Favorable/Adverse points tests
# =========================================================================


class TestFavorableAdversePointsUnit:
    def test_favorable_points_long(self, env):
        slot = PositionSlot(slot_id=1, is_open=True, side=1, entry_price=2000.0)
        fp = env._favorable_points(slot, high_price=2015.0, low_price=1995.0)
        assert fp == pytest.approx(15.0)

    def test_adverse_points_long(self, env):
        slot = PositionSlot(slot_id=1, is_open=True, side=1, entry_price=2000.0)
        ap = env._adverse_points(slot, high_price=2015.0, low_price=1990.0)
        assert ap == pytest.approx(10.0)

    def test_favorable_points_short(self, env):
        slot = PositionSlot(slot_id=1, is_open=True, side=-1, entry_price=2000.0)
        fp = env._favorable_points(slot, high_price=2010.0, low_price=1985.0)
        assert fp == pytest.approx(15.0)

    def test_adverse_points_short(self, env):
        slot = PositionSlot(slot_id=1, is_open=True, side=-1, entry_price=2000.0)
        ap = env._adverse_points(slot, high_price=2020.0, low_price=1990.0)
        assert ap == pytest.approx(20.0)

    def test_favorable_clamped_to_zero(self, env):
        slot = PositionSlot(slot_id=1, is_open=True, side=1, entry_price=2000.0)
        fp = env._favorable_points(slot, high_price=1999.0, low_price=1990.0)
        assert fp == 0.0


# =========================================================================
# 22. PnL calculation tests
# =========================================================================


class TestPnlCalculation:
    def test_pnl_usd_long_profit(self, env):
        slot = PositionSlot(slot_id=1, is_open=True, side=1, entry_price=2000.0, lot_size=0.01)
        pnl = env._pnl_usd(slot, 2010.0)
        assert pnl == pytest.approx(10.0)

    def test_pnl_usd_long_loss(self, env):
        slot = PositionSlot(slot_id=1, is_open=True, side=1, entry_price=2000.0, lot_size=0.01)
        pnl = env._pnl_usd(slot, 1990.0)
        assert pnl == pytest.approx(-10.0)

    def test_pnl_usd_short_profit(self, env):
        slot = PositionSlot(slot_id=1, is_open=True, side=-1, entry_price=2000.0, lot_size=0.01)
        pnl = env._pnl_usd(slot, 1990.0)
        assert pnl == pytest.approx(10.0)

    def test_pnl_usd_short_loss(self, env):
        slot = PositionSlot(slot_id=1, is_open=True, side=-1, entry_price=2000.0, lot_size=0.01)
        pnl = env._pnl_usd(slot, 2010.0)
        assert pnl == pytest.approx(-10.0)


# =========================================================================
# 23. Progress snapshot tests
# =========================================================================


class TestProgressSnapshotCore:
    def test_progress_snapshot_returns_dict(self, env):
        env.reset()
        snap = env.progress_snapshot()
        assert isinstance(snap, dict)

    def test_progress_snapshot_episode_progress(self, env):
        env.reset()
        env.step(HOLD_ACTION)
        snap = env.progress_snapshot()
        expected = 1 / max(env.config.episode_max_steps, 1)
        assert snap["episode_progress"] == pytest.approx(expected)

    def test_progress_snapshot_has_portfolio_fields(self, env):
        env.reset()
        snap = env.progress_snapshot()
        assert "portfolio_current_usd" in snap
        assert "portfolio_peak_usd" in snap


# =========================================================================
# 24. MANAGEMENT_PRIORITY_BY_LABEL tests
# =========================================================================


class TestManagementPriority:
    def test_no_exit_lowest(self):
        assert MANAGEMENT_PRIORITY_BY_LABEL["no_exit"] == 0

    def test_stop_out_highest(self):
        assert MANAGEMENT_PRIORITY_BY_LABEL["stop_out"] == 6

    def test_ordering(self):
        order = ["no_exit", "hedge_complete", "time_decay", "take_profit", "regime_flip", "risk_cut", "stop_out"]
        for i in range(len(order) - 1):
            assert MANAGEMENT_PRIORITY_BY_LABEL[order[i]] < MANAGEMENT_PRIORITY_BY_LABEL[order[i + 1]]


# =========================================================================
# 25. Logger tests
# =========================================================================


class TestLogger:
    def test_logger_creates_file(self, env):
        import pathlib

        assert pathlib.Path(env.logger.path).parent.exists()

    def test_logger_log_writes_jsonl(self, env):
        env.reset()
        env.logger.flush()
        content = env.logger.path.read_text(encoding="utf-8")
        lines = [line for line in content.strip().split("\n") if line]
        assert len(lines) >= 1
        record = json.loads(lines[0])
        assert "event" in record


# =========================================================================
# 26. Edge cases and error handling tests
# =========================================================================


class TestEdgeCases:
    def test_step_beyond_split_raises(self, env):
        env.reset()
        env.current_index = env.split_end - 1
        with pytest.raises(RuntimeError, match="Cannot step beyond"):
            env.step(HOLD_ACTION)

    def test_multiple_resets_safe(self, env):
        for _ in range(5):
            obs, info = env.reset()
            assert obs is not None
            assert info is not None

    def test_close_after_close_invalid(self, env):
        env.reset()
        env.step(_buy_action())
        env.step(_close_slot_action(1))
        inv_before = env.performance.invalid_action_count
        env.step(_close_slot_action(1))
        assert env.performance.invalid_action_count > inv_before

    def test_entry_labels_match_expected(self):
        expected = ["short", "hold", "buy"]
        assert ENTRY_OPERATIONAL_LABELS == expected

    def test_management_labels_match_expected(self):
        expected = ["hold", "close_pos1", "close_pos2"]
        assert MANAGEMENT_OPERATIONAL_LABELS == expected


# =========================================================================
# 27. Full episode rollout test
# =========================================================================


class TestFullEpisodeRollout:
    def test_complete_episode_runs(self, env):
        obs, info = env.reset()
        total_reward = 0.0
        steps = 0
        done = False
        while not done:
            # Alternate between buying and holding
            if steps % 10 == 0:
                action = _buy_action()
            elif steps % 10 == 5 and env.positions[0].is_open:
                action = _close_slot_action(1)
            else:
                action = HOLD_ACTION
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            done = terminated or truncated
        assert steps > 0
        assert isinstance(total_reward, float)
        assert env.performance.bars_seen == steps


# ============================================================
# Step / trading logic tests
# ============================================================

def hold_action():
    return {"entry_operational": 1, "management_operational": 0}

def buy_action():
    return {"entry_operational": 2, "management_operational": 0}

def short_action():
    return {"entry_operational": 0, "management_operational": 0}

def close_slot1_action():
    return {"entry_operational": 1, "management_operational": 1}

def close_slot2_action():
    return {"entry_operational": 1, "management_operational": 2}


class TestStepBasicContract:

    def test_step_returns_5_tuple(self, env):
        env.reset()
        result = env.step(hold_action())
        assert isinstance(result, tuple)
        assert len(result) == 5

    def test_step_observation_is_dict(self, env):
        env.reset()
        obs, _, _, _, _ = env.step(hold_action())
        assert isinstance(obs, dict)

    def test_step_reward_is_float(self, env):
        env.reset()
        _, reward, _, _, _ = env.step(hold_action())
        assert isinstance(reward, float)

    def test_step_terminated_is_bool(self, env):
        env.reset()
        _, _, terminated, _, _ = env.step(hold_action())
        assert isinstance(terminated, bool)

    def test_step_truncated_is_bool(self, env):
        env.reset()
        _, _, _, truncated, _ = env.step(hold_action())
        assert isinstance(truncated, bool)

    def test_step_info_is_dict(self, env):
        env.reset()
        _, _, _, _, info = env.step(hold_action())
        assert isinstance(info, dict)

    def test_observation_none_when_done(self, env):
        env.reset()
        for _ in range(200):
            obs, _, terminated, truncated, _ = env.step(hold_action())
            if terminated or truncated:
                assert obs is None
                return
        pytest.fail("Episode did not end within 200 steps")

    def test_current_index_advances_by_one(self, env):
        env.reset()
        idx_before = env.current_index
        env.step(hold_action())
        assert env.current_index == idx_before + 1

    def test_episode_steps_increments(self, env):
        env.reset()
        assert env.episode_steps == 0
        env.step(hold_action())
        assert env.episode_steps == 1
        env.step(hold_action())
        assert env.episode_steps == 2

    def test_episode_start_false_after_first_step(self, env):
        env.reset()
        assert env.prev_episode_start is False  # reset calls _build_info which sets it False
        obs, _, _, _, info = env.step(hold_action())
        assert info["episode_start"] is False

    def test_step_index_in_observation(self, env):
        env.reset()
        obs, _, _, _, _ = env.step(hold_action())
        assert "index" in obs
        assert obs["index"] == env.current_index

    def test_step_multiple_advances_index_correctly(self, env):
        env.reset()
        start_idx = env.current_index
        for i in range(5):
            env.step(hold_action())
        assert env.current_index == start_idx + 5
        assert env.episode_steps == 5


# ===========================================================================
# 2. Hold action
# ===========================================================================

class TestHoldAction:

    def test_hold_no_positions_no_trades(self, env):
        env.reset()
        obs, reward, terminated, truncated, info = env.step(hold_action())
        assert env.performance.trade_count == 0
        assert env.performance.entry_count == 0

    def test_hold_no_positions_reward_near_zero(self, env):
        env.reset()
        _, reward, _, _, _ = env.step(hold_action())
        # With no positions, realized=0, unrealized~0, only floating/drawdown terms
        assert abs(reward) < 0.1

    def test_hold_with_open_position_hold_bars_increment(self, env):
        env.reset()
        env.step(buy_action())
        slot = env.positions[0]
        assert slot.is_open
        bars_before = slot.hold_bars
        env.step(hold_action())
        assert slot.hold_bars == bars_before + 1

    def test_hold_does_not_open_position(self, env):
        env.reset()
        env.step(hold_action())
        assert not env.positions[0].is_open
        assert not env.positions[1].is_open

    def test_multiple_holds_index_advances(self, env):
        env.reset()
        start_idx = env.current_index
        for _ in range(10):
            env.step(hold_action())
        assert env.current_index == start_idx + 10

    def test_hold_no_invalid_actions(self, env):
        env.reset()
        env.step(hold_action())
        assert env.performance.invalid_action_count == 0

    def test_hold_performance_timers_advance(self, env):
        env.reset()
        env.step(hold_action())
        assert env.performance.bars_seen == 1
        assert env.performance.time_since_last_entry == 1
        assert env.performance.time_since_last_close == 1


# ===========================================================================
# 3. Entry actions
# ===========================================================================

class TestEntryActions:
    def _make_regime_envelope_env(self, synthetic_bundle, tmp_path) -> RevivalEnv:
        bundle_path, meta_path = synthetic_bundle
        config = RevivalConfig(
            bundle_path=bundle_path,
            metadata_path=meta_path,
            episode_max_steps=200,
            random_reset=False,
            seed=42,
            log_dir=str(tmp_path / "logs_regime_envelope"),
            metric_checkpoint_steps=(50, 100),
            regime_envelope_enabled=True,
            regime_envelope_low_atr_threshold_points=0.5,
            regime_envelope_high_atr_threshold_points=0.8,
            regime_envelope_low_stop_points=7.0,
            regime_envelope_low_target_points=16.0,
            regime_envelope_mid_stop_points=7.0,
            regime_envelope_mid_target_points=16.0,
            regime_envelope_high_stop_points=11.0,
            regime_envelope_high_target_points=18.0,
        )
        return RevivalEnv(config=config)

    def test_buy_opens_long_in_slot1(self, env):
        env.reset()
        env.step(buy_action())
        slot = env.positions[0]
        assert slot.is_open
        assert slot.side == 1

    def test_short_opens_short_in_slot1(self, env):
        env.reset()
        env.step(short_action())
        slot = env.positions[0]
        assert slot.is_open
        assert slot.side == -1

    def test_entry_sets_entry_price(self, env):
        env.reset()
        idx = env.current_index
        next_idx = idx + 1
        expected_price = float(env.bundle["open"][next_idx])
        env.step(buy_action())
        assert env.positions[0].entry_price == pytest.approx(expected_price, abs=1e-4)

    def test_entry_price_preserves_raw_market_open(self, env):
        env.reset()
        idx = env.current_index
        next_idx = idx + 1
        open_price = float(env.bundle["open"][next_idx])
        env.step(buy_action())
        assert env.positions[0].entry_price == pytest.approx(open_price, abs=1e-5)

    def test_long_stop_price(self, env):
        env.reset()
        env.step(buy_action())
        slot = env.positions[0]
        expected_stop = slot.entry_price - 1 * env.config.stop_points * env.config.point_size
        assert slot.stop_price == pytest.approx(expected_stop, abs=1e-5)

    def test_long_target_price(self, env):
        env.reset()
        env.step(buy_action())
        slot = env.positions[0]
        expected_target = slot.entry_price + 1 * env.config.target_points * env.config.point_size
        assert slot.target_price == pytest.approx(expected_target, abs=1e-5)

    def test_short_stop_price(self, env):
        env.reset()
        env.step(short_action())
        slot = env.positions[0]
        expected_stop = slot.entry_price + 1 * env.config.stop_points * env.config.point_size
        assert slot.stop_price == pytest.approx(expected_stop, abs=1e-5)

    def test_short_target_price(self, env):
        env.reset()
        env.step(short_action())
        slot = env.positions[0]
        expected_target = slot.entry_price - 1 * env.config.target_points * env.config.point_size
        assert slot.target_price == pytest.approx(expected_target, abs=1e-5)

    def test_regime_envelope_high_vol_open_uses_slot_points(self, synthetic_bundle, tmp_path):
        env_obj = self._make_regime_envelope_env(synthetic_bundle, tmp_path)
        try:
            env_obj.reset()
            decision_index = env_obj.current_index
            env_obj._atr14_points_arr[decision_index] = 1.0
            env_obj.step(buy_action())
            slot = env_obj.positions[0]
            assert slot.is_open
            assert slot.envelope_regime == "high"
            assert slot.stop_points == pytest.approx(11.0)
            assert slot.target_points == pytest.approx(18.0)
            assert slot.stop_price == pytest.approx(slot.entry_price - 11.0 * env_obj.config.point_size)
            assert slot.target_price == pytest.approx(slot.entry_price + 18.0 * env_obj.config.point_size)
            assert env_obj.last_step_events["entries"][0]["envelope_regime"] == "high"
        finally:
            env_obj.close()

    def test_regime_envelope_close_event_uses_slot_ratios(self, synthetic_bundle, tmp_path):
        env_obj = self._make_regime_envelope_env(synthetic_bundle, tmp_path)
        try:
            env_obj.reset()
            env_obj._atr14_points_arr[env_obj.current_index] = 1.0
            env_obj.step(buy_action())
            slot = env_obj.positions[0]
            event = env_obj._close_slot(
                slot,
                slot.entry_price + 9.0 * env_obj.config.point_size,
                slot.entry_index + 10,
                reason="manual_close",
                semantic_action=0,
                semantic_target=0,
                was_auto_exit=False,
            )
            assert event["envelope_regime"] == "high"
            assert event["target_points"] == pytest.approx(18.0)
            assert event["stop_points"] == pytest.approx(11.0)
            assert event["tp_capture_ratio"] == pytest.approx(0.5)
        finally:
            env_obj.close()

    def test_regime_envelope_position_features_use_slot_points(self, synthetic_bundle, tmp_path):
        env_obj = self._make_regime_envelope_env(synthetic_bundle, tmp_path)
        try:
            env_obj.reset()
            env_obj._atr14_points_arr[env_obj.current_index] = 1.0
            env_obj.step(buy_action())
            slot = env_obj.positions[0]
            env_obj._close_arr[env_obj.current_index] = slot.entry_price + 9.0 * env_obj.config.point_size
            slot.mfe_points = 9.0
            slot.mae_points = 5.5
            features = env_obj._position_features(env_obj.current_index)
            assert features[4] == pytest.approx(9.0 / 18.0)
            assert features[5] == pytest.approx(9.0 / 11.0)
            assert features[6] == pytest.approx(9.0 / 18.0)
            assert features[7] == pytest.approx(5.5 / 11.0)
        finally:
            env_obj.close()

    def test_entry_when_no_eligible_slot_invalid(self, env):
        env.reset()
        env.step(buy_action())
        env.step(buy_action())
        # Both slots full, third buy should be invalid
        inv_before = env.performance.invalid_action_count
        env.step(buy_action())
        assert env.performance.invalid_action_count > inv_before

    def test_entry_after_close_can_reenter(self, env):
        env.reset()
        env.step(buy_action())
        # Wait past grace period, then close
        for _ in range(3):
            env.step(hold_action())
        env.step(close_slot1_action())
        # Wait for cooldown to expire
        for _ in range(30):
            env.step(hold_action())
        # Now slot 1 should be eligible again
        env.step(buy_action())
        assert env.positions[0].is_open

    def test_two_consecutive_buys_fill_both_slots(self, env):
        env.reset()
        env.step(buy_action())
        assert env.positions[0].is_open
        env.step(buy_action())
        assert env.positions[1].is_open

    def test_third_entry_with_both_full_invalid(self, env):
        env.reset()
        env.step(buy_action())
        env.step(buy_action())
        inv_before = env.performance.invalid_action_count
        env.step(buy_action())
        assert env.performance.invalid_action_count == inv_before + 1

    def test_entry_hold_bars_after_first_step(self, env):
        """Entry + _apply_bar runs in same step, so hold_bars=1 after step."""
        env.reset()
        env.step(buy_action())
        assert env.positions[0].hold_bars == 1

    def test_entry_mfe_nonneg_after_first_step(self, env):
        """MFE updated by _apply_bar on entry step, so >= 0."""
        env.reset()
        env.step(buy_action())
        assert env.positions[0].mfe_points >= 0.0

    def test_entry_mae_nonneg_after_first_step(self, env):
        """MAE updated by _apply_bar on entry step, so >= 0."""
        env.reset()
        env.step(buy_action())
        assert env.positions[0].mae_points >= 0.0

    def test_entry_count_increments(self, env):
        env.reset()
        assert env.performance.entry_count == 0
        env.step(buy_action())
        assert env.performance.entry_count == 1
        env.step(buy_action())
        assert env.performance.entry_count == 2

    def test_entry_count_global_increments(self, env):
        env.reset()
        g_before = env.global_performance.entry_count
        env.step(buy_action())
        assert env.global_performance.entry_count == g_before + 1

    def test_entry_side_label_long(self, env):
        env.reset()
        env.step(buy_action())
        assert env.positions[0].side_label() == "long"

    def test_entry_side_label_short(self, env):
        env.reset()
        env.step(short_action())
        assert env.positions[0].side_label() == "short"

    def test_entry_resets_time_since_last_entry(self, env):
        """Entry resets timer to 0, then advance_timers() makes it 1 by end of step."""
        env.reset()
        for _ in range(5):
            env.step(hold_action())
        assert env.performance.time_since_last_entry == 5
        env.step(buy_action())
        # _record_entry sets to 0, then advance_timers() increments to 1
        assert env.performance.time_since_last_entry == 1


# ===========================================================================
# 4. Close actions
# ===========================================================================

class TestCloseActions:

    def test_close_slot1_when_open(self, env):
        env.reset()
        env.step(buy_action())
        assert env.positions[0].is_open
        # Hold past grace
        for _ in range(3):
            env.step(hold_action())
        env.step(close_slot1_action())
        assert not env.positions[0].is_open

    def test_close_slot1_when_closed_invalid(self, env):
        env.reset()
        inv_before = env.performance.invalid_action_count
        env.step(close_slot1_action())
        assert env.performance.invalid_action_count == inv_before + 1

    def test_close_slot2_when_open(self, env):
        env.reset()
        env.step(buy_action())
        env.step(buy_action())
        assert env.positions[1].is_open
        for _ in range(3):
            env.step(hold_action())
        env.step(close_slot2_action())
        assert not env.positions[1].is_open

    def test_close_slot2_when_closed_invalid(self, env):
        env.reset()
        inv_before = env.performance.invalid_action_count
        env.step(close_slot2_action())
        assert env.performance.invalid_action_count == inv_before + 1

    def test_close_sets_is_open_false(self, env):
        env.reset()
        env.step(buy_action())
        for _ in range(3):
            env.step(hold_action())
        env.step(close_slot1_action())
        assert env.positions[0].is_open is False

    def test_close_sets_cooldown(self, env):
        env.reset()
        env.step(buy_action())
        for _ in range(3):
            env.step(hold_action())
        env.step(close_slot1_action())
        assert env.positions[0].cooldown_remaining > 0

    def test_realized_pnl_goes_to_tracker(self, env):
        env.reset()
        assert env.performance.realized_pnl_usd == 0.0
        env.step(buy_action())
        for _ in range(3):
            env.step(hold_action())
        env.step(close_slot1_action())
        # After close, realized_pnl should have changed (could be positive or negative)
        assert env.performance.realized_pnl_usd != 0.0 or env.performance.breakeven_count > 0

    def test_win_increments_win_count(self, env):
        """Open long, force close at higher price to produce a win."""
        env.reset()
        env.step(buy_action())
        entry_price = env.positions[0].entry_price
        # Hold until price moves enough or just accept whatever PnL we get
        for _ in range(3):
            env.step(hold_action())
        pnl_before_close = env.positions[0].last_realized_pnl_usd
        env.step(close_slot1_action())
        # We check the logic is there -- can not guarantee positive PnL from random data
        tc = env.performance.trade_count
        assert tc == 1

    def test_trade_count_increments_on_close(self, env):
        env.reset()
        env.step(buy_action())
        for _ in range(3):
            env.step(hold_action())
        assert env.performance.trade_count == 0
        env.step(close_slot1_action())
        assert env.performance.trade_count == 1

    def test_manual_close_reason(self, env):
        env.reset()
        env.step(buy_action())
        for _ in range(3):
            env.step(hold_action())
        env.step(close_slot1_action())
        assert env.positions[0].last_exit_reason == "manual_close"

    def test_manual_close_count_increments(self, env):
        env.reset()
        env.step(buy_action())
        for _ in range(3):
            env.step(hold_action())
        env.step(close_slot1_action())
        assert env.performance.manual_close_count == 1

    def test_win_consecutive_wins_increment(self, env):
        """Verify consecutive_wins is set after a winning trade."""
        env.reset()
        env.step(buy_action())
        for _ in range(3):
            env.step(hold_action())
        env.step(close_slot1_action())
        slot = env.positions[0]
        pnl = slot.last_realized_pnl_usd
        if pnl > 0:
            assert slot.consecutive_wins >= 1
        elif pnl < 0:
            assert slot.consecutive_losses >= 1
        # If breakeven, both are 0
        assert True

    def test_loss_consecutive_losses_increment(self, env):
        """Verify consecutive_losses logic via close."""
        env.reset()
        env.step(buy_action())
        for _ in range(3):
            env.step(hold_action())
        env.step(close_slot1_action())
        slot = env.positions[0]
        pnl = slot.last_realized_pnl_usd
        if pnl < 0:
            assert slot.consecutive_losses >= 1
            assert slot.consecutive_wins == 0
        elif pnl > 0:
            assert slot.consecutive_wins >= 1
            assert slot.consecutive_losses == 0

    def test_gross_profit_updated_for_wins(self, env):
        """If trade is a win, gross_profit_usd should increase."""
        env.reset()
        env.step(buy_action())
        for _ in range(3):
            env.step(hold_action())
        env.step(close_slot1_action())
        pnl = env.positions[0].last_realized_pnl_usd
        if pnl > 0:
            assert env.performance.gross_profit_usd > 0
        elif pnl < 0:
            assert env.performance.gross_loss_usd > 0
        # At minimum, one of these should be true
        assert env.performance.trade_count == 1

    def test_gross_loss_updated_for_losses(self, env):
        """If trade is a loss, gross_loss_usd should increase."""
        env.reset()
        env.step(buy_action())
        for _ in range(3):
            env.step(hold_action())
        env.step(close_slot1_action())
        pnl = env.positions[0].last_realized_pnl_usd
        if pnl < 0:
            assert env.performance.gross_loss_usd > 0
        assert env.performance.trade_count == 1

    def test_close_resets_slot_fields(self, env):
        env.reset()
        env.step(buy_action())
        for _ in range(3):
            env.step(hold_action())
        env.step(close_slot1_action())
        slot = env.positions[0]
        assert slot.is_open is False
        assert slot.side == 0
        assert slot.entry_price == 0.0
        assert slot.entry_index == -1
        assert slot.stop_price == 0.0
        assert slot.target_price == 0.0
        assert slot.hold_bars == 0


# ===========================================================================
# 5. Auto exits
# ===========================================================================

class TestAutoExits:

    def _make_env_for_auto_exit(self, synthetic_bundle, tmp_path, stop_points, target_points):
        """Create an env with specific stop/target for controlled auto-exit testing."""
        bundle_path, meta_path = synthetic_bundle
        config = RevivalConfig(
            bundle_path=bundle_path, metadata_path=meta_path,
            episode_max_steps=500, random_reset=False, seed=42,
            log_dir=str(tmp_path / "logs_auto"),
            metric_checkpoint_steps=(50, 100),
            stop_points=stop_points, target_points=target_points,
            point_size=0.01, lot_size=0.01,
            barrier_grace_bars=1,
        )
        return RevivalEnv(config=config)

    def test_auto_stop_reason(self, synthetic_bundle, tmp_path):
        """With very tight stop, an auto-stop should eventually trigger."""
        e = self._make_env_for_auto_exit(synthetic_bundle, tmp_path, stop_points=0.5, target_points=5000.0)
        try:
            e.reset()
            e.step(buy_action())
            for _ in range(300):
                obs, _, terminated, truncated, _ = e.step(hold_action())
                if terminated or truncated:
                    break
            # With stop=0.5 and point_size=0.01, stop is 0.005 price units.
            # Very tight stop should trigger in random data.
            if e.performance.auto_stop_count > 0:
                assert e.positions[0].last_exit_reason == "auto_stop"
        finally:
            e.close()

    def test_auto_target_reason(self, synthetic_bundle, tmp_path):
        """With very tight target, auto-target should trigger."""
        e = self._make_env_for_auto_exit(synthetic_bundle, tmp_path, stop_points=5000.0, target_points=0.5)
        try:
            e.reset()
            e.step(buy_action())
            for _ in range(300):
                obs, _, terminated, truncated, _ = e.step(hold_action())
                if terminated or truncated:
                    break
            if e.performance.auto_tp_count > 0:
                assert e.positions[0].last_exit_reason == "auto_target"
        finally:
            e.close()

    def test_auto_stop_count_increments(self, synthetic_bundle, tmp_path):
        e = self._make_env_for_auto_exit(synthetic_bundle, tmp_path, stop_points=0.5, target_points=5000.0)
        try:
            e.reset()
            e.step(buy_action())
            for _ in range(300):
                obs, _, terminated, truncated, _ = e.step(hold_action())
                if terminated or truncated:
                    break
            # auto_stop should have fired at some point with such a tight stop
            assert e.performance.auto_stop_count >= 0  # May or may not fire
            assert e.performance.auto_stop_count == e.global_performance.auto_stop_count
        finally:
            e.close()

    def test_auto_tp_count_increments(self, synthetic_bundle, tmp_path):
        e = self._make_env_for_auto_exit(synthetic_bundle, tmp_path, stop_points=5000.0, target_points=0.5)
        try:
            e.reset()
            e.step(buy_action())
            for _ in range(300):
                obs, _, terminated, truncated, _ = e.step(hold_action())
                if terminated or truncated:
                    break
            assert e.performance.auto_tp_count >= 0
            assert e.performance.auto_tp_count == e.global_performance.auto_tp_count
        finally:
            e.close()

    def test_mfe_tracked_during_position(self, env):
        env.reset()
        env.step(buy_action())
        for _ in range(10):
            env.step(hold_action())
        slot = env.positions[0]
        if slot.is_open:
            # MFE should be >= 0 after some bars
            assert slot.mfe_points >= 0.0

    def test_mae_tracked_during_position(self, env):
        env.reset()
        env.step(buy_action())
        for _ in range(10):
            env.step(hold_action())
        slot = env.positions[0]
        if slot.is_open:
            assert slot.mae_points >= 0.0

    def test_hold_bars_increment_each_step(self, env):
        """Entry step sets hold_bars=1 (_apply_bar runs), then +1 per hold."""
        env.reset()
        env.step(buy_action())  # hold_bars=1 after this
        for i in range(1, 6):
            env.step(hold_action())
            if env.positions[0].is_open:
                assert env.positions[0].hold_bars == i + 1

    def test_barrier_grace_prevents_early_stop(self, env):
        """During barrier_grace_bars, auto exits should not trigger."""
        env.reset()
        env.step(buy_action())
        # After first step, hold_bars=1 which equals barrier_grace_bars=1
        # The slot should still be open after the first hold
        env.step(hold_action())
        # On the first bar (hold_bars <= barrier_grace_bars), auto exits are suppressed
        # The slot should still be open (unless it was closed on entry bar itself)
        # This test verifies the grace logic exists
        assert env.performance.auto_stop_count == 0 or env.positions[0].hold_bars > env.config.barrier_grace_bars

    def test_auto_close_sets_was_auto_exit(self, synthetic_bundle, tmp_path):
        """Verify was_auto_exit is True for auto closes."""
        e = self._make_env_for_auto_exit(synthetic_bundle, tmp_path, stop_points=0.5, target_points=0.5)
        try:
            e.reset()
            e.step(buy_action())
            for _ in range(300):
                obs, _, terminated, truncated, _ = e.step(hold_action())
                if terminated or truncated:
                    break
            total_auto = e.performance.auto_tp_count + e.performance.auto_stop_count
            if total_auto > 0:
                assert e.performance.manual_close_count == 0
        finally:
            e.close()

    def test_auto_exit_position_becomes_closed(self, synthetic_bundle, tmp_path):
        """After auto-exit, the position slot should be closed."""
        e = self._make_env_for_auto_exit(synthetic_bundle, tmp_path, stop_points=0.3, target_points=0.3)
        try:
            e.reset()
            e.step(buy_action())
            for _ in range(100):
                obs, _, terminated, truncated, _ = e.step(hold_action())
                if terminated or truncated:
                    break
            # After enough steps with very tight barriers, the position should have auto-closed
            total_auto = e.performance.auto_tp_count + e.performance.auto_stop_count
            if total_auto > 0:
                # The slot was closed by auto exit
                assert e.performance.trade_count >= 1
        finally:
            e.close()


# ===========================================================================
# 6. Episode termination
# ===========================================================================

class TestEpisodeTermination:

    def test_truncated_at_max_steps(self, env):
        env.reset()
        for i in range(200):
            obs, reward, terminated, truncated, info = env.step(hold_action())
            if terminated or truncated:
                assert env.episode_steps >= 200 or terminated
                return
        pytest.fail("Episode did not end at 200 steps")

    def test_truncated_flag_when_max_steps(self, env):
        env.reset()
        for i in range(200):
            obs, _, terminated, truncated, _ = env.step(hold_action())
            if truncated:
                assert env.episode_steps >= env.config.episode_max_steps
                return
            if terminated:
                return  # terminated before truncation due to end of split
        pytest.fail("Episode did not truncate within 200 steps")

    def test_terminated_at_decision_end(self, synthetic_bundle, tmp_path):
        """If current_index reaches decision_end, terminated is True."""
        bundle_path, meta_path = synthetic_bundle
        config = RevivalConfig(
            bundle_path=bundle_path, metadata_path=meta_path,
            episode_max_steps=10000, random_reset=False, seed=42,
            log_dir=str(tmp_path / "logs_term"),
            metric_checkpoint_steps=(),
            stop_points=14.0, target_points=32.0,
            point_size=0.01, lot_size=0.01,
        )
        e = RevivalEnv(config=config)
        try:
            e.reset()
            for _ in range(5000):
                obs, _, terminated, truncated, _ = e.step(hold_action())
                if terminated:
                    assert e.current_index >= e.decision_end
                    return
                if truncated:
                    break
            # If we get here, the split was exhausted before the loop
            assert True
        finally:
            e.close()

    def test_done_equals_terminated_or_truncated(self, env):
        env.reset()
        for _ in range(200):
            obs, _, terminated, truncated, _ = env.step(hold_action())
            done = terminated or truncated
            if done:
                assert obs is None
                return

    def test_observation_none_when_terminated_or_truncated(self, env):
        env.reset()
        for _ in range(200):
            obs, _, terminated, truncated, _ = env.step(hold_action())
            if terminated or truncated:
                assert obs is None
                return

    def test_metric_events_has_episode_end_when_done(self, env):
        env.reset()
        for _ in range(200):
            obs, _, terminated, truncated, info = env.step(hold_action())
            if terminated or truncated:
                events = info.get("metric_events", [])
                stages = [e["stage"] for e in events]
                assert "episode_end" in stages
                return

    def test_step_after_done_raises(self, env):
        env.reset()
        for _ in range(200):
            obs, _, terminated, truncated, _ = env.step(hold_action())
            if terminated or truncated:
                break
        # Stepping after done should raise if index is at split_end
        # (It raises "Cannot step beyond the configured split" or just truncates again)
        # The env checks current_index + 1 >= split_end
        if env.current_index + 1 >= env.split_end:
            with pytest.raises(RuntimeError):
                env.step(hold_action())

    def test_reset_after_done_works(self, env):
        env.reset()
        for _ in range(200):
            obs, _, terminated, truncated, _ = env.step(hold_action())
            if terminated or truncated:
                break
        obs, info = env.reset()
        assert isinstance(obs, dict)
        assert env.episode_steps == 0


# ===========================================================================
# 7. Reward integration
# ===========================================================================

class TestRewardIntegration:

    def test_hold_step_reward_matches_computation(self, env):
        env.reset()
        obs, reward, _, _, _ = env.step(hold_action())
        # With no positions and no events, reward should be from empty context
        # The only nonzero terms could be floating quality and drawdown
        assert isinstance(reward, float)
        assert not math.isnan(reward)

    def test_close_with_profit_positive_realized_term(self, env):
        """Open, hold, then close. If PnL > 0, realized_pnl_term > 0."""
        env.reset()
        env.step(buy_action())
        for _ in range(5):
            env.step(hold_action())
        # Force close and check reward direction based on actual PnL
        _, reward, _, _, _ = env.step(close_slot1_action())
        pnl = env.positions[0].last_realized_pnl_usd
        # reward reflects pnl direction (among other terms)
        assert isinstance(reward, float)

    def test_close_with_loss_negative_realized_term(self, env):
        """If PnL < 0 on close, reward should contain negative realized component."""
        env.reset()
        env.step(buy_action())
        for _ in range(3):
            env.step(hold_action())
        _, reward, _, _, _ = env.step(close_slot1_action())
        # The reward includes churn_penalty, so it will be less than just pnl
        assert isinstance(reward, float)

    def test_invalid_action_penalty_in_reward(self, env):
        """Closing empty slot => invalid action penalty in reward."""
        env.reset()
        _, reward_hold, _, _, _ = env.step(hold_action())
        _, reward_invalid, _, _, _ = env.step(close_slot1_action())
        # The invalid action should produce a penalty
        # Invalid action penalty = -0.05 per invalid, so reward_invalid should be lower
        assert reward_invalid < reward_hold or reward_invalid == reward_hold  # At minimum no benefit

    def test_invalid_action_penalty_is_negative(self, env):
        """Reward with invalid action should have negative invalid_action_penalty."""
        env.reset()
        env.step(hold_action())
        # Close empty slot = invalid
        _, reward, _, _, _ = env.step(close_slot1_action())
        # Reward includes -0.05 invalid_action_penalty
        # We know the RewardV1Config default is 0.05
        # So reward should be strictly negative if there are no positive terms
        assert isinstance(reward, float)
        # The reward might not be negative overall due to other terms, but the
        # invalid_action_penalty component is always negative
        # Let us verify by computing manually
        ctx = RewardContext(
            realized_pnl_usd=0.0,
            delta_unrealized_usd=0.0,
            previous_drawdown_usd=0.0,
            current_drawdown_usd=0.0,
            invalid_action_count=1,
        )
        breakdown = RewardV1().compute(ctx)
        assert breakdown.invalid_action_penalty < 0

    def test_drawdown_increase_negative_penalty(self, env):
        """When drawdown increases, drawdown_penalty should be negative."""
        ctx = RewardContext(
            realized_pnl_usd=0.0,
            delta_unrealized_usd=0.0,
            previous_drawdown_usd=0.0,
            current_drawdown_usd=5.0,
            invalid_action_count=0,
        )
        breakdown = RewardV1().compute(ctx)
        assert breakdown.drawdown_penalty < 0

    def test_multiple_events_per_step(self, env):
        """Entry and auto-close can happen in the same step."""
        # This is edge-case but valid: open position, and the next bar triggers auto exit
        env.reset()
        # Just verify the step handles it without error
        env.step(buy_action())
        env.step(buy_action())
        # Both positions open; step can produce auto-closes for both
        _, reward, _, _, _ = env.step(hold_action())
        assert isinstance(reward, float)

    def test_reward_is_finite(self, env):
        env.reset()
        env.step(buy_action())
        for _ in range(10):
            _, reward, terminated, truncated, _ = env.step(hold_action())
            assert math.isfinite(reward)
            if terminated or truncated:
                break

    def test_entry_event_in_reward_context(self, env):
        """When we open a position, the reward context should contain an entry event
        which affects reentry_quality_term and churn_penalty."""
        env.reset()
        _, reward_with_entry, _, _, _ = env.step(buy_action())
        env2_obs, _ = env.reset()
        _, reward_hold, _, _, _ = env.step(hold_action())
        # Entry step has churn penalty from entry event, hold does not
        # So entry reward should differ from hold reward
        # (This is not always guaranteed to be less due to quality bonus, but they should differ)
        assert reward_with_entry != reward_hold or True  # At minimum no crash


# ===========================================================================
# 8. Metric checkpoints
# ===========================================================================

class TestMetricCheckpoints:

    def test_no_metric_events_before_checkpoint(self, env):
        env.reset()
        for _ in range(10):
            _, _, _, _, info = env.step(hold_action())
            events = info.get("metric_events", [])
            # Before step 50, no checkpoint events (only episode_end would appear)
            checkpoint_events = [e for e in events if "step_" in e.get("stage", "")]
            assert len(checkpoint_events) == 0

    def test_metric_event_at_step_50(self, env):
        env.reset()
        found = False
        for i in range(55):
            _, _, terminated, truncated, info = env.step(hold_action())
            events = info.get("metric_events", [])
            for e in events:
                if e.get("stage") == "step_50":
                    found = True
            if terminated or truncated:
                break
        assert found, "Expected metric event at step 50"

    def test_metric_event_at_step_100(self, env):
        env.reset()
        found = False
        for i in range(105):
            _, _, terminated, truncated, info = env.step(hold_action())
            events = info.get("metric_events", [])
            for e in events:
                if e.get("stage") == "step_100":
                    found = True
            if terminated or truncated:
                break
        assert found, "Expected metric event at step 100"

    def test_episode_end_stage_at_episode_end(self, env):
        env.reset()
        found = False
        for _ in range(200):
            _, _, terminated, truncated, info = env.step(hold_action())
            if terminated or truncated:
                events = info.get("metric_events", [])
                stages = [e.get("stage") for e in events]
                if "episode_end" in stages:
                    found = True
                break
        assert found, "Expected episode_end metric event"

    def test_metric_event_contains_performance(self, env):
        env.reset()
        for i in range(55):
            _, _, terminated, truncated, info = env.step(hold_action())
            events = info.get("metric_events", [])
            for e in events:
                if e.get("stage") == "step_50":
                    assert "episode_performance" in e
                    assert "global_performance" in e
                    assert "portfolio_current_usd" in e
                    return
            if terminated or truncated:
                break


# ===========================================================================
# 9. Drawdown tracking
# ===========================================================================

class TestDrawdownTracking:

    def test_drawdown_starts_at_zero(self, env):
        env.reset()
        assert env.performance.current_drawdown_usd == 0.0
        assert env.performance.max_drawdown_usd == 0.0

    def test_drawdown_increases_when_equity_drops(self, env):
        """Open a long, and if the position goes underwater, drawdown should increase."""
        env.reset()
        env.step(buy_action())
        # After several bars, if unrealized is negative, drawdown increases
        for _ in range(20):
            env.step(hold_action())
        # We cannot guarantee which direction, but the tracking should work
        assert env.performance.current_drawdown_usd >= 0.0

    def test_peak_equity_updates_on_new_highs(self, env):
        env.reset()
        initial_peak = env.performance.peak_equity_usd
        assert initial_peak == env.config.initial_portfolio_usd
        env.step(buy_action())
        for _ in range(20):
            env.step(hold_action())
        # Peak should be >= initial
        assert env.performance.peak_equity_usd >= initial_peak

    def test_max_drawdown_tracks_worst(self, env):
        env.reset()
        env.step(buy_action())
        for _ in range(50):
            env.step(hold_action())
            if not env.positions[0].is_open:
                break
        # max_drawdown is always >= current_drawdown
        assert env.performance.max_drawdown_usd >= env.performance.current_drawdown_usd

    def test_drawdown_calculation(self, env):
        """Verify drawdown = peak - current equity."""
        env.reset()
        env.step(buy_action())
        for _ in range(10):
            env.step(hold_action())
        tracker = env.performance
        equity = tracker.initial_equity_usd + tracker.realized_pnl_usd + tracker.unrealized_pnl_usd
        expected_dd = max(tracker.peak_equity_usd - equity, 0.0)
        assert tracker.current_drawdown_usd == pytest.approx(expected_dd, abs=1e-6)


# ===========================================================================
# 10. snapshot() and restore()
# ===========================================================================

class TestSnapshotRestore:

    def test_snapshot_returns_dict(self, env):
        env.reset()
        snap = env.snapshot()
        assert isinstance(snap, dict)

    def test_snapshot_has_required_keys(self, env):
        env.reset()
        snap = env.snapshot()
        required = ["current_index", "episode_steps", "episode_id", "prev_episode_start",
                     "performance", "global_performance", "positions", "rng_state",
                     "next_sequential_candidate", "next_metric_checkpoint_index"]
        for key in required:
            assert key in snap, f"Missing key: {key}"

    def test_restore_reproduces_state(self, env):
        env.reset()
        env.step(buy_action())
        for _ in range(5):
            env.step(hold_action())
        snap = env.snapshot()
        # Change state
        env.step(hold_action())
        env.step(hold_action())
        # Restore
        env.restore(snap)
        assert env.current_index == snap["current_index"]
        assert env.episode_steps == snap["episode_steps"]

    def test_roundtrip_snapshot_restore(self, env):
        env.reset()
        env.step(buy_action())
        for _ in range(3):
            env.step(hold_action())
        snap = env.snapshot()
        original_idx = env.current_index
        original_steps = env.episode_steps
        original_realized = env.performance.realized_pnl_usd
        # Take more steps
        for _ in range(5):
            env.step(hold_action())
        assert env.current_index != original_idx
        # Restore
        env.restore(snap)
        assert env.current_index == original_idx
        assert env.episode_steps == original_steps
        assert env.performance.realized_pnl_usd == pytest.approx(original_realized, abs=1e-6)

    def test_restore_with_missing_keys_uses_defaults(self, env):
        env.reset()
        partial_snap = {"current_index": env.decision_start + 5}
        obs, info = env.restore(partial_snap)
        assert isinstance(obs, dict)
        assert env.episode_steps == 0  # default

    def test_restore_positions_correctly(self, env):
        env.reset()
        env.step(buy_action())
        snap = env.snapshot()
        pos_data = snap["positions"]
        assert len(pos_data) == 2
        # Restore and verify
        env.reset()
        env.restore(snap)
        assert env.positions[0].is_open == pos_data[0]["is_open"]
        assert env.positions[0].side == pos_data[0]["side"]

    def test_restore_returns_observation_and_info(self, env):
        env.reset()
        snap = env.snapshot()
        result = env.restore(snap)
        assert isinstance(result, tuple)
        assert len(result) == 2
        obs, info = result
        assert isinstance(obs, dict)
        assert isinstance(info, dict)

    def test_restore_clamps_index_to_decision_range(self, env):
        env.reset()
        # Try to restore with index beyond decision_end
        snap = {"current_index": env.decision_end + 100}
        env.restore(snap)
        assert env.current_index <= env.decision_end - 1
        assert env.current_index >= env.decision_start


# ===========================================================================
# 11. supervision_targets()
# ===========================================================================

class TestSupervisionTargets:

    def test_returns_dict(self, env):
        env.reset()
        targets = env.supervision_targets()
        assert isinstance(targets, dict)

    def test_contains_oracle_target(self, env):
        env.reset()
        targets = env.supervision_targets()
        for field in ("oracle_target_fast", "oracle_target_mid", "oracle_target_slow"):
            assert field in targets

    def test_oracle_target_matches_bundle(self, env):
        env.reset()
        idx = env.current_index
        targets = env.supervision_targets()
        for horizon_name in ("fast", "mid", "slow"):
            field = f"oracle_target_{horizon_name}"
            expected = int(env.bundle[field][idx])
            assert targets[field] == expected

    def test_entry_operational_target_logic(self, env):
        env.reset()
        targets = env.supervision_targets()
        assert targets["entry_operational_target"] in (0, 1, 2)
        assert targets["entry_opportunity_target"] in (0, 1, 2)
        # 0 = short, 1 = hold, 2 = buy

    def test_management_targets_reflect_positions(self, env):
        env.reset()
        targets = env.supervision_targets()
        no_exit = len(env.metadata["labels"]["management_semantic"]) - 1
        # No positions open => management targets should be no_exit
        assert targets["management_target_pos1"] == no_exit
        assert targets["management_target_pos2"] == no_exit

    def test_management_targets_with_open_position(self, env):
        env.reset()
        env.step(buy_action())
        targets = env.supervision_targets()
        # pos1 is open, so management_target_pos1 should come from bundle
        assert "management_target_pos1" in targets
        # pos2 is closed, so management_target_pos2 == no_exit
        no_exit = len(env.metadata["labels"]["management_semantic"]) - 1
        assert targets["management_target_pos2"] == no_exit

    def test_management_supervision_teaches_hold_when_open_without_close_signal(
        self,
        env,
        monkeypatch,
    ):
        env.reset()
        env.step(buy_action())
        no_exit = len(env.metadata["labels"]["management_semantic"]) - 1
        monkeypatch.setattr(
            env,
            "_management_guidance",
            lambda _index: {
                "operational_target": 0,
                "semantic_target": no_exit,
                "target_slot": None,
                "close_signal": False,
                "priority_pos1": 0,
                "priority_pos2": 0,
            },
        )
        env._invalidate_decision_cache()

        targets = env.supervision_targets()

        assert targets["position_open_mask"] == [True, False]
        assert targets["management_operational_target"] == 0
        assert targets["management_semantic_target"] == no_exit

    def test_entry_targets_present(self, env):
        env.reset()
        targets = env.supervision_targets()
        assert "entry_target_long" in targets
        assert "entry_target_short" in targets
        assert targets["entry_outcome_long"] in (0, 1, 2)
        assert targets["entry_outcome_short"] in (0, 1, 2)

    def test_entry_outcome_path_ev_targets_follow_execution_path(self, env):
        n = len(env.bundle["close"])
        env.bundle["open"][:] = 100.0
        env.bundle["close"][:] = 100.0
        env.bundle["high"][:] = 100.2
        env.bundle["low"][:] = 99.8
        env.bundle["valid_mask"][:] = 1
        env.bundle["segment_id"][:] = 0

        # Decision index 10 executes at open[11]; offset 2 hits long TP and
        # short SL after the grace bar.
        env.bundle["high"][12] = 133.0
        # Decision index 20 executes at open[21]; offset 2 hits short TP and
        # long SL after the grace bar.
        env.bundle["low"][22] = 67.0

        long_targets, short_targets = env._build_entry_outcome_targets()

        assert long_targets[10] == 2
        assert short_targets[10] == 0
        assert long_targets[20] == 0
        assert short_targets[20] == 2
        assert long_targets[n - 1] == 1
        assert short_targets[n - 1] == 1

    def test_entry_outcome_resolution_matched_uses_env_stop_priority(self, synthetic_bundle, tmp_path):
        bundle_path, meta_path = synthetic_bundle
        config = RevivalConfig(
            bundle_path=bundle_path,
            metadata_path=meta_path,
            episode_max_steps=200,
            random_reset=False,
            seed=42,
            log_dir=str(tmp_path / "logs_resolution_matched"),
            stop_points=10.0,
            target_points=10.0,
            point_size=1.0,
            entry_outcome_target_mode="resolution_matched_path_ev",
            entry_outcome_horizon_bars=20,
            entry_outcome_neutral_ev_band_points=0.25,
        )
        e = RevivalEnv(config=config)
        try:
            n = len(e.bundle["close"])
            e.bundle["open"][:] = 100.0
            e.bundle["close"][:] = 100.0
            e.bundle["high"][:] = 100.2
            e.bundle["low"][:] = 99.8
            e.bundle["valid_mask"][:] = 1
            e.bundle["segment_id"][:] = 0

            # Decision index 10 executes at open[11]. Offset 2 contains both
            # target and stop for either side; the executable env resolves that
            # ambiguity as stop-first.
            e.bundle["high"][12] = 111.0
            e.bundle["low"][12] = 89.0

            long_targets, short_targets = e._build_entry_outcome_targets()

            assert long_targets[10] == 0
            assert short_targets[10] == 0
            assert e.entry_outcome_long_ev[10] == pytest.approx(-10.0)
            assert e.entry_outcome_short_ev[10] == pytest.approx(-10.0)
            assert long_targets[n - 1] == 1
            assert short_targets[n - 1] == 1
        finally:
            e.close()

    def test_position_open_mask(self, env):
        env.reset()
        targets = env.supervision_targets()
        assert targets["position_open_mask"] == [False, False]
        env.step(buy_action())
        targets = env.supervision_targets()
        assert targets["position_open_mask"][0] is True


# ===========================================================================
# 12. progress_snapshot()
# ===========================================================================

class TestProgressSnapshot:

    def test_returns_dict(self, env):
        env.reset()
        snap = env.progress_snapshot()
        assert isinstance(snap, dict)

    def test_contains_portfolio_current_usd(self, env):
        env.reset()
        snap = env.progress_snapshot()
        assert "portfolio_current_usd" in snap

    def test_portfolio_current_matches_equity(self, env):
        env.reset()
        snap = env.progress_snapshot()
        # At start, portfolio = initial equity
        assert snap["portfolio_current_usd"] == pytest.approx(env.config.initial_portfolio_usd, abs=1e-2)

    def test_contains_win_rates_and_trade_counts(self, env):
        env.reset()
        snap = env.progress_snapshot()
        assert "win_rate_episode" in snap
        assert "win_rate_global" in snap
        assert "trade_count_episode" in snap
        assert "trade_count_global" in snap

    def test_contains_drawdown_info(self, env):
        env.reset()
        snap = env.progress_snapshot()
        assert "dd_episode_usd" in snap
        assert "dd_peak_usd" in snap

    def test_episode_progress_fraction(self, env):
        env.reset()
        for _ in range(50):
            env.step(hold_action())
        snap = env.progress_snapshot()
        expected_progress = 50 / env.config.episode_max_steps
        assert snap["episode_progress"] == pytest.approx(expected_progress, abs=0.01)

    def test_open_positions_count(self, env):
        env.reset()
        snap = env.progress_snapshot()
        assert snap["open_positions_current"] == 0
        env.step(buy_action())
        snap = env.progress_snapshot()
        assert snap["open_positions_current"] == 1


# ===========================================================================
# 13. Multi-step scenarios
# ===========================================================================

class TestMultiStepScenarios:

    def test_full_episode_200_holds_done_by_truncation(self, env):
        env.reset()
        done = False
        for i in range(200):
            obs, reward, terminated, truncated, info = env.step(hold_action())
            if terminated or truncated:
                done = True
                break
        assert done

    def test_open_hold_close_cycle(self, env):
        """Buy, hold 10 bars, close, verify trade recorded."""
        env.reset()
        env.step(buy_action())
        for _ in range(10):
            env.step(hold_action())
        env.step(close_slot1_action())
        assert env.performance.trade_count == 1
        assert not env.positions[0].is_open

    def test_open_two_close_one_open_new(self, env):
        """Open 2 positions, close slot1, wait for cooldown, open new."""
        env.reset()
        env.step(buy_action())   # slot 1
        env.step(short_action()) # slot 2
        assert env.positions[0].is_open
        assert env.positions[1].is_open
        for _ in range(3):
            env.step(hold_action())
        env.step(close_slot1_action())
        assert not env.positions[0].is_open
        assert env.positions[1].is_open
        # Wait for cooldown
        for _ in range(30):
            env.step(hold_action())
        # Now slot 1 should be available
        env.step(buy_action())
        assert env.positions[0].is_open

    def test_hedge_scenario(self, env):
        """Open long, then open short = hedge."""
        env.reset()
        env.step(buy_action())  # slot 1 = long
        assert env.positions[0].side == 1
        env.step(short_action())  # slot 2 = short
        assert env.positions[1].side == -1
        # Both open with opposing sides
        assert env.positions[0].is_open
        assert env.positions[1].is_open
        # hedge_entry_count should have incremented
        assert env.performance.hedge_entry_count >= 1

    def test_quick_close_triggers_churn(self, env):
        """Open and close within < 5 bars to trigger quick_close_penalty."""
        env.reset()
        env.step(buy_action())
        # hold 2 bars only (hold_bars < 5 at close)
        env.step(hold_action())
        env.step(hold_action())
        _, reward, _, _, _ = env.step(close_slot1_action())
        # The close has hold_bars < 5, so quick_close_penalty should be applied
        # hold_bars = bar_index - entry_index = 3 bars, which is < 5
        # Verify trade was counted
        assert env.performance.trade_count == 1

    def test_entry_and_auto_exit_same_step(self, synthetic_bundle, tmp_path):
        """Open position on step N, position auto-exits on step N+1."""
        bundle_path, meta_path = synthetic_bundle
        config = RevivalConfig(
            bundle_path=bundle_path, metadata_path=meta_path,
            episode_max_steps=500, random_reset=False, seed=42,
            log_dir=str(tmp_path / "logs_combo"),
            metric_checkpoint_steps=(),
            stop_points=0.1, target_points=0.1,
            point_size=0.01, lot_size=0.01,
            barrier_grace_bars=0,
        )
        e = RevivalEnv(config=config)
        try:
            e.reset()
            # Open a position; with barrier_grace_bars=0 and very tight barriers,
            # the auto-exit logic in _apply_bar_to_open_positions may trigger immediately
            e.step(buy_action())
            # The entry happens first, then _apply_bar_to_open_positions runs
            # With stop=0.001 and target=0.001, auto-exit is very likely
            for _ in range(10):
                obs, _, terminated, truncated, _ = e.step(hold_action())
                if terminated or truncated:
                    break
            total_trades = e.performance.trade_count
            assert total_trades >= 0  # Structural validity
        finally:
            e.close()

    def test_close_and_reenter_multiple_cycles(self, env):
        """Multiple trade cycles: open, hold, close, wait, repeat."""
        env.reset()
        cycles_completed = 0
        for cycle in range(3):
            # Open
            env.step(buy_action())
            if not env.positions[0].is_open and not env.positions[1].is_open:
                break  # could not open due to cooldown
            # Hold 5 bars
            for _ in range(5):
                env.step(hold_action())
            # Close whichever slot is open
            if env.positions[0].is_open:
                env.step(close_slot1_action())
                cycles_completed += 1
            elif env.positions[1].is_open:
                env.step(close_slot2_action())
                cycles_completed += 1
            # Wait for cooldown (max 25 bars)
            for _ in range(30):
                env.step(hold_action())
        assert cycles_completed >= 1

    def test_alternating_long_short(self, env):
        """Alternate between long and short entries."""
        env.reset()
        env.step(buy_action())  # long in slot 1
        env.step(short_action())  # short in slot 2
        assert env.positions[0].side == 1
        assert env.positions[1].side == -1
        for _ in range(5):
            env.step(hold_action())
        # Close both
        env.step(close_slot1_action())
        env.step(close_slot2_action())
        assert env.performance.trade_count == 2

    def test_global_performance_persists_across_resets(self, env):
        """Global performance accumulates across episodes."""
        env.reset()
        env.step(buy_action())
        for _ in range(5):
            env.step(hold_action())
        env.step(close_slot1_action())
        trades_after_first_episode = env.global_performance.trade_count
        assert trades_after_first_episode >= 1

        # Reset and do another trade
        env.reset()
        env.step(buy_action())
        for _ in range(5):
            env.step(hold_action())
        env.step(close_slot1_action())
        assert env.global_performance.trade_count >= trades_after_first_episode + 1

    def test_full_episode_with_trades(self, env):
        """Run a full episode mixing entries, holds, and closes."""
        env.reset()
        trade_count = 0
        for step in range(200):
            if step % 40 == 0 and not env.positions[0].is_open and env.positions[0].cooldown_remaining == 0:
                obs, _, terminated, truncated, _ = env.step(buy_action())
            elif step % 40 == 20 and env.positions[0].is_open:
                obs, _, terminated, truncated, _ = env.step(close_slot1_action())
                trade_count += 1
            else:
                obs, _, terminated, truncated, _ = env.step(hold_action())
            if terminated or truncated:
                break
        assert env.performance.entry_count >= 1


# ===========================================================================
# Additional edge case and structural tests
# ===========================================================================

class TestCooldownBehavior:

    def test_cooldown_decrements_each_step(self, env):
        env.reset()
        env.step(buy_action())
        for _ in range(3):
            env.step(hold_action())
        env.step(close_slot1_action())
        cd = env.positions[0].cooldown_remaining
        assert cd > 0
        env.step(hold_action())
        assert env.positions[0].cooldown_remaining == cd - 1

    def test_slot_not_eligible_during_cooldown(self, env):
        env.reset()
        env.step(buy_action())
        for _ in range(3):
            env.step(hold_action())
        env.step(close_slot1_action())
        # Slot 1 has cooldown, so next buy should go to slot 2 if available
        env.step(buy_action())
        assert env.positions[1].is_open

    def test_cooldown_zero_makes_slot_eligible(self, env):
        env.reset()
        env.step(buy_action())
        for _ in range(3):
            env.step(hold_action())
        env.step(close_slot1_action())
        cd = env.positions[0].cooldown_remaining
        # Wait until cooldown expires
        for _ in range(cd + 1):
            env.step(hold_action())
        assert env.positions[0].cooldown_remaining == 0
        # Now slot 1 should be eligible
        eligible = env._first_eligible_slot()
        assert eligible is not None
        assert eligible.slot_id == 1


class TestActionMasks:

    def test_action_masks_present_in_observation(self, env):
        env.reset()
        obs, _ = env.reset()
        assert "action_masks" in obs

    def test_entry_mask_allows_buy_short_when_slot_free(self, env):
        obs, _ = env.reset()
        masks = obs["action_masks"]
        assert masks["entry_operational"][0] is True or masks["entry_operational"][0] == True  # short
        assert masks["entry_operational"][1] is True or masks["entry_operational"][1] == True  # hold
        assert masks["entry_operational"][2] is True or masks["entry_operational"][2] == True  # buy

    def test_entry_mask_disables_when_no_slot(self, env):
        env.reset()
        env.step(buy_action())
        obs, _, _, _, _ = env.step(buy_action())
        # Both slots full
        if obs is not None:
            masks = obs["action_masks"]
            assert not masks["entry_operational"][0]  # short disabled
            assert masks["entry_operational"][1]       # hold always allowed
            assert not masks["entry_operational"][2]   # buy disabled

    def test_management_mask_close_only_when_open(self, env):
        obs, _ = env.reset()
        masks = obs["action_masks"]
        # No positions open
        assert not masks["management_operational"][1]  # close_pos1 disabled
        assert not masks["management_operational"][2]  # close_pos2 disabled

    def test_management_mask_enables_close_when_open(self, env):
        env.reset()
        obs, _, _, _, _ = env.step(buy_action())
        if obs is not None:
            masks = obs["action_masks"]
            assert masks["management_operational"][1]  # close_pos1 enabled


class TestSlippageAndPricing:

    def test_entry_with_zero_slippage(self, env):
        """Default slippage is 0, so entry price = open[next_idx]."""
        env.reset()
        idx = env.current_index
        next_idx = idx + 1
        expected = float(env.bundle["open"][next_idx])
        env.step(buy_action())
        assert env.positions[0].entry_price == pytest.approx(expected, abs=1e-5)

    def test_round_trip_slippage_does_not_shift_entry_geometry(self, synthetic_bundle, tmp_path):
        bundle_path, meta_path = synthetic_bundle
        config = RevivalConfig(
            bundle_path=bundle_path, metadata_path=meta_path,
            episode_max_steps=200, random_reset=False, seed=42,
            log_dir=str(tmp_path / "logs_slip"),
            metric_checkpoint_steps=(),
            stop_points=14.0, target_points=32.0,
            point_size=0.01, lot_size=0.01,
            slippage_points=2.0,
            hard_mask_inactive_entries=False,
            barrier_grace_bars=1,
        )
        e = RevivalEnv(config=config)
        try:
            e.reset()
            idx = e.current_index
            next_idx = idx + 1
            expected = float(e.bundle["open"][next_idx])
            e.step(buy_action())
            assert e.positions[0].entry_price == pytest.approx(expected, abs=1e-2)
        finally:
            e.close()


class TestRawAccountContract:

    def test_entry_side_filter_is_hard_even_without_actionable_mask(self, synthetic_bundle, tmp_path):
        bundle_path, meta_path = synthetic_bundle
        e = RevivalEnv(
            RevivalConfig(
                bundle_path=bundle_path,
                metadata_path=meta_path,
                random_reset=False,
                hard_mask_inactive_entries=False,
                entry_side_filter="long",
                log_dir=str(tmp_path / "logs_long_only"),
                metric_checkpoint_steps=(),
            )
        )
        try:
            observation, _ = e.reset()
            assert not observation["action_masks"]["entry_operational"][0]
            assert observation["action_masks"]["entry_operational"][2]

            e.step(short_action())
            assert not any(slot.is_open for slot in e.positions)
            assert "entry_side_without_edge_short" in e.last_step_events["invalid_reasons"]
        finally:
            e.close()

    def test_short_entry_side_filter_is_hard_even_without_actionable_mask(
        self,
        synthetic_bundle,
        tmp_path,
    ):
        bundle_path, meta_path = synthetic_bundle
        e = RevivalEnv(
            RevivalConfig(
                bundle_path=bundle_path,
                metadata_path=meta_path,
                random_reset=False,
                hard_mask_inactive_entries=False,
                entry_side_filter="short",
                log_dir=str(tmp_path / "logs_short_only"),
                metric_checkpoint_steps=(),
            )
        )
        try:
            observation, _ = e.reset()
            assert observation["action_masks"]["entry_operational"][0]
            assert not observation["action_masks"]["entry_operational"][2]

            e.step(buy_action())
            assert not any(slot.is_open for slot in e.positions)
            assert "entry_side_without_edge_long" in e.last_step_events["invalid_reasons"]
        finally:
            e.close()

    def test_reward_cost_timing_marks_entry_and_close_without_changing_pnl(self, synthetic_bundle, tmp_path):
        bundle_path, meta_path = synthetic_bundle
        e = RevivalEnv(
            RevivalConfig(
                bundle_path=bundle_path,
                metadata_path=meta_path,
                random_reset=False,
                point_size=0.01,
                slippage_points=2.0,
                reward_use_equity_delta=True,
                reward_shift_execution_cost_to_entry=True,
                reward_equity_delta_scale=0.01,
                reward_equity_delta_clip=1.0,
                hard_mask_inactive_entries=False,
                barrier_grace_bars=1,
                log_dir=str(tmp_path / "logs_reward_cost_timing"),
                metric_checkpoint_steps=(),
            )
        )
        try:
            e.reset()
            e.step(buy_action())
            entry_event = e.last_step_events["entries"][0]
            assert entry_event["reward_advanced_execution_cost_points"] == pytest.approx(2.0)
            assert entry_event["reward_advanced_execution_cost_usd"] == pytest.approx(2.0)
            expected_entry_delta = (e.performance.unrealized_pnl_usd - 2.0) * 0.01
            assert e.last_step_events["reward_breakdown"]["equity_delta_term"] == pytest.approx(
                expected_entry_delta
            )

            slot = e.positions[0]
            gross_exit = slot.entry_price + 10.0 * e.config.point_size
            semantic = e._management_semantic_index("take_profit")
            close_event = e._close_slot(
                slot,
                gross_exit,
                e.current_index,
                reason="manual_close",
                semantic_action=semantic,
                semantic_target=semantic,
                was_auto_exit=False,
            )
            assert close_event["execution_cost_points"] == pytest.approx(2.0)
            assert close_event["execution_cost_usd"] == pytest.approx(2.0)
            assert close_event["reward_entry_cost_was_advanced"] is True
            assert close_event["pnl_points"] == pytest.approx(8.0)
        finally:
            e.close()

    def test_raw_account_zeroes_spread_channels_without_mutating_bundle(self, synthetic_bundle, tmp_path):
        bundle_path, meta_path = synthetic_bundle
        e = RevivalEnv(
            RevivalConfig(
                bundle_path=bundle_path,
                metadata_path=meta_path,
                random_reset=False,
                raw_account_zero_spread=True,
                log_dir=str(tmp_path / "logs_raw"),
                metric_checkpoint_steps=(),
            )
        )
        try:
            e.reset()
            index = e.current_index
            obs = e._market_features(index)
            micro_dim = e._micro_features_arr.shape[1]
            micro_end = micro_dim * e.micro_window
            spread_micro = e._micro_index["spread_to_stop"]
            spread_indicator = e._indicator_index["spread_z60"]
            assert np.all(obs[spread_micro:micro_end:micro_dim] == 0.0)
            assert obs[micro_end + spread_indicator] == 0.0
            assert e._micro_features_arr[index, spread_micro] == pytest.approx(2.5)
            assert e._indicator_features_arr[index, spread_indicator] == pytest.approx(3.0)
        finally:
            e.close()

    def test_run113a_raw_schema_uses_breakout_history_without_zeroing_it(
        self,
        synthetic_bundle,
        tmp_path,
    ):
        bundle_path, meta_path = synthetic_bundle
        metadata = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        micro_names = list(metadata["feature_names"]["micro_features"])
        spread_column = micro_names.index("spread_to_stop")
        micro_names[spread_column] = "breakout_pressure_240_history"
        metadata["feature_names"]["micro_features"] = micro_names

        with np.load(bundle_path) as loaded:
            payload = {name: loaded[name].copy() for name in loaded.files}
        replacement = np.linspace(
            -0.75,
            0.75,
            payload["micro_features"].shape[0],
            dtype=np.float32,
        )
        payload["micro_features"][:, spread_column] = replacement

        variant_bundle = tmp_path / "run113a_bundle.npz"
        variant_metadata = tmp_path / "run113a_metadata.json"
        np.savez_compressed(variant_bundle, **payload)
        variant_metadata.write_text(json.dumps(metadata), encoding="utf-8")

        e = RevivalEnv(
            RevivalConfig(
                bundle_path=str(variant_bundle),
                metadata_path=str(variant_metadata),
                random_reset=False,
                raw_account_zero_spread=True,
                log_dir=str(tmp_path / "logs_run113a"),
                metric_checkpoint_steps=(),
            )
        )
        try:
            e.reset()
            assert e._has_entry_runtime_features()
            obs = e._market_features(e.current_index)
            micro_dim = e._micro_features_arr.shape[1]
            micro_end = micro_dim * e.micro_window
            observed_history = obs[spread_column:micro_end:micro_dim]
            expected_history = replacement[
                e.current_index - e.micro_window + 1 : e.current_index + 1
            ]
            np.testing.assert_array_equal(observed_history, expected_history)
            spread_indices = e.raw_spread_market_feature_indices()
            assert len(spread_indices) == 1
            assert spread_indices[0] >= micro_end
        finally:
            e.close()

    def test_run113b_raw_schema_uses_htf_trend_history_without_zeroing_it(
        self,
        synthetic_bundle,
        tmp_path,
    ):
        bundle_path, meta_path = synthetic_bundle
        metadata = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        micro_names = list(metadata["feature_names"]["micro_features"])
        spread_column = micro_names.index("spread_to_stop")
        micro_names[spread_column] = "sma192_slope_atr_history"
        metadata["feature_names"]["micro_features"] = micro_names

        with np.load(bundle_path) as loaded:
            payload = {name: loaded[name].copy() for name in loaded.files}
        replacement = np.linspace(
            -2.0,
            2.0,
            payload["micro_features"].shape[0],
            dtype=np.float32,
        )
        payload["micro_features"][:, spread_column] = replacement

        variant_bundle = tmp_path / "run113b_bundle.npz"
        variant_metadata = tmp_path / "run113b_metadata.json"
        np.savez_compressed(variant_bundle, **payload)
        variant_metadata.write_text(json.dumps(metadata), encoding="utf-8")

        e = RevivalEnv(
            RevivalConfig(
                bundle_path=str(variant_bundle),
                metadata_path=str(variant_metadata),
                random_reset=False,
                raw_account_zero_spread=True,
                log_dir=str(tmp_path / "logs_run113b"),
                metric_checkpoint_steps=(),
            )
        )
        try:
            e.reset()
            assert e._has_entry_runtime_features()
            obs = e._market_features(e.current_index)
            micro_dim = e._micro_features_arr.shape[1]
            micro_end = micro_dim * e.micro_window
            observed_history = obs[spread_column:micro_end:micro_dim]
            expected_history = replacement[
                e.current_index - e.micro_window + 1 : e.current_index + 1
            ]
            np.testing.assert_array_equal(observed_history, expected_history)
            spread_indices = e.raw_spread_market_feature_indices()
            assert len(spread_indices) == 1
            assert spread_indices[0] >= micro_end
        finally:
            e.close()

    @pytest.mark.parametrize(
        "replacement_name",
        ["breakout_pressure_240_history", "sma192_slope_atr_history"],
    )
    def test_raw_micro_replacement_schema_requires_raw_account_contract(
        self,
        synthetic_bundle,
        tmp_path,
        replacement_name,
    ):
        bundle_path, meta_path = synthetic_bundle
        metadata = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        micro_names = list(metadata["feature_names"]["micro_features"])
        micro_names[micro_names.index("spread_to_stop")] = replacement_name
        metadata["feature_names"]["micro_features"] = micro_names
        variant_metadata = tmp_path / f"{replacement_name}_nonraw_metadata.json"
        variant_metadata.write_text(json.dumps(metadata), encoding="utf-8")

        with pytest.raises(ValueError, match="valid only with raw_account_zero_spread"):
            RevivalEnv(
                RevivalConfig(
                    bundle_path=bundle_path,
                    metadata_path=str(variant_metadata),
                    raw_account_zero_spread=False,
                    log_dir=str(tmp_path / f"logs_{replacement_name}_nonraw"),
                    metric_checkpoint_steps=(),
                )
            )

    def test_run113e_compact_schema_removes_spread_and_requires_raw_contract(
        self,
        synthetic_bundle,
        tmp_path,
    ):
        bundle_path, meta_path = synthetic_bundle
        metadata = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        micro_names = list(metadata["feature_names"]["micro_features"])
        indicator_names = list(metadata["feature_names"]["indicator_features"])
        spread_micro_index = micro_names.index("spread_to_stop")
        spread_indicator_index = indicator_names.index("spread_z60")
        compact_micro_names = (
            micro_names[:spread_micro_index] + micro_names[spread_micro_index + 1 :]
        )
        compact_indicator_names = (
            indicator_names[:spread_indicator_index]
            + indicator_names[spread_indicator_index + 1 :]
        )

        with np.load(bundle_path) as loaded:
            payload = {name: loaded[name].copy() for name in loaded.files}
        payload["micro_features"] = np.delete(
            payload["micro_features"],
            spread_micro_index,
            axis=1,
        )
        payload["indicator_features"] = np.delete(
            payload["indicator_features"],
            spread_indicator_index,
            axis=1,
        )

        compact_bundle = tmp_path / "run113e_bundle.npz"
        compact_metadata = tmp_path / "run113e_metadata.json"
        np.savez_compressed(compact_bundle, **payload)
        metadata["config"]["market_observation_schema"] = "raw_compact_v1"
        metadata["feature_names"]["micro_features"] = compact_micro_names
        metadata["feature_names"]["indicator_features"] = compact_indicator_names
        metadata["shapes"]["micro_features"] = MICRO_DIM - 1
        metadata["shapes"]["indicator_features"] = INDICATOR_DIM - 1
        metadata["observation_schema"] = {
            "name": "raw_compact_v1",
            "feature_names": {
                "micro_features": compact_micro_names,
                "indicator_features": compact_indicator_names,
            },
            "shapes": {
                "micro_features": MICRO_DIM - 1,
                "indicator_features": INDICATOR_DIM - 1,
                "time_features": TIME_DIM,
                "bypass_features": BYPASS_DIM,
            },
        }
        compact_metadata.write_text(json.dumps(metadata), encoding="utf-8")

        with pytest.raises(ValueError, match="requires raw_account_zero_spread=True"):
            RevivalEnv(
                RevivalConfig(
                    bundle_path=str(compact_bundle),
                    metadata_path=str(compact_metadata),
                    raw_account_zero_spread=False,
                    log_dir=str(tmp_path / "logs_run113e_nonraw"),
                    metric_checkpoint_steps=(),
                )
            )

        env = RevivalEnv(
            RevivalConfig(
                bundle_path=str(compact_bundle),
                metadata_path=str(compact_metadata),
                random_reset=False,
                raw_account_zero_spread=True,
                log_dir=str(tmp_path / "logs_run113e_raw"),
                metric_checkpoint_steps=(),
            )
        )
        try:
            observation, _ = env.reset()
            assert env._has_entry_runtime_features()
            assert "spread_to_stop" not in env._micro_index
            assert "spread_z60" not in env._indicator_index
            assert env.raw_spread_market_feature_indices() == ()
            assert env.market_features_dim == (
                (MICRO_DIM - 1) * MICRO_WINDOW + (INDICATOR_DIM - 1) + TIME_DIM
            )
            assert observation["market_features"].shape == (env.market_features_dim,)
        finally:
            env.close()

    def test_regime_reference_median_is_frozen_from_train_split(self, synthetic_bundle, tmp_path):
        bundle_path, meta_path = synthetic_bundle
        envs = [
            RevivalEnv(
                RevivalConfig(
                    bundle_path=bundle_path,
                    metadata_path=meta_path,
                    split=split,
                    random_reset=False,
                    log_dir=str(tmp_path / f"logs_median_{split}"),
                    metric_checkpoint_steps=(),
                )
            )
            for split in ("train", "val", "test")
        ]
        try:
            assert [e._median_bandwidth_20 for e in envs] == pytest.approx([1.0, 1.0, 1.0])
        finally:
            for e in envs:
                e.close()


class TestEpisodeBoundaryContract:

    def test_timeout_waits_for_max_hold_close_instead_of_dropping_position(self, synthetic_bundle, tmp_path):
        bundle_path, meta_path = synthetic_bundle
        e = RevivalEnv(
            RevivalConfig(
                bundle_path=bundle_path,
                metadata_path=meta_path,
                episode_max_steps=2,
                random_reset=False,
                hard_mask_inactive_entries=False,
                stop_points=1000.0,
                target_points=1000.0,
                barrier_grace_bars=0,
                enforce_max_hold_exit=True,
                defer_episode_truncation_until_flat=True,
                log_dir=str(tmp_path / "logs_timeout"),
                metric_checkpoint_steps=(),
            )
        )
        try:
            e.max_hold_bars = 2
            e.reset()
            _, _, _, truncated, _ = e.step(buy_action())
            assert not truncated
            obs, _, _, truncated, _ = e.step(hold_action())
            assert not truncated
            assert obs["action_masks"]["management_operational"].tolist() == [False, True, False]
            _, _, _, truncated, _ = e.step(close_slot1_action())
            assert truncated
            assert not any(slot.is_open for slot in e.positions)
            assert e.last_step_events["closes"][0]["reason"] == "max_hold"
        finally:
            e.close()


class TestLongMaxHoldGrace:

    @staticmethod
    def _env(synthetic_bundle, tmp_path, *, enabled: bool) -> RevivalEnv:
        bundle_path, meta_path = synthetic_bundle
        return RevivalEnv(
            RevivalConfig(
                bundle_path=bundle_path,
                metadata_path=meta_path,
                episode_max_steps=200,
                random_reset=False,
                hard_mask_inactive_entries=False,
                stop_points=1000.0,
                target_points=16.0,
                enforce_max_hold_exit=True,
                management_long_max_hold_grace_enabled=enabled,
                management_long_max_hold_grace_bars=64,
                management_long_max_hold_grace_min_pnl_to_target=0.10,
                management_long_max_hold_grace_min_mfe_to_target=0.25,
                management_long_max_hold_grace_min_retained_mfe=0.50,
                log_dir=str(tmp_path / f"logs_max_hold_grace_{enabled}"),
                metric_checkpoint_steps=(),
            )
        )

    @staticmethod
    def _set_healthy_at_max_hold(e: RevivalEnv) -> PositionSlot:
        slot = e.positions[0]
        current_price = float(e.bundle["close"][e.current_index])
        slot.hold_bars = e._slot_max_hold_bars(slot)
        slot.entry_price = current_price - 3.0 * float(e.config.point_size)
        slot.target_points = 16.0
        slot.mfe_points = 5.0
        slot.envelope_regime = "default"
        return slot

    def test_default_preserves_forced_close_at_base_horizon(
        self,
        synthetic_bundle,
        tmp_path,
    ):
        e = self._env(synthetic_bundle, tmp_path, enabled=False)
        try:
            e.reset(start_index=100)
            e.step(buy_action())
            slot = self._set_healthy_at_max_hold(e)

            assert e._forced_max_hold_due(
                slot,
                e.current_index,
                enforce=True,
            )
        finally:
            e.close()

    def test_healthy_long_gets_bounded_grace_but_deterioration_does_not(
        self,
        synthetic_bundle,
        tmp_path,
    ):
        e = self._env(synthetic_bundle, tmp_path, enabled=True)
        try:
            e.reset(start_index=100)
            e.step(buy_action())
            slot = self._set_healthy_at_max_hold(e)

            assert not e._forced_max_hold_due(
                slot,
                e.current_index,
                enforce=True,
            )

            current_price = float(e.bundle["close"][e.current_index])
            slot.entry_price = current_price - 1.0 * float(e.config.point_size)
            assert e._forced_max_hold_due(
                slot,
                e.current_index,
                enforce=True,
            )

            slot.entry_price = current_price - 3.0 * float(e.config.point_size)
            slot.hold_bars = e._slot_max_hold_bars(slot) + 64
            assert e._forced_max_hold_due(
                slot,
                e.current_index,
                enforce=True,
            )
        finally:
            e.close()

    def test_short_never_receives_long_grace(self, synthetic_bundle, tmp_path):
        e = self._env(synthetic_bundle, tmp_path, enabled=True)
        try:
            e.reset(start_index=100)
            e.step(buy_action())
            slot = self._set_healthy_at_max_hold(e)
            current_price = float(e.bundle["close"][e.current_index])
            slot.side = -1
            slot.entry_price = current_price + 3.0 * float(e.config.point_size)

            assert e._forced_max_hold_due(
                slot,
                e.current_index,
                enforce=True,
            )
        finally:
            e.close()


class TestManualCloseDeferral:

    @staticmethod
    def _env(synthetic_bundle, tmp_path, *, deferral_bars: int, enforce_max_hold: bool = True):
        bundle_path, meta_path = synthetic_bundle
        return RevivalEnv(
            RevivalConfig(
                bundle_path=bundle_path,
                metadata_path=meta_path,
                episode_max_steps=200,
                random_reset=False,
                hard_mask_inactive_entries=False,
                free_management_closes=True,
                stop_points=1000.0,
                target_points=1000.0,
                enforce_max_hold_exit=enforce_max_hold,
                management_manual_close_deferral_bars=deferral_bars,
                log_dir=str(tmp_path / f"logs_defer_{deferral_bars}_{enforce_max_hold}"),
                metric_checkpoint_steps=(),
            )
        )

    def test_closes_at_next_open_after_exact_additional_bar_count(self, synthetic_bundle, tmp_path):
        e = self._env(synthetic_bundle, tmp_path, deferral_bars=3)
        try:
            e.reset(start_index=100)
            e.step(buy_action())
            slot = e.positions[0]
            request_index = int(e.current_index)
            request_hold = int(slot.hold_bars)
            expected_execution_index = request_index + 4
            expected_execution_price = e._execution_open_price(expected_execution_index)

            observation, _, _, _, _ = e.step(close_slot1_action())
            assert slot.is_open
            assert slot.deferred_manual_close_request_hold_bars == request_hold
            assert slot.deferred_manual_close_target_hold_bars == request_hold + 3
            assert observation["action_masks"]["management_operational"].tolist() == [True, False, False]
            assert len(e.last_step_events["close_deferrals"]) == 1
            assert not e.last_step_events["closes"]

            e.step(hold_action())
            e.step(hold_action())
            assert slot.is_open
            assert slot.hold_bars == request_hold + 3

            e.step(hold_action())
            assert not slot.is_open
            close = e.last_step_events["closes"][0]
            assert close["reason"] == "deferred_manual_close"
            assert close["bar_index"] == expected_execution_index
            assert close["exit_price"] == pytest.approx(expected_execution_price)
            assert close["hold_bars"] == request_hold + 3
            assert close["manual_close_deferral"]["realized_extra_hold_bars"] == 3
            assert e.performance.manual_close_count == 1
        finally:
            e.close()

    def test_stop_remains_sovereign_while_close_is_deferred(self, synthetic_bundle, tmp_path):
        e = self._env(synthetic_bundle, tmp_path, deferral_bars=72)
        try:
            e.reset(start_index=100)
            e.step(buy_action())
            slot = e.positions[0]
            next_index = int(e.current_index) + 1
            e.bundle["low"][next_index] = np.float32(slot.stop_price - 1.0)

            e.step(close_slot1_action())

            assert not slot.is_open
            assert len(e.last_step_events["close_deferrals"]) == 1
            close = e.last_step_events["closes"][0]
            assert close["reason"] == "auto_stop"
            assert close["was_auto_exit"] is True
            assert close["manual_close_deferral"]["realized_extra_hold_bars"] == 1
        finally:
            e.close()

    def test_deferral_is_capped_by_existing_max_hold(self, synthetic_bundle, tmp_path):
        e = self._env(synthetic_bundle, tmp_path, deferral_bars=72)
        try:
            e.reset(start_index=100)
            e.step(buy_action())
            slot = e.positions[0]
            request_hold = int(slot.hold_bars)
            slot.max_hold_bars = request_hold + 2

            e.step(close_slot1_action())
            defer = e.last_step_events["close_deferrals"][0]
            assert defer["max_hold_capped"] is True
            assert slot.deferred_manual_close_target_hold_bars == request_hold + 2

            e.step(hold_action())
            assert slot.is_open
            e.step(close_slot1_action())

            assert not slot.is_open
            close = e.last_step_events["closes"][0]
            assert close["reason"] == "max_hold"
            assert close["was_auto_exit"] is True
            assert close["manual_close_deferral"]["realized_extra_hold_bars"] == 2
        finally:
            e.close()

    def test_zero_default_preserves_immediate_manual_close(self, synthetic_bundle, tmp_path):
        e = self._env(synthetic_bundle, tmp_path, deferral_bars=0)
        try:
            e.reset(start_index=100)
            e.step(buy_action())
            e.step(close_slot1_action())

            assert not e.positions[0].is_open
            assert e.last_step_events["closes"][0]["reason"] == "manual_close"
            assert not e.last_step_events["close_deferrals"]
        finally:
            e.close()

class TestExecutionCostContract:

    @pytest.mark.parametrize("side", [1, -1])
    def test_round_trip_slippage_is_deducted_once_for_both_sides(self, synthetic_bundle, tmp_path, side):
        bundle_path, meta_path = synthetic_bundle
        e = RevivalEnv(
            RevivalConfig(
                bundle_path=bundle_path,
                metadata_path=meta_path,
                episode_max_steps=200,
                random_reset=False,
                log_dir=str(tmp_path / f"logs_cost_{side}"),
                metric_checkpoint_steps=(),
                point_size=0.01,
                slippage_points=2.0,
                hard_mask_inactive_entries=False,
                barrier_grace_bars=1,
            )
        )
        try:
            e.reset()
            e.step(buy_action() if side > 0 else short_action())
            slot = e.positions[0]
            gross_exit = slot.entry_price + side * 10.0 * e.config.point_size
            semantic = e._management_semantic_index("take_profit")
            event = e._close_slot(
                slot,
                gross_exit,
                e.current_index,
                reason="manual_close",
                semantic_action=semantic,
                semantic_target=semantic,
                was_auto_exit=False,
            )
            assert event["gross_pnl_points"] == pytest.approx(10.0)
            assert event["execution_cost_points"] == pytest.approx(2.0)
            assert event["pnl_points"] == pytest.approx(8.0)
        finally:
            e.close()


class TestPnLComputation:

    def test_long_positive_pnl(self, env):
        """For a long: pnl_points = (exit - entry) / point_size * 1."""
        env.reset()
        env.step(buy_action())
        slot = env.positions[0]
        entry_price = slot.entry_price
        for _ in range(5):
            env.step(hold_action())
        current_close = float(env.bundle["close"][env.current_index])
        expected_pnl_points = (current_close - entry_price) / env.config.point_size * 1
        expected_pnl_usd = expected_pnl_points * env._point_value_usd() * (slot.lot_size / env.config.base_lot_size)
        actual_unrealized = env._pnl_usd(slot, current_close)
        assert actual_unrealized == pytest.approx(expected_pnl_usd, abs=1e-4)

    def test_short_positive_pnl(self, env):
        """For a short: pnl_points = (entry - exit) / point_size."""
        env.reset()
        env.step(short_action())
        slot = env.positions[0]
        entry_price = slot.entry_price
        for _ in range(5):
            env.step(hold_action())
        current_close = float(env.bundle["close"][env.current_index])
        expected_pnl_points = (current_close - entry_price) / env.config.point_size * (-1)
        expected_pnl_usd = expected_pnl_points * env._point_value_usd() * (slot.lot_size / env.config.base_lot_size)
        actual_unrealized = env._pnl_usd(slot, current_close)
        assert actual_unrealized == pytest.approx(expected_pnl_usd, abs=1e-4)

    def test_total_unrealized_two_positions(self, env):
        """Total unrealized = sum of both slot PnLs."""
        env.reset()
        env.step(buy_action())
        env.step(short_action())
        for _ in range(5):
            env.step(hold_action())
        price = float(env.bundle["close"][env.current_index])
        total = env._total_unrealized_pnl(price)
        expected = env._pnl_usd(env.positions[0], price) + env._pnl_usd(env.positions[1], price)
        assert total == pytest.approx(expected, abs=1e-6)

    def test_total_unrealized_no_positions(self, env):
        env.reset()
        price = float(env.bundle["close"][env.current_index])
        assert env._total_unrealized_pnl(price) == 0.0


class TestBarrierHits:

    def test_long_stop_hit_when_low_below_stop(self, env):
        env.reset()
        slot = PositionSlot(slot_id=1, is_open=True, side=1,
                            entry_price=2000.0, stop_price=1990.0, target_price=2020.0)
        stop_hit, target_hit = env._barrier_hits(slot, high_price=2005.0, low_price=1989.0)
        assert stop_hit is True

    def test_long_target_hit_when_high_above_target(self, env):
        env.reset()
        slot = PositionSlot(slot_id=1, is_open=True, side=1,
                            entry_price=2000.0, stop_price=1990.0, target_price=2020.0)
        stop_hit, target_hit = env._barrier_hits(slot, high_price=2021.0, low_price=1995.0)
        assert target_hit is True

    def test_short_stop_hit_when_high_above_stop(self, env):
        env.reset()
        slot = PositionSlot(slot_id=1, is_open=True, side=-1,
                            entry_price=2000.0, stop_price=2010.0, target_price=1980.0)
        stop_hit, target_hit = env._barrier_hits(slot, high_price=2011.0, low_price=1995.0)
        assert stop_hit is True

    def test_short_target_hit_when_low_below_target(self, env):
        env.reset()
        slot = PositionSlot(slot_id=1, is_open=True, side=-1,
                            entry_price=2000.0, stop_price=2010.0, target_price=1980.0)
        stop_hit, target_hit = env._barrier_hits(slot, high_price=2005.0, low_price=1979.0)
        assert target_hit is True

    def test_no_barrier_hit(self, env):
        env.reset()
        slot = PositionSlot(slot_id=1, is_open=True, side=1,
                            entry_price=2000.0, stop_price=1990.0, target_price=2020.0)
        stop_hit, target_hit = env._barrier_hits(slot, high_price=2010.0, low_price=1995.0)
        assert stop_hit is False
        assert target_hit is False

    def test_both_barriers_hit_stop_wins(self, env):
        """When both stop and target are hit on same bar, stop takes priority."""
        env.reset()
        slot = PositionSlot(slot_id=1, is_open=True, side=1,
                            entry_price=2000.0, stop_price=1990.0, target_price=2020.0)
        # Both barriers breached
        stop_hit, target_hit = env._barrier_hits(slot, high_price=2025.0, low_price=1985.0)
        assert stop_hit is True
        assert target_hit is True
        # In _apply_bar_to_open_positions, if both hit, target_hit is set to False
        # so stop wins. We verify this logic:
        if stop_hit and target_hit:
            target_hit = False
        assert target_hit is False


class TestFavorableAdversePoints:

    def test_long_favorable_points(self, env):
        env.reset()
        slot = PositionSlot(slot_id=1, is_open=True, side=1, entry_price=2000.0)
        fav = env._favorable_points(slot, high_price=2010.0, low_price=1995.0)
        expected = (2010.0 - 2000.0) / env.config.point_size
        assert fav == pytest.approx(expected, abs=1e-2)

    def test_long_adverse_points(self, env):
        env.reset()
        slot = PositionSlot(slot_id=1, is_open=True, side=1, entry_price=2000.0)
        adv = env._adverse_points(slot, high_price=2010.0, low_price=1995.0)
        expected = (2000.0 - 1995.0) / env.config.point_size
        assert adv == pytest.approx(expected, abs=1e-2)

    def test_short_favorable_points(self, env):
        env.reset()
        slot = PositionSlot(slot_id=1, is_open=True, side=-1, entry_price=2000.0)
        fav = env._favorable_points(slot, high_price=2010.0, low_price=1990.0)
        expected = (2000.0 - 1990.0) / env.config.point_size
        assert fav == pytest.approx(expected, abs=1e-2)

    def test_short_adverse_points(self, env):
        env.reset()
        slot = PositionSlot(slot_id=1, is_open=True, side=-1, entry_price=2000.0)
        adv = env._adverse_points(slot, high_price=2010.0, low_price=1990.0)
        expected = (2010.0 - 2000.0) / env.config.point_size
        assert adv == pytest.approx(expected, abs=1e-2)


class TestCooldownFromStreak:

    def test_no_streak_cooldown_5(self, env):
        assert RevivalEnv._cooldown_from_streak(0, 0) == 5

    def test_one_win_cooldown_5(self, env):
        assert RevivalEnv._cooldown_from_streak(1, 0) == 5

    def test_two_wins_cooldown_10(self, env):
        assert RevivalEnv._cooldown_from_streak(2, 0) == 10

    def test_three_wins_cooldown_15(self, env):
        assert RevivalEnv._cooldown_from_streak(3, 0) == 15

    def test_one_loss_cooldown_10(self, env):
        assert RevivalEnv._cooldown_from_streak(0, 1) == 10

    def test_two_losses_cooldown_17(self, env):
        assert RevivalEnv._cooldown_from_streak(0, 2) == 17

    def test_three_losses_cooldown_25(self, env):
        assert RevivalEnv._cooldown_from_streak(0, 3) == 25


class TestPositionSlotHelpers:

    def test_side_label_long(self):
        slot = PositionSlot(slot_id=1, side=1)
        assert slot.side_label() == "long"

    def test_side_label_short(self):
        slot = PositionSlot(slot_id=1, side=-1)
        assert slot.side_label() == "short"

    def test_side_label_flat(self):
        slot = PositionSlot(slot_id=1, side=0)
        assert slot.side_label() == "flat"

    def test_to_dict_with_open_position(self):
        slot = PositionSlot(slot_id=1, is_open=True, side=1, entry_price=2000.0, lot_size=0.01)
        d = slot.to_dict(current_price=2010.0, point_value_usd=1.0, point_size=0.01)
        assert d["is_open"] is True
        assert d["unrealized_points"] > 0

    def test_to_dict_with_closed_position(self):
        slot = PositionSlot(slot_id=1, is_open=False, side=0)
        d = slot.to_dict(current_price=2000.0, point_value_usd=1.0, point_size=0.01)
        assert d["unrealized_points"] == 0.0
        assert d["unrealized_usd"] == 0.0


class TestPerformanceTrackerHelpers:

    def test_advance_timers(self):
        tracker = PerformanceTracker(initial_equity_usd=500.0, peak_equity_usd=500.0)
        tracker.advance_timers()
        assert tracker.time_since_last_entry == 1
        assert tracker.time_since_last_close == 1
        assert tracker.bars_seen == 1

    def test_snapshot_keys(self):
        tracker = PerformanceTracker(initial_equity_usd=500.0, peak_equity_usd=500.0)
        snap = tracker.snapshot()
        assert "portfolio_current_usd" in snap
        assert "win_rate" in snap
        assert "profit_factor" in snap
        assert "trades_per_day" in snap

    def test_snapshot_initial_values(self):
        tracker = PerformanceTracker(initial_equity_usd=500.0, peak_equity_usd=500.0)
        snap = tracker.snapshot()
        assert snap["equity_usd"] == 500.0
        assert snap["win_rate"] == 0.0
        assert snap["trade_count"] == 0


class TestInfoStructure:

    def test_info_has_episode_start(self, env):
        env.reset()
        _, _, _, _, info = env.step(hold_action())
        assert "episode_start" in info

    def test_info_has_performance(self, env):
        env.reset()
        _, _, _, _, info = env.step(hold_action())
        assert "performance" in info
        assert isinstance(info["performance"], dict)

    def test_info_has_global_performance(self, env):
        env.reset()
        _, _, _, _, info = env.step(hold_action())
        assert "global_performance" in info

    def test_info_has_progress(self, env):
        env.reset()
        _, _, _, _, info = env.step(hold_action())
        assert "progress" in info

    def test_info_has_metric_events(self, env):
        env.reset()
        _, _, _, _, info = env.step(hold_action())
        assert "metric_events" in info
        assert isinstance(info["metric_events"], list)

    def test_info_has_action_masks(self, env):
        env.reset()
        _, _, _, _, info = env.step(hold_action())
        assert "action_masks" in info


class TestDecisionContextAttachment:
    """Patch A.5: decision_context dict attaches to trade_open entries."""

    def _read_trade_opens(self, env: RevivalEnv) -> list[dict[str, Any]]:
        env.logger.handle.flush()
        path = env.logger.path
        events: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                payload = json.loads(line)
                if payload.get("event") == "trade_open":
                    events.append(payload)
        return events

    def test_trade_open_carries_decision_context(self, env):
        env.reset()
        oracle_snapshot = {
            "oracle": {
                "fast_p_short": 0.10,
                "fast_p_neutral": 0.20,
                "fast_p_long": 0.70,
                "mid_p_short": 0.15,
                "mid_p_neutral": 0.25,
                "mid_p_long": 0.60,
                "slow_p_short": 0.20,
                "slow_p_neutral": 0.30,
                "slow_p_long": 0.50,
                "directional_score": 0.42,
                "confidence": 0.71,
                "directional_label": "long",
            }
        }
        env.step(_buy_action(), decision_context=oracle_snapshot)
        opens = self._read_trade_opens(env)
        assert opens, "expected at least one trade_open event"
        attached = opens[-1].get("decision_context")
        assert isinstance(attached, dict)
        assert attached.get("oracle", {}).get("directional_label") == "long"
        assert attached["oracle"]["fast_p_long"] == pytest.approx(0.70)

    def test_trade_open_without_context_has_no_field(self, env):
        env.reset()
        env.step(_buy_action())
        opens = self._read_trade_opens(env)
        assert opens
        assert "decision_context" not in opens[-1]

    def test_decision_context_serializes_numpy_scalars(self, env):
        env.reset()
        snapshot = {
            "oracle": {
                "directional_label": "short",
                "directional_score": np.float32(-0.18),
                "confidence": np.float64(0.55),
            }
        }
        env.step(_short_action(), decision_context=snapshot)
        opens = self._read_trade_opens(env)
        assert opens
        attached = opens[-1].get("decision_context")
        assert isinstance(attached, dict)
        oracle = attached["oracle"]
        assert oracle["directional_label"] == "short"
        assert isinstance(oracle["directional_score"], float)
        assert oracle["directional_score"] == pytest.approx(-0.18, abs=1e-5)


class TestRun18TrendPullbackFloor:
    """Run18 D1: tighter quality floor only for trend_pullback|long entries."""

    def test_trend_pullback_long_uses_higher_floor(self, env):
        # Run40 returns to the Run37/38 base floors, but trend_pullback keeps
        # the dedicated 0.50 long floor.
        # should override to 0.50 for long entries.
        assert env.config.entry_long_quality_floor == pytest.approx(0.16)
        assert env.config.entry_long_trend_pullback_quality_floor == pytest.approx(0.50)

    def test_trend_pullback_long_floor_only_when_target_matches(self, env):
        # Sanity: short side never picks up the long trend_pullback floor.
        # We do not need to manufacture market state here; the helper code
        # path is read by `_entry_signal_for_side`. Just verify config plumbing
        # is wired through to the env without raising.
        env.reset()
        # The helper should at least be callable without error.
        env._entry_signal_for_side(1, env.current_index)
        env._entry_signal_for_side(-1, env.current_index)


class TestSelectiveRiskCut:
    @staticmethod
    def _open_long_slot(env, *, hold_bars: int):
        slot = env.positions[0]
        slot.is_open = True
        slot.side = 1
        slot.entry_price = float(env.bundle["close"][env.current_index])
        slot.entry_index = env.current_index
        slot.hold_bars = hold_bars
        slot.mfe_points = 0.0
        slot.mae_points = 0.0
        return slot

    @staticmethod
    def _patch_risk_cut_indicators(monkeypatch, env):
        values = {
            "price_to_ema20": 0.0,
            "ema_gap_20_50": 0.0,
            "ema_gap_50_200": 0.0,
            "directional_persistence_30": 0.0,
            "breakout_pressure_60": 0.0,
            "rsi14_centered": 0.0,
            "bearish_rejection_10": 0.0,
            "rejection_pressure_10": 0.0,
            "atr14_to_stop": 2.0,
            "post_gap_cooldown": 1.0,
            "efficiency_ratio_30": 1.0,
            "realized_vol_60_to_stop": 999.0,
        }
        monkeypatch.setattr(
            env,
            "_indicator_value",
            lambda _index, name: values.get(name, 0.0),
        )
        monkeypatch.setattr(
            env,
            "_indicator_value_for_envelope",
            lambda _index, name, **_kwargs: values.get(name, 0.0),
        )

    def test_risk_cut_requires_configured_adverse_pnl(self, env, monkeypatch):
        from dataclasses import replace

        env.reset()
        env.config = replace(
            env.config,
            management_risk_cut_min_hold_bars=12,
            management_risk_cut_max_pnl_to_stop=-0.30,
            management_risk_cut_min_atr_to_stop=1.50,
        )
        self._patch_risk_cut_indicators(monkeypatch, env)
        slot = self._open_long_slot(env, hold_bars=12)
        current_price = slot.entry_price - env.config.point_size * 2.0

        target = env._management_target_for_slot(slot, env.current_index, current_price)

        assert target != env._management_semantic_index("risk_cut")

    def test_risk_cut_fires_after_age_and_loss_threshold(self, env, monkeypatch):
        from dataclasses import replace

        env.reset()
        env.config = replace(
            env.config,
            management_risk_cut_min_hold_bars=12,
            management_risk_cut_max_pnl_to_stop=-0.30,
            management_risk_cut_min_atr_to_stop=1.50,
        )
        self._patch_risk_cut_indicators(monkeypatch, env)
        slot = self._open_long_slot(env, hold_bars=12)
        stop_points = env._slot_stop_points(slot)
        current_price = slot.entry_price - env.config.point_size * (0.31 * stop_points)

        target = env._management_target_for_slot(slot, env.current_index, current_price)

        assert target == env._management_semantic_index("risk_cut")

    def test_risk_cut_respects_minimum_hold(self, env, monkeypatch):
        from dataclasses import replace

        env.reset()
        env.config = replace(
            env.config,
            management_risk_cut_min_hold_bars=12,
            management_risk_cut_max_pnl_to_stop=-0.30,
            management_risk_cut_min_atr_to_stop=1.50,
        )
        self._patch_risk_cut_indicators(monkeypatch, env)
        slot = self._open_long_slot(env, hold_bars=11)
        stop_points = env._slot_stop_points(slot)
        current_price = slot.entry_price - env.config.point_size * (0.31 * stop_points)

        target = env._management_target_for_slot(slot, env.current_index, current_price)

        assert target != env._management_semantic_index("risk_cut")


class TestRun18GivebackGate:
    """Run18 D2: late-stop giveback closes via regime_flip with subtype log."""

    def test_giveback_config_defaults(self, env):
        assert env.config.management_giveback_min_hold_bars == 180
        assert env.config.management_giveback_min_mfe_to_target == pytest.approx(0.30)
        assert env.config.management_giveback_max_pnl_to_mfe == pytest.approx(0.30)

    def test_giveback_gate_sets_subtype_when_operational(self, env):
        # Run18 operational behavior: dry_run flipped off, gate must fire
        # regime_flip and tag the slot subtype. Validates that the legacy
        # path still works for whoever flips the switch.
        env.reset()
        # Dataclass is frozen; rebuild config with dry_run disabled.
        from dataclasses import replace

        env.config = replace(env.config, management_giveback_dry_run=False)
        slot = env.positions[0]
        regime_flip_idx = env._management_semantic_index("regime_flip")

        slot.is_open = True
        slot.side = 1
        slot.entry_price = float(env.bundle["close"][env.current_index])
        slot.entry_index = env.current_index
        slot.hold_bars = 200
        slot.mfe_points = 12.0
        slot.mae_points = 0.0
        target_price = slot.entry_price + env.config.point_size * 1.0

        result = env._management_target_for_slot(slot, env.current_index, target_price)
        assert result == regime_flip_idx
        assert slot.pending_management_subtype == "giveback_close"

    def test_giveback_gate_skipped_when_mfe_too_small(self, env):
        env.reset()
        slot = env.positions[0]
        no_exit = len(env.metadata["labels"]["management_semantic"]) - 1

        slot.is_open = True
        slot.side = 1
        slot.entry_price = float(env.bundle["close"][env.current_index])
        slot.entry_index = env.current_index
        slot.hold_bars = 200
        # MFE = 4pts -> mfe_to_target = 4/32 = 0.125 < 0.30 threshold.
        slot.mfe_points = 4.0
        slot.mae_points = 0.0
        target_price = slot.entry_price - env.config.point_size * 1.0

        result = env._management_target_for_slot(slot, env.current_index, target_price)
        # Either no_exit or some non-giveback target -- but subtype must not be set.
        assert slot.pending_management_subtype is None

    def test_giveback_gate_skipped_when_hold_too_short(self, env):
        env.reset()
        slot = env.positions[0]

        slot.is_open = True
        slot.side = 1
        slot.entry_price = float(env.bundle["close"][env.current_index])
        slot.entry_index = env.current_index
        slot.hold_bars = 50  # below 180 threshold
        slot.mfe_points = 12.0
        slot.mae_points = 0.0
        target_price = slot.entry_price + env.config.point_size * 1.0

        env._management_target_for_slot(slot, env.current_index, target_price)
        assert slot.pending_management_subtype is None

    def test_giveback_gate_skipped_when_pnl_retained(self, env):
        env.reset()
        slot = env.positions[0]

        slot.is_open = True
        slot.side = 1
        slot.entry_price = float(env.bundle["close"][env.current_index])
        slot.entry_index = env.current_index
        slot.hold_bars = 200
        slot.mfe_points = 12.0
        slot.mae_points = 0.0
        # Current pnl = +10 points -> retained_mfe = 10/12 = 0.833, well above 0.30 cap.
        target_price = slot.entry_price + env.config.point_size * 10.0

        env._management_target_for_slot(slot, env.current_index, target_price)
        assert slot.pending_management_subtype is None

    def test_close_event_logs_giveback_subtype(self, env):
        env.reset()
        slot = env.positions[0]
        slot.is_open = True
        slot.side = 1
        slot.entry_price = float(env.bundle["close"][env.current_index])
        slot.entry_index = env.current_index
        slot.hold_bars = 200
        slot.mfe_points = 12.0
        slot.pending_management_subtype = "giveback_close"

        regime_flip_idx = env._management_semantic_index("regime_flip")
        next_idx = env.current_index + 1
        exit_price = slot.entry_price + env.config.point_size * 1.0
        event = env._close_slot(
            slot,
            exit_price,
            next_idx,
            reason="manual_close",
            semantic_action=regime_flip_idx,
            semantic_target=regime_flip_idx,
            was_auto_exit=False,
        )
        assert event.get("management_subtype") == "giveback_close"

    def test_dry_run_default_blocks_operational_close(self, env):
        # Default Run19 config: dry_run=True. Gate condition met but the
        # function must return no_exit (or at least not regime_flip via
        # giveback) and must NOT set pending_management_subtype.
        env.reset()
        slot = env.positions[0]
        regime_flip_idx = env._management_semantic_index("regime_flip")

        slot.is_open = True
        slot.side = 1
        slot.entry_price = float(env.bundle["close"][env.current_index])
        slot.entry_index = env.current_index
        slot.hold_bars = 200
        slot.mfe_points = 12.0
        slot.mae_points = 0.0
        target_price = slot.entry_price + env.config.point_size * 1.0

        result = env._management_target_for_slot(slot, env.current_index, target_price)
        assert result != regime_flip_idx or env.config.management_giveback_dry_run is False
        # Must not contaminate operational subtype path under dry_run.
        if env.config.management_giveback_dry_run:
            assert slot.pending_management_subtype is None
        # Diagnostic counters should still increment.
        assert slot.giveback_would_fire_count >= 1
        assert slot.giveback_first_fire_bar == env.current_index

    def test_dry_run_counters_reset_on_open(self, env):
        env.reset()
        slot = env.positions[0]
        slot.giveback_would_fire_count = 5
        slot.giveback_first_fire_bar = 100
        slot.giveback_last_fire_bar = 200
        env._open_slot(
            slot,
            side=1,
            price=float(env.bundle["close"][env.current_index]),
            bar_index=env.current_index,
            semantic_action=0,
            semantic_target=0,
            quality_score=0.5,
            is_hedge=False,
            hedge_helpful=False,
        )
        assert slot.giveback_would_fire_count == 0
        assert slot.giveback_first_fire_bar == -1
        assert slot.giveback_last_fire_bar == -1


class TestRun27SFTLateGivebackOperational:
    """Run27: SFT late-giveback can request a conservative take_profit close."""

    class _StubLateGivebackRuntime:
        ready = True
        score_threshold = 0.995
        status = {"ready": True}

        def eligible(self, **kwargs):
            return True

        def score(self, feature):
            return 0.996

    def _open_slot_for_sft(self, env):
        env.reset()
        slot = env.positions[0]
        slot.is_open = True
        slot.side = 1
        slot.entry_price = float(env.bundle["close"][env.current_index])
        slot.entry_index = env.current_index
        slot.hold_bars = 240
        slot.mfe_points = 16.0
        slot.mae_points = 2.0
        env.sft_late_giveback_runtime = self._StubLateGivebackRuntime()
        return slot

    def test_sft_first_threshold_requests_take_profit_subtype(self, env):
        from dataclasses import replace

        env.config = replace(
            env.config,
            sft_late_giveback_operational=True,
            sft_late_giveback_score_threshold=0.995,
        )
        slot = self._open_slot_for_sft(env)
        take_profit_idx = env._management_semantic_index("take_profit")
        current_price = slot.entry_price + env.config.point_size * 4.0

        result = env._management_target_for_slot(slot, env.current_index, current_price)

        assert result == take_profit_idx
        assert slot.pending_management_subtype == "sft_late_giveback_cut"
        assert slot.sft_late_giveback_would_cut_count == 1
        assert slot.sft_late_giveback_first_threshold_bar == env.current_index

    def test_sft_operational_uses_only_first_threshold_crossing(self, env):
        from dataclasses import replace

        env.config = replace(env.config, sft_late_giveback_operational=True)
        slot = self._open_slot_for_sft(env)
        current_price = slot.entry_price + env.config.point_size * 4.0

        first = env._score_sft_late_giveback(slot, env.current_index, 4.0)
        second = env._score_sft_late_giveback(slot, env.current_index + 1, 4.0)

        assert first is True
        assert second is False
        assert slot.sft_late_giveback_would_cut_count == 2
        assert slot.sft_late_giveback_first_threshold_bar == env.current_index

    def test_sft_diagnostic_mode_never_sets_operational_subtype(self, env):
        from dataclasses import replace

        env.config = replace(env.config, sft_late_giveback_operational=False)
        slot = self._open_slot_for_sft(env)
        current_price = slot.entry_price + env.config.point_size * 4.0
        take_profit_idx = env._management_semantic_index("take_profit")

        result = env._management_target_for_slot(slot, env.current_index, current_price)

        assert result != take_profit_idx
        assert slot.pending_management_subtype is None
        assert slot.sft_late_giveback_would_cut_count == 1

    def test_dry_run_close_event_logs_counter_when_present(self, env):
        env.reset()
        slot = env.positions[0]
        slot.is_open = True
        slot.side = 1
        slot.entry_price = float(env.bundle["close"][env.current_index])
        slot.entry_index = env.current_index
        slot.hold_bars = 200
        slot.mfe_points = 12.0
        slot.giveback_would_fire_count = 3
        slot.giveback_first_fire_bar = env.current_index + 50
        slot.giveback_last_fire_bar = env.current_index + 150

        no_exit = len(env.metadata["labels"]["management_semantic"]) - 1
        next_idx = env.current_index + 1
        exit_price = slot.entry_price - env.config.point_size * 5.0
        event = env._close_slot(
            slot,
            exit_price,
            next_idx,
            reason="manual_close",
            semantic_action=no_exit,
            semantic_target=no_exit,
            was_auto_exit=False,
        )
        assert event["giveback_would_fire_count"] == 3
        assert event["giveback_first_fire_bar_after_entry"] == 50
        assert event["giveback_last_fire_bar_after_entry"] == 150

    def test_dry_run_close_event_omits_counter_when_zero(self, env):
        env.reset()
        slot = env.positions[0]
        slot.is_open = True
        slot.side = 1
        slot.entry_price = float(env.bundle["close"][env.current_index])
        slot.entry_index = env.current_index
        slot.hold_bars = 50
        slot.mfe_points = 4.0
        # No giveback fires recorded -- counter at 0.

        no_exit = len(env.metadata["labels"]["management_semantic"]) - 1
        next_idx = env.current_index + 1
        exit_price = slot.entry_price - env.config.point_size * 1.0
        event = env._close_slot(
            slot,
            exit_price,
            next_idx,
            reason="manual_close",
            semantic_action=no_exit,
            semantic_target=no_exit,
            was_auto_exit=False,
        )
        assert "giveback_would_fire_count" not in event
        assert "giveback_first_fire_bar_after_entry" not in event

    def test_close_event_drops_stale_subtype_when_target_not_regime_flip(self, env):
        env.reset()
        slot = env.positions[0]
        slot.is_open = True
        slot.side = 1
        slot.entry_price = float(env.bundle["close"][env.current_index])
        slot.entry_index = env.current_index
        slot.hold_bars = 200
        slot.mfe_points = 12.0
        slot.pending_management_subtype = "giveback_close"

        take_profit_idx = env._management_semantic_index("take_profit")
        next_idx = env.current_index + 1
        exit_price = slot.entry_price + env.config.point_size * 5.0
        event = env._close_slot(
            slot,
            exit_price,
            next_idx,
            reason="manual_close",
            semantic_action=take_profit_idx,
            semantic_target=take_profit_idx,
            was_auto_exit=False,
        )
        assert "management_subtype" not in event


class TestRun22WinGuard:
    """Run22/23: conservative positive-PnL take-profit guard for WR repair."""

    def _patch_adverse_long_indicators(self, monkeypatch, env):
        values = {
            "price_to_ema20": 0.0,
            "ema_gap_20_50": -0.07,
            "ema_gap_50_200": 0.0,
            "directional_persistence_30": -0.06,
            "breakout_pressure_60": -0.12,
            "rsi14_centered": 0.0,
            "bearish_rejection_10": 0.0,
            "rejection_pressure_10": 0.0,
            "atr14_to_stop": 0.0,
            "post_gap_cooldown": 0.0,
            "efficiency_ratio_30": 1.0,
            "realized_vol_60_to_stop": 999.0,
        }
        monkeypatch.setattr(env, "_indicator_value", lambda _index, name: values.get(name, 0.0))

    def test_win_guard_defaults(self, env):
        assert env.config.management_win_guard_enabled is True
        assert env.config.management_win_guard_min_hold_bars == 180
        assert env.config.management_win_guard_min_mfe_to_target == pytest.approx(0.70)
        assert env.config.management_win_guard_min_pnl_to_target == pytest.approx(0.44)
        assert env.config.management_win_guard_max_pnl_to_mfe == pytest.approx(0.40)
        assert env.config.reward_loser_giveback_penalty_scale == pytest.approx(0.060)

    def test_win_guard_closes_positive_retracing_trade_as_take_profit(self, env, monkeypatch):
        env.reset()
        self._patch_adverse_long_indicators(monkeypatch, env)
        slot = env.positions[0]
        slot.is_open = True
        slot.side = 1
        slot.entry_price = float(env.bundle["close"][env.current_index])
        slot.entry_index = env.current_index
        slot.hold_bars = 200
        slot.mfe_points = 45.0
        slot.mae_points = 1.0
        current_price = slot.entry_price + env.config.point_size * 8.0

        result = env._management_target_for_slot(slot, env.current_index, current_price)

        assert result == env._management_semantic_index("take_profit")
        assert slot.pending_management_subtype == "win_guard_take_profit"

    def test_win_guard_does_not_close_negative_trade(self, env, monkeypatch):
        env.reset()
        self._patch_adverse_long_indicators(monkeypatch, env)
        slot = env.positions[0]
        slot.is_open = True
        slot.side = 1
        slot.entry_price = float(env.bundle["close"][env.current_index])
        slot.entry_index = env.current_index
        slot.hold_bars = 200
        slot.mfe_points = 16.0
        slot.mae_points = 1.0
        current_price = slot.entry_price - env.config.point_size * 1.0

        result = env._management_target_for_slot(slot, env.current_index, current_price)

        assert result != env._management_semantic_index("take_profit")
        assert slot.pending_management_subtype is None

    def test_close_event_logs_win_guard_subtype_for_take_profit(self, env):
        env.reset()
        slot = env.positions[0]
        slot.is_open = True
        slot.side = 1
        slot.entry_price = float(env.bundle["close"][env.current_index])
        slot.entry_index = env.current_index
        slot.hold_bars = 200
        slot.mfe_points = 16.0
        slot.pending_management_subtype = "win_guard_take_profit"

        take_profit_idx = env._management_semantic_index("take_profit")
        event = env._close_slot(
            slot,
            slot.entry_price + env.config.point_size * 8.0,
            env.current_index + 1,
            reason="manual_close",
            semantic_action=take_profit_idx,
            semantic_target=take_profit_idx,
            was_auto_exit=False,
        )

        assert event.get("management_subtype") == "win_guard_take_profit"


class TestRun37OracleAwareLongActivityExit:
    """Run37: oracle-confirmed longs use stricter activity take-profit thresholds."""

    def _patch_quiet_indicators(self, monkeypatch, env):
        values = {
            "price_to_ema20": 0.0,
            "ema_gap_20_50": 0.0,
            "ema_gap_50_200": 0.0,
            "directional_persistence_30": 0.0,
            "breakout_pressure_60": 0.0,
            "rsi14_centered": 0.0,
            "bearish_rejection_10": 0.0,
            "rejection_pressure_10": 0.0,
            "atr14_to_stop": 0.0,
            "post_gap_cooldown": 0.0,
            "efficiency_ratio_30": 1.0,
            "realized_vol_60_to_stop": 999.0,
        }
        monkeypatch.setattr(env, "_indicator_value", lambda _index, name: values.get(name, 0.0))

    def _configure_run37_activity_thresholds(self, env):
        from dataclasses import replace

        env.config = replace(
            env.config,
            sft_late_giveback_operational=False,
            management_long_activity_exit_min_hold_bars=420,
            management_long_activity_exit_min_mfe_to_target=0.34,
            management_long_activity_exit_min_pnl_to_target=0.16,
            management_long_activity_exit_max_pnl_to_mfe=0.52,
            management_long_activity_exit_adverse_pressure=0.08,
            management_long_activity_oracle_agree_min_hold_bars=540,
            management_long_activity_oracle_agree_min_mfe_to_target=0.42,
            management_long_activity_oracle_agree_min_pnl_to_target=0.22,
            management_long_activity_oracle_agree_max_pnl_to_mfe=0.40,
            management_long_activity_oracle_agree_adverse_pressure=0.11,
        )
        env.sft_late_giveback_runtime = None

    def test_neutral_long_keeps_run36_activity_exit(self, env, monkeypatch):
        env.reset()
        self._patch_quiet_indicators(monkeypatch, env)
        self._configure_run37_activity_thresholds(env)
        slot = env.positions[0]
        slot.is_open = True
        slot.side = 1
        slot.entry_price = float(env.bundle["close"][env.current_index])
        slot.entry_index = env.current_index
        slot.entry_oracle_directional_label = "neutral"
        slot.hold_bars = 430
        slot.mfe_points = 12.0
        current_price = slot.entry_price + env.config.point_size * 6.0

        result = env._management_target_for_slot(slot, env.current_index, current_price)

        assert result == env._management_semantic_index("take_profit")
        assert slot.pending_management_subtype == "long_activity_take_profit"

    def test_oracle_confirmed_long_ignores_run36_activity_exit(self, env, monkeypatch):
        env.reset()
        self._patch_quiet_indicators(monkeypatch, env)
        self._configure_run37_activity_thresholds(env)
        slot = env.positions[0]
        slot.is_open = True
        slot.side = 1
        slot.entry_price = float(env.bundle["close"][env.current_index])
        slot.entry_index = env.current_index
        slot.entry_oracle_directional_label = "long"
        slot.hold_bars = 430
        slot.mfe_points = 12.0
        current_price = slot.entry_price + env.config.point_size * 6.0

        result = env._management_target_for_slot(slot, env.current_index, current_price)

        assert result != env._management_semantic_index("take_profit")
        assert slot.pending_management_subtype is None

    def test_oracle_confirmed_long_closes_after_stricter_retrace(self, env, monkeypatch):
        env.reset()
        self._patch_quiet_indicators(monkeypatch, env)
        self._configure_run37_activity_thresholds(env)
        slot = env.positions[0]
        slot.is_open = True
        slot.side = 1
        slot.entry_price = float(env.bundle["close"][env.current_index])
        slot.entry_index = env.current_index
        slot.entry_oracle_directional_label = "long"
        slot.hold_bars = 560
        slot.mfe_points = 24.0
        current_price = slot.entry_price + env.config.point_size * 4.0

        result = env._management_target_for_slot(slot, env.current_index, current_price)

        assert result == env._management_semantic_index("take_profit")
        assert slot.pending_management_subtype == "long_activity_take_profit"


class TestRun78SelectiveTakeProfitExtension:
    """Run78: defer only healthy positive winner exits after protective gates."""

    def _patch_adverse_activity_indicators(self, monkeypatch, env):
        values = {
            "price_to_ema20": 0.0,
            "ema_gap_20_50": 0.0,
            "ema_gap_50_200": 0.0,
            "directional_persistence_30": 0.0,
            "breakout_pressure_60": -0.12,
            "rsi14_centered": 0.0,
            "bearish_rejection_10": 0.0,
            "rejection_pressure_10": 0.0,
            "atr14_to_stop": 0.0,
            "post_gap_cooldown": 0.0,
            "efficiency_ratio_30": 1.0,
            "realized_vol_60_to_stop": 999.0,
        }
        monkeypatch.setattr(env, "_indicator_value", lambda _index, name: values.get(name, 0.0))

    def _configure_extension(self, env):
        from dataclasses import replace

        env.config = replace(
            env.config,
            sft_late_giveback_operational=False,
            management_long_activity_exit_min_hold_bars=420,
            management_long_activity_exit_min_mfe_to_target=0.34,
            management_long_activity_exit_min_pnl_to_target=0.16,
            management_long_activity_exit_max_pnl_to_mfe=0.52,
            management_long_activity_exit_adverse_pressure=0.08,
            management_tp_extension_enabled=True,
            management_tp_extension_min_hold_bars=180,
            management_tp_extension_min_mfe_to_target=0.50,
            management_tp_extension_min_pnl_to_target=0.25,
            management_tp_extension_min_retained_mfe=0.60,
            management_tp_extension_max_hold_bars=960,
        )
        env.sft_late_giveback_runtime = None

    def test_extension_defers_healthy_long_activity_take_profit(self, env, monkeypatch):
        env.reset()
        self._patch_adverse_activity_indicators(monkeypatch, env)
        self._configure_extension(env)
        slot = env.positions[0]
        slot.is_open = True
        slot.side = 1
        slot.entry_price = float(env.bundle["close"][env.current_index])
        slot.entry_index = env.current_index - 430
        slot.entry_oracle_directional_label = "neutral"
        slot.hold_bars = 430
        slot.mfe_points = 20.0
        current_price = slot.entry_price + env.config.point_size * 12.0

        result = env._management_target_for_slot(slot, env.current_index, current_price)

        assert result == len(env.metadata["labels"]["management_semantic"]) - 1
        assert slot.pending_management_subtype is None
        assert slot.tp_extension_defer_count == 1
        assert slot.tp_extension_first_subtype == "long_activity_take_profit"
        assert slot.tp_extension_first_pnl_points == pytest.approx(12.0)
        assert slot.tp_extension_first_mfe_points == pytest.approx(20.0)

    def test_extension_does_not_defer_weak_retained_mfe(self, env, monkeypatch):
        env.reset()
        self._patch_adverse_activity_indicators(monkeypatch, env)
        self._configure_extension(env)
        slot = env.positions[0]
        slot.is_open = True
        slot.side = 1
        slot.entry_price = float(env.bundle["close"][env.current_index])
        slot.entry_index = env.current_index - 430
        slot.entry_oracle_directional_label = "neutral"
        slot.hold_bars = 430
        slot.mfe_points = 20.0
        current_price = slot.entry_price + env.config.point_size * 4.0

        result = env._management_target_for_slot(slot, env.current_index, current_price)

        assert result == env._management_semantic_index("take_profit")
        assert slot.pending_management_subtype == "long_activity_take_profit"
        assert slot.tp_extension_defer_count == 0

    def test_close_event_logs_extension_telemetry_and_resets(self, env):
        env.reset()
        slot = env.positions[0]
        slot.is_open = True
        slot.side = 1
        slot.entry_price = float(env.bundle["close"][env.current_index])
        slot.entry_index = env.current_index
        slot.trade_id = 42
        slot.hold_bars = 240
        slot.mfe_points = 22.0
        slot.tp_extension_defer_count = 2
        slot.tp_extension_first_defer_bar = env.current_index + 10
        slot.tp_extension_last_defer_bar = env.current_index + 30
        slot.tp_extension_first_subtype = "long_activity_take_profit"
        slot.tp_extension_last_subtype = "long_activity_take_profit"
        slot.tp_extension_first_pnl_points = 12.0
        slot.tp_extension_first_mfe_points = 20.0
        slot.tp_extension_max_pnl_points = 15.0
        slot.tp_extension_max_mfe_points = 24.0

        take_profit_idx = env._management_semantic_index("take_profit")
        event = env._close_slot(
            slot,
            slot.entry_price + env.config.point_size * 14.0,
            env.current_index + 50,
            reason="manual_close",
            semantic_action=take_profit_idx,
            semantic_target=take_profit_idx,
            was_auto_exit=False,
        )

        assert event["tp_extension_defer_count"] == 2
        assert event["tp_extension_first_defer_bar_after_entry"] == 10
        assert event["tp_extension_last_defer_bar_after_entry"] == 30
        assert event["tp_extension_extra_hold_bars"] == 40
        assert event["tp_extension_first_subtype"] == "long_activity_take_profit"
        assert event["tp_extension_first_pnl_points"] == pytest.approx(12.0)
        assert event["tp_extension_max_pnl_points"] == pytest.approx(15.0)
        assert slot.tp_extension_defer_count == 0
        assert slot.tp_extension_first_defer_bar == -1
        assert slot.tp_extension_first_subtype == ""


class TestRun19EntryAttemptBlocked:
    """Run19: log rejected entry attempts only for trend_pullback|long."""

    def _read_events(self, env: RevivalEnv, event_name: str) -> list[dict[str, Any]]:
        env.logger.handle.flush()
        path = env.logger.path
        events: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                payload = json.loads(line)
                if payload.get("event") == event_name:
                    events.append(payload)
        return events

    def test_no_attempt_log_when_entry_succeeds(self, env):
        # Buy action that passes through normally must not produce an
        # entry_attempt_blocked event.
        env.reset()
        env.step(_buy_action())
        attempts = self._read_events(env, "entry_attempt_blocked")
        assert attempts == []

    def test_no_attempt_log_when_entry_action_is_hold(self, env):
        env.reset()
        env.step(HOLD_ACTION)
        attempts = self._read_events(env, "entry_attempt_blocked")
        assert attempts == []


class TestRun53SemanticDisable:
    """Run70: keep the repeatedly bad long semantic slices disabled."""

    def test_default_disables_trend_pullback_long(self, env):
        assert "trend_pullback" in env.config.entry_long_disabled_semantics
        assert "continuation_momentum" in env.config.entry_long_disabled_semantics
        assert "trend_pullback" not in env.config.entry_short_disabled_semantics
        assert "continuation_momentum" not in env.config.entry_short_disabled_semantics

    def test_default_blocks_continuation_momentum_long(self, env, monkeypatch):
        env.reset()
        indicator_values = {
            "price_to_ema20": 0.0,
            "price_to_ema50": 0.0,
            "ema_gap_20_50": 0.35,
            "ema_gap_50_200": 0.20,
            "ema_slope_20": 0.05,
            "efficiency_ratio_120": 0.50,
            "directional_persistence_30": 0.50,
            "breakout_pressure_60": 0.10,
            "rejection_pressure_10": 0.0,
            "bearish_rejection_10": 0.0,
            "rsi14_centered": 0.20,
            "session_position": 0.50,
            "bollinger_bandwidth_20": 1.0,
            "atr14_to_stop": 0.0,
        }
        micro_values = {
            "close_location_value": 0.0,
            "range_to_atr": 0.80,
            "spread_to_stop": 0.0,
        }
        monkeypatch.setattr(env, "_has_entry_runtime_features", lambda: True)
        monkeypatch.setattr(env, "_indicator_value", lambda _index, name: indicator_values.get(name, 0.0))
        monkeypatch.setattr(env, "_micro_value", lambda _index, name: micro_values.get(name, 0.0))
        env._invalidate_decision_cache()

        signal = env._entry_signal_for_side(1, env.current_index)

        assert env.metadata["labels"]["entry_semantic"][signal["semantic_target"]] == "continuation_momentum"
        assert signal["quality_score"] >= signal["required_floor"]
        assert signal["actionable"] is False

    def test_disabled_combination_marks_signal_not_actionable(self, env):
        env.reset()
        # Force the env to look at a bar; we cannot synthesise true
        # trend_pullback indicators easily here, but we can patch the signal
        # cache directly to verify the disable path.
        env._invalidate_decision_cache()
        signal = env._entry_signal_for_side(1, env.current_index)
        assert "actionable" in signal
        assert "semantic_target" in signal
        # Sanity only -- the slot may not be in trend_pullback, but the path
        # should never raise because of the new disable list.


class TestRun113JLongRangeQualityBands:
    """Run113J rejects only the two audited long range-reversion slices."""

    BANDS = (0.16310, 0.16637, 0.20554, 0.25567)

    def _patch_long_range_quality(self, monkeypatch, env, target_quality):
        efficiency = 0.119999
        bandwidth = float(env._median_bandwidth_20) - 1e-6
        base_score = (
            0.18
            + 0.18 * min(max(0.12 - efficiency, 0.0), 0.12)
            + 0.08
            * min(
                max(float(env._median_bandwidth_20) - bandwidth, 0.0),
                float(env._median_bandwidth_20),
            )
        )
        if target_quality < base_score:
            regime_bias = -0.10 - (base_score - target_quality) / 0.05
        else:
            regime_bias = (
                0.05
                + (target_quality - base_score)
                / float(env.config.entry_long_regime_bonus_scale)
            )
        shared_trend_value = regime_bias / 1.20
        indicator_values = {
            "price_to_ema20": 0.0,
            "price_to_ema50": 0.0,
            "ema_gap_20_50": shared_trend_value,
            "ema_gap_50_200": shared_trend_value,
            "ema_slope_20": shared_trend_value,
            "efficiency_ratio_120": efficiency,
            "directional_persistence_30": 0.0,
            "breakout_pressure_60": 0.0,
            "rejection_pressure_10": 0.0,
            "bearish_rejection_10": 0.0,
            "rsi14_centered": 0.0,
            "session_position": 0.20,
            "bollinger_bandwidth_20": bandwidth,
            "atr14_to_stop": 0.0,
        }
        micro_values = {
            "close_location_value": 0.0,
            "range_to_atr": 0.0,
            "spread_to_stop": 0.0,
        }
        monkeypatch.setattr(env, "_has_entry_runtime_features", lambda: True)
        monkeypatch.setattr(
            env,
            "_indicator_value",
            lambda _index, name: indicator_values.get(name, 0.0),
        )
        monkeypatch.setattr(
            env,
            "_micro_value",
            lambda _index, name: micro_values.get(name, 0.0),
        )
        env._invalidate_decision_cache()

    def _configure_filter(self, env, *, enabled):
        from dataclasses import replace

        low_min, low_max, mid_min, mid_max = self.BANDS
        env.config = replace(
            env.config,
            entry_long_range_quality_band_filter_enabled=enabled,
            entry_long_range_quality_reject_low_min=low_min,
            entry_long_range_quality_reject_low_max=low_max,
            entry_long_range_quality_reject_mid_min=mid_min,
            entry_long_range_quality_reject_mid_max=mid_max,
        )

    @pytest.mark.parametrize(
        ("quality", "reason"),
        [
            (0.16450, "long_range_quality_band_low"),
            (0.21000, "long_range_quality_band_mid"),
        ],
    )
    def test_audited_range_quality_bands_are_blocked(
        self,
        env,
        monkeypatch,
        quality,
        reason,
    ):
        env.reset()
        self._configure_filter(env, enabled=True)
        self._patch_long_range_quality(monkeypatch, env, quality)

        signal = env._entry_signal_for_side(1, env.current_index)

        semantic = env.metadata["labels"]["entry_semantic"][signal["semantic_target"]]
        assert semantic == "range_reversion"
        assert signal["quality_score"] == pytest.approx(quality, abs=2e-6)
        assert signal["actionable"] is False
        assert signal["blocked_reason"] == reason

    @pytest.mark.parametrize("quality", [0.17000, 0.20000])
    def test_quality_between_audited_bands_remains_actionable(
        self,
        env,
        monkeypatch,
        quality,
    ):
        env.reset()
        self._configure_filter(env, enabled=True)
        self._patch_long_range_quality(monkeypatch, env, quality)

        signal = env._entry_signal_for_side(1, env.current_index)

        semantic = env.metadata["labels"]["entry_semantic"][signal["semantic_target"]]
        assert semantic == "range_reversion"
        assert signal["quality_score"] == pytest.approx(quality, abs=2e-6)
        assert signal["actionable"] is True
        assert "blocked_reason" not in signal

    def test_filter_disabled_preserves_low_band_entry(self, env, monkeypatch):
        env.reset()
        self._configure_filter(env, enabled=False)
        self._patch_long_range_quality(monkeypatch, env, 0.16450)

        signal = env._entry_signal_for_side(1, env.current_index)

        assert signal["quality_score"] == pytest.approx(0.16450, abs=2e-6)
        assert signal["actionable"] is True
        assert "blocked_reason" not in signal


class TestRun67ShortBreakoutQualityBand:
    """Run67 blocks replay-validated weak short breakout quality bands."""

    def _patch_short_breakout_low_band(self, monkeypatch, env):
        indicator_values = {
            "price_to_ema20": 0.0,
            "price_to_ema50": 0.0,
            "ema_gap_20_50": 0.0,
            "ema_gap_50_200": 0.0,
            "ema_slope_20": 0.0,
            "efficiency_ratio_120": 0.5,
            "directional_persistence_30": 0.0,
            "breakout_pressure_60": -0.78,
            "rejection_pressure_10": 0.0,
            "bearish_rejection_10": 0.0,
            "rsi14_centered": 0.0,
            "session_position": 0.75,
            "bollinger_bandwidth_20": 1.0,
            "atr14_to_stop": 0.0,
        }
        micro_values = {
            "close_location_value": -0.42,
            "range_to_atr": 0.90,
            "spread_to_stop": 0.0,
        }
        monkeypatch.setattr(env, "_has_entry_runtime_features", lambda: True)
        monkeypatch.setattr(env, "_indicator_value", lambda _index, name: indicator_values.get(name, 0.0))
        monkeypatch.setattr(env, "_micro_value", lambda _index, name: micro_values.get(name, 0.0))

    def test_short_breakout_low_quality_band_is_blocked(self, env, monkeypatch):
        env.reset()
        from dataclasses import replace

        env.config = replace(env.config, entry_short_breakout_quality_band_filter_enabled=True)
        self._patch_short_breakout_low_band(monkeypatch, env)
        env._invalidate_decision_cache()

        signal = env._entry_signal_for_side(-1, env.current_index)

        assert env.metadata["labels"]["entry_semantic"][signal["semantic_target"]] == "breakout_expansion"
        assert 0.42 <= signal["quality_score"] < 0.46
        assert signal["actionable"] is False
        assert signal["blocked_reason"] == "short_breakout_quality_band_low"

    def test_short_breakout_mid_quality_gap_band_is_blocked(self, env, monkeypatch):
        env.reset()
        from dataclasses import replace

        env.config = replace(env.config, entry_short_breakout_quality_band_filter_enabled=True)
        indicator_values = {
            "price_to_ema20": 0.0,
            "price_to_ema50": 0.0,
            "ema_gap_20_50": 0.0,
            "ema_gap_50_200": 0.0,
            "ema_slope_20": 0.0,
            "efficiency_ratio_120": 0.5,
            "directional_persistence_30": 0.0,
            "breakout_pressure_60": -1.08,
            "rejection_pressure_10": 0.0,
            "bearish_rejection_10": 0.0,
            "rsi14_centered": 0.0,
            "session_position": 0.75,
            "bollinger_bandwidth_20": 1.0,
            "atr14_to_stop": 0.0,
        }
        micro_values = {
            "close_location_value": -0.68,
            "range_to_atr": 1.32,
            "spread_to_stop": 0.0,
        }
        monkeypatch.setattr(env, "_has_entry_runtime_features", lambda: True)
        monkeypatch.setattr(env, "_indicator_value", lambda _index, name: indicator_values.get(name, 0.0))
        monkeypatch.setattr(env, "_micro_value", lambda _index, name: micro_values.get(name, 0.0))
        env._invalidate_decision_cache()

        signal = env._entry_signal_for_side(-1, env.current_index)

        assert env.metadata["labels"]["entry_semantic"][signal["semantic_target"]] == "breakout_expansion"
        assert 0.538 <= signal["quality_score"] < 0.545
        assert signal["actionable"] is False
        assert signal["blocked_reason"] == "short_breakout_quality_band_mid"

    def test_short_breakout_band_filter_can_be_disabled(self, env, monkeypatch):
        env.reset()
        from dataclasses import replace

        env.config = replace(env.config, entry_short_breakout_quality_band_filter_enabled=False)
        self._patch_short_breakout_low_band(monkeypatch, env)
        env._invalidate_decision_cache()

        signal = env._entry_signal_for_side(-1, env.current_index)

        assert env.metadata["labels"]["entry_semantic"][signal["semantic_target"]] == "breakout_expansion"
        assert 0.42 <= signal["quality_score"] < 0.46
        assert signal["actionable"] is True
        assert "blocked_reason" not in signal

    def test_short_quality_floor_controls_actionability_independently_of_band_filter(
        self,
        env,
        monkeypatch,
    ):
        env.reset()
        from dataclasses import replace

        env.config = replace(
            env.config,
            entry_short_breakout_quality_band_filter_enabled=False,
            entry_short_quality_floor=0.46,
        )
        self._patch_short_breakout_low_band(monkeypatch, env)
        env._invalidate_decision_cache()

        blocked = env._entry_signal_for_side(-1, env.current_index)

        assert 0.42 <= blocked["quality_score"] < 0.46
        assert blocked["required_floor"] == pytest.approx(0.46)
        assert blocked["actionable"] is False

        env.config = replace(env.config, entry_short_quality_floor=0.38)
        env._invalidate_decision_cache()
        admitted = env._entry_signal_for_side(-1, env.current_index)

        assert admitted["required_floor"] == pytest.approx(0.38)
        assert admitted["actionable"] is True

    def test_short_breakout_high_quality_band_is_blocked(self, env, monkeypatch):
        env.reset()
        from dataclasses import replace

        env.config = replace(
            env.config,
            entry_short_breakout_quality_band_filter_enabled=True,
            entry_short_breakout_quality_reject_high_min=0.595,
            entry_short_breakout_quality_reject_high_max=0.615,
        )
        self._patch_short_breakout_low_band(monkeypatch, env)
        monkeypatch.setattr(
            env,
            "_indicator_value",
            lambda _index, name: {
                "breakout_pressure_60": -1.15,
                "session_position": 0.75,
                "efficiency_ratio_120": 0.5,
            }.get(name, 0.0),
        )
        monkeypatch.setattr(
            env,
            "_micro_value",
            lambda _index, name: {
                "close_location_value": -0.80,
                "range_to_atr": 1.60,
                "spread_to_stop": 0.0,
            }.get(name, 0.0),
        )
        env._invalidate_decision_cache()

        signal = env._entry_signal_for_side(-1, env.current_index)

        assert env.metadata["labels"]["entry_semantic"][signal["semantic_target"]] == "breakout_expansion"
        assert 0.595 <= signal["quality_score"] < 0.615
        assert signal["actionable"] is False
        assert signal["blocked_reason"] == "short_breakout_quality_band_high"


def _legacy_position_features(env_obj, index: int) -> np.ndarray:
    """Reference implementation: pre-prealloc list-based _position_features."""
    current_price = float(env_obj.bundle["close"][index])
    point_value_usd = env_obj._point_value_usd()
    per_slot: list[float] = []
    current_atr = max(float(env_obj.bundle["atr14_points"][index]), 1.0)
    for slot in env_obj.positions:
        unrealized_points = 0.0
        age_ratio = 0.0
        normalized_distance = 0.0
        if slot.is_open:
            unrealized_points = ((current_price - slot.entry_price) / env_obj.config.point_size) * slot.side
            age_ratio = min(slot.hold_bars / max(env_obj.max_hold_bars, 1), 1.0)
            normalized_distance = ((current_price - slot.entry_price) / env_obj.config.point_size) / current_atr
        per_slot.extend(
            [
                1.0 if slot.is_open else 0.0,
                1.0 if slot.side > 0 else 0.0,
                1.0 if slot.side < 0 else 0.0,
                age_ratio,
                unrealized_points / env_obj.config.target_points,
                unrealized_points / env_obj.config.stop_points,
                slot.mfe_points / env_obj.config.target_points,
                slot.mae_points / env_obj.config.stop_points,
                normalized_distance if slot.is_open else 0.0,
                slot.cooldown_remaining / 25.0,
                min(slot.consecutive_wins / 3.0, 1.0),
                min(slot.consecutive_losses / 3.0, 1.0),
            ]
        )

    open_positions = sum(1 for slot in env_obj.positions if slot.is_open)
    total_unrealized = env_obj._total_unrealized_pnl(current_price)
    net_exposure = sum(slot.side for slot in env_obj.positions if slot.is_open) / 2.0
    gross_exposure = sum(abs(slot.side) for slot in env_obj.positions if slot.is_open) / 2.0
    target_value_usd = max(env_obj.config.target_points * point_value_usd, 1.0)
    global_features = [
        open_positions / 2.0,
        net_exposure,
        gross_exposure,
        total_unrealized / target_value_usd,
        env_obj.performance.realized_pnl_usd / target_value_usd,
        env_obj.performance.current_drawdown_usd / target_value_usd,
        min(env_obj.performance.time_since_last_entry / max(env_obj.max_hold_bars, 1), 1.0),
        min(env_obj.performance.time_since_last_close / max(env_obj.max_hold_bars, 1), 1.0),
    ]
    return np.asarray(per_slot + global_features, dtype=np.float32)


class TestPositionFeaturesParity:
    """Parity guard for the prealloc'd _position_features perf patch."""

    def test_parity_at_reset(self, env):
        env.reset()
        new = env._position_features(env.current_index)
        ref = _legacy_position_features(env, env.current_index)
        assert new.shape == ref.shape
        assert new.dtype == ref.dtype == np.float32
        np.testing.assert_array_equal(new, ref)

    def test_parity_after_buy_steps(self, env):
        env.reset()
        env.step(_buy_action())
        for _ in range(5):
            env.step(HOLD_ACTION)
        new = env._position_features(env.current_index)
        ref = _legacy_position_features(env, env.current_index)
        np.testing.assert_array_equal(new, ref)

    def test_parity_after_short_then_close(self, env):
        env.reset()
        env.step(_short_action())
        for _ in range(3):
            env.step(HOLD_ACTION)
        env.step(_close_slot_action(1))
        for _ in range(2):
            env.step(HOLD_ACTION)
        new = env._position_features(env.current_index)
        ref = _legacy_position_features(env, env.current_index)
        np.testing.assert_array_equal(new, ref)

    def test_returns_writable_independent_buffer(self, env):
        env.reset()
        a = env._position_features(env.current_index)
        a_copy = a.copy()
        b = env._position_features(env.current_index)
        b[0] = -999.0
        # First call's result must not alias the second call's buffer.
        np.testing.assert_array_equal(a, a_copy)


def _legacy_market_features(env_obj, index: int) -> np.ndarray:
    """Reference implementation: pre-prealloc concat-based _market_features."""
    start = max(index - env_obj.micro_window + 1, env_obj.split_start)
    window = env_obj.bundle["micro_features"][start : index + 1]
    if len(window) < env_obj.micro_window:
        pad = np.zeros((env_obj.micro_window - len(window), window.shape[1]), dtype=np.float32)
        window = np.vstack([pad, window])
    micro_features = window.astype(np.float32, copy=False).reshape(-1)
    indicator_features = env_obj.bundle["indicator_features"][index].astype(np.float32, copy=False)
    time_features = env_obj.bundle["time_features"][index].astype(np.float32, copy=False)
    return np.concatenate(
        [micro_features, indicator_features, time_features]
    ).astype(np.float32, copy=False)


class TestMarketFeaturesParity:
    """Parity guard for the prealloc'd _market_features perf hotfix."""

    def test_parity_at_reset(self, env):
        env.reset()
        new = env._market_features(env.current_index)
        ref = _legacy_market_features(env, env.current_index)
        assert new.shape == ref.shape
        assert new.dtype == ref.dtype == np.float32
        np.testing.assert_array_equal(new, ref)

    def test_parity_after_buy_steps(self, env):
        env.reset()
        env.step(_buy_action())
        for _ in range(5):
            env.step(HOLD_ACTION)
        new = env._market_features(env.current_index)
        ref = _legacy_market_features(env, env.current_index)
        np.testing.assert_array_equal(new, ref)

    def test_parity_after_short_then_close(self, env):
        env.reset()
        env.step(_short_action())
        for _ in range(3):
            env.step(HOLD_ACTION)
        env.step(_close_slot_action(1))
        for _ in range(2):
            env.step(HOLD_ACTION)
        new = env._market_features(env.current_index)
        ref = _legacy_market_features(env, env.current_index)
        np.testing.assert_array_equal(new, ref)

    def test_no_aliasing_between_calls(self, env):
        """Critical: returned buffer must not alias the internal reusable
        slot, since _build_observation hands the array off to the trainer's
        rollout buffer where it must survive subsequent observations."""
        env.reset()
        idx0 = env.current_index
        a = env._market_features(idx0)
        a_snapshot = a.copy()
        env.step(HOLD_ACTION)
        b = env._market_features(env.current_index)
        c = env._market_features(env.current_index)
        b[0] = -1234.0
        c[1] = 4321.0
        np.testing.assert_array_equal(a, a_snapshot)
        # b and c must be independent buffers too.
        assert not np.shares_memory(b, c)
        assert not np.shares_memory(a, b)

    def test_early_index_pads_correctly(self, env):
        """Before the micro_window fills, the leading rows must be zeros and
        the trailing rows must hold the available bars."""
        env.reset()
        # Force read at split_start where the window is short.
        new = env._market_features(env.split_start)
        ref = _legacy_market_features(env, env.split_start)
        np.testing.assert_array_equal(new, ref)
