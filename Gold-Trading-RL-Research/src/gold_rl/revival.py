#!/usr/bin/env python
"""Training environment for the Revival trading stack."""

from __future__ import annotations

import json
import time
import random
from dataclasses import asdict, dataclass, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from gold_rl.reward_v1 import (
    CloseFeedback,
    EntryFeedback,
    RewardBreakdown,
    RewardContext,
    RewardV1,
    RewardV1Config,
)
from gold_rl.session_breakdown_setup import (
    SessionBreakdownDiscoveryState,
    SessionBreakdownReentryState,
    SessionBreakdownSignals,
    SessionBreakdownSpec,
    advance_session_breakdown_reentry,
    arm_session_breakdown_reentry,
    build_session_breakdown_signals,
    build_short_discovery_masks,
    close_session_breakdown_teacher_trade,
    mark_session_breakdown_discovery_open,
    mark_session_breakdown_reentry_open,
    session_breakdown_discovery_entry_allowed,
)


ENTRY_OPERATIONAL_LABELS = ["short", "hold", "buy"]
MANAGEMENT_OPERATIONAL_LABELS = ["hold", "close_pos1", "close_pos2"]
# Position-observation geometry. The legacy layout is
# [slot1 12 | slot2 12 | globals 8] = 32. Extra slots are appended *after* the
# globals so every legacy offset stays put and a converted checkpoint keeps
# parity while the extra slots are empty.
PER_SLOT_FEATURE_DIM = 12
GLOBAL_POSITION_FEATURE_DIM = 8
LEGACY_POSITION_SLOTS = 2


def management_operational_labels(slot_count: int) -> list[str]:
    """`[hold, close_pos1 .. close_posN]` for the configured slot count."""
    return ["hold"] + [f"close_pos{index}" for index in range(1, int(slot_count) + 1)]
ENTRY_OUTCOME_LABELS = ["bad", "neutral", "good"]
MANAGEMENT_PRIORITY_BY_LABEL = {
    "no_exit": 0,
    "hedge_complete": 1,
    "time_decay": 2,
    "take_profit": 3,
    "regime_flip": 4,
    "risk_cut": 5,
    "stop_out": 6,
}

ENTRY_RUNTIME_REQUIRED_INDICATORS = {
    "price_to_ema20",
    "price_to_ema50",
    "ema_gap_20_50",
    "ema_gap_50_200",
    "ema_slope_20",
    "efficiency_ratio_120",
    "directional_persistence_30",
    "breakout_pressure_60",
    "rejection_pressure_10",
    "bearish_rejection_10",
    "rsi14_centered",
    "session_position",
    "bollinger_bandwidth_20",
    "atr14_to_stop",
}
ENTRY_RUNTIME_REQUIRED_MICRO = {"close_location_value", "range_to_atr", "spread_to_stop"}
RAW_MICRO_BREAKOUT240_FEATURE = "breakout_pressure_240_history"
RAW_MICRO_HTF_TREND_FEATURE = "sma192_slope_atr_history"
RAW_COMPACT_OBSERVATION_SCHEMA = "raw_compact_v1"
RAW_MICRO_REPLACEMENT_FEATURES = {
    RAW_MICRO_BREAKOUT240_FEATURE,
    RAW_MICRO_HTF_TREND_FEATURE,
}
MANAGEMENT_RUNTIME_REQUIRED_INDICATORS = {
    "price_to_ema20",
    "ema_gap_20_50",
    "ema_gap_50_200",
    "directional_persistence_30",
    "breakout_pressure_60",
    "rsi14_centered",
    "bearish_rejection_10",
    "rejection_pressure_10",
    "atr14_to_stop",
    "post_gap_cooldown",
    "efficiency_ratio_30",
    "realized_vol_60_to_stop",
}


@dataclass(frozen=True)
class RevivalConfig:
    bundle_path: str = "data/processed_gold_v1_s7_t16/dataset_bundle.npz"
    metadata_path: str = "data/processed_gold_v1_s7_t16/metadata.json"
    preload_bundle_in_memory: bool = True
    split: str = "train"
    episode_max_steps: int = 2048
    random_reset: bool = True
    seed: int = 7
    initial_portfolio_usd: float = 500.0
    # Concurrent position slots. The legacy value is 2 and the observation keeps
    # the legacy 32-dim block at the same offsets, appending extra slots after
    # the globals: [slot1 12 | slot2 12 | globals 8 | slot3 12 | ...]. The
    # exposure globals keep the /2.0 divisor on purpose, so they read as
    # exposure in units of legacy capacity (1.5 with three positions) and stay
    # identical while the extra slots are empty.
    position_slots: int = 2
    lot_size: float = 0.01
    point_size: float = 1.0
    usd_per_point_at_base_lot: float = 1.0
    base_lot_size: float = 0.01
    stop_points: float = 7.0
    target_points: float = 16.0
    regime_envelope_enabled: bool = False
    regime_envelope_low_atr_threshold_points: float = 0.5071127414703369
    regime_envelope_high_atr_threshold_points: float = 0.861054003238678
    regime_envelope_low_stop_points: float = 7.0
    regime_envelope_low_target_points: float = 16.0
    regime_envelope_mid_stop_points: float = 7.0
    regime_envelope_mid_target_points: float = 16.0
    regime_envelope_high_stop_points: float = 11.0
    regime_envelope_high_target_points: float = 18.0
    # Synthetic round-trip execution cost. It is deducted once from realized
    # PnL and never used to shift market prices or barrier geometry.
    slippage_points: float = 0.0
    # RAW account contract: spread-derived observation channels are forced to
    # zero in train/eval/live. Broker fills still determine actual live PnL.
    raw_account_zero_spread: bool = False
    # Generic causal opening-range setup. Disabled by default so historical
    # runs/checkpoints retain their original entry and envelope behavior.
    session_breakdown_setup_enabled: bool = False
    session_breakdown_timezone: str = "America/New_York"
    session_breakdown_start_minute: int = 570
    session_breakdown_range_minutes: int = 30
    session_breakdown_trade_minutes: int = 120
    session_breakdown_stop_atr_multiple: float = 2.50
    session_breakdown_min_stop_points: float = 2.0
    session_breakdown_target_enabled: bool = False
    session_breakdown_target_reference_r: float = 1.0
    session_breakdown_max_hold_bars: int = 18
    session_breakdown_force_close_on_horizon: bool = True
    session_breakdown_teacher_management_targets: bool = True
    session_breakdown_reentry_enabled: bool = False
    session_breakdown_reentry_depth_atr: float = 0.50
    session_breakdown_reentry_end_minutes: int = 210
    session_breakdown_reentry_wait_bars_after_exit: int = 3
    session_breakdown_max_entries_per_day: int = 2
    session_breakdown_reentry_supervision_weight: float = 2.50
    # Run114B opt-in: the proven tier-A signal remains the only positive
    # teacher, while this causal arm only makes short exploration legal.
    session_breakdown_discovery_enabled: bool = False
    session_breakdown_discovery_start_minute: int = 480
    session_breakdown_discovery_end_minute: int = 810
    session_breakdown_discovery_impulse_bars: int = 3
    session_breakdown_discovery_impulse_atr_multiple: float = 0.40
    session_breakdown_discovery_breakout_lookback_bars: int = 12
    session_breakdown_discovery_armed_bars: int = 6
    session_breakdown_discovery_max_close_location: float = 0.45
    session_breakdown_discovery_stop_atr_multiple: float = 2.0
    session_breakdown_discovery_max_hold_bars: int = 15
    session_breakdown_discovery_max_entries_per_day: int = 3
    session_breakdown_discovery_min_entry_gap_bars: int = 3
    session_breakdown_max_concurrent_positions: int = 1
    # Run114C opt-in: slot 1 is reserved for the trusted teacher and slot 2
    # for discovery. Slot identity then carries source without changing obs.
    session_breakdown_source_slot_routing_enabled: bool = False
    barrier_grace_bars: int = 0
    enforce_max_hold_exit: bool = False
    # Opt-in horizon overlay for mature long policies. Once the normal
    # max-hold is reached, only a still-profitable trade that made meaningful
    # progress and retained at least half of its MFE may remain open.
    management_long_max_hold_grace_enabled: bool = False
    management_long_max_hold_grace_bars: int = 64
    management_long_max_hold_grace_min_pnl_to_target: float = 0.10
    management_long_max_hold_grace_min_mfe_to_target: float = 0.25
    management_long_max_hold_grace_min_retained_mfe: float = 0.50
    defer_episode_truncation_until_flat: bool = False
    fixed_post_close_cooldown_bars: int = 0
    management_only_episodes_path: str = ""
    management_only_cost_points: float = -1.0
    management_only_end_on_close: bool = True
    management_only_min_manual_close_bars: int = 0
    management_only_side_filter: str = "both"
    management_teacher_labels_path: str = ""
    management_teacher_delta_reward_enabled: bool = False
    management_teacher_delta_reward_scale: float = 1.0
    management_teacher_delta_reward_clip: float = 3.0
    management_signal_persistence_bars: int = 6
    free_management_closes: bool = False
    # Opt-in so historical checkpoints retain their original two-slot mask.
    # When enabled, heuristic guidance exposes only its selected slot.
    management_target_slot_only_mask_enabled: bool = False
    min_manual_close_bars: int = 0
    # Opt-in deterministic continuation overlay. A valid manual-close intent
    # arms a pending close after this many additional completed bars. Barriers
    # and max-hold remain active while the close is deferred.
    management_manual_close_deferral_bars: int = 0
    ignore_semantic_reward_signals: bool = False
    # Defaults preserve the historical broad risk-cut behavior. New runs can
    # require age and adverse PnL without changing old checkpoint evaluation.
    management_risk_cut_min_hold_bars: int = 0
    management_risk_cut_max_pnl_to_stop: float = 1.0e9
    management_risk_cut_min_atr_to_stop: float = 1.50
    management_take_profit_min_hold_bars: int = 40
    management_take_profit_hard_pnl_to_target: float = 0.94
    management_take_profit_soft_pnl_to_target: float = 0.74
    management_take_profit_soft_mfe_to_target: float = 0.90
    management_take_profit_retrace_fraction: float = 0.54
    management_regime_flip_min_hold_bars: int = 48
    management_regime_flip_min_pnl_to_target: float = 0.62
    management_regime_flip_min_mfe_to_target: float = 0.76
    # Run18 D2 / Run19 dry-run: late-stop giveback gate. Run18 ran this gate
    # operationally and the regime_flip count nearly doubled while avg PnL
    # halved -- the gate intercepted normal retracements, not just terminal
    # stops. Run19 reverts it to diagnostic-only via
    # ``management_giveback_dry_run=True``: when the gate would fire, the env
    # only increments slot counters and logs hits on trade_close. No effect on
    # action, target, reward, or supervised semantics. Set dry_run=False to
    # reactivate the operational path with whatever thresholds are tuned then.
    management_giveback_min_hold_bars: int = 180
    management_giveback_min_mfe_to_target: float = 0.30
    management_giveback_max_pnl_to_mfe: float = 0.30
    management_giveback_dry_run: bool = True
    # Run27: the SFT late-giveback gate graduates from pure telemetry to a
    # conservative operational take-profit close. It can only fire at the
    # first threshold crossing; max-score telemetry stays diagnostic-only.
    sft_late_giveback_enabled: bool = True
    sft_late_giveback_checkpoint: str = "training_artifacts/SFTLateGivebackProbe1/sft_late_giveback.pt"
    sft_late_giveback_device: str = "cpu"
    sft_late_giveback_score_threshold: float = 0.995
    sft_late_giveback_operational: bool = False
    # Run22/23: conservative win-rate guard. Unlike the Run18 giveback gate,
    # this only closes trades that are still positive after meaningful MFE and
    # have current adverse pressure. Run23 tightens the trigger after Run22
    # improved WR but clipped too many winners.
    management_win_guard_enabled: bool = True
    management_win_guard_min_hold_bars: int = 180
    management_win_guard_min_mfe_to_target: float = 0.70
    management_win_guard_min_pnl_to_target: float = 0.44
    management_win_guard_max_pnl_to_mfe: float = 0.40
    management_win_guard_adverse_pressure: float = 0.10
    # Run40 returns to the Run37/38 operational surface. Run39's activity
    # looseners raised turnover but converted too many winners into small
    # exits, so healthy-head learning starts from the stronger trading logic.
    management_time_decay_min_bars: int = 240
    management_time_decay_max_abs_pnl_to_stop: float = 0.12
    management_time_decay_max_mfe_to_target: float = 0.22
    management_long_activity_exit_enabled: bool = True
    management_long_activity_exit_min_hold_bars: int = 420
    management_long_activity_exit_min_mfe_to_target: float = 0.34
    management_long_activity_exit_min_pnl_to_target: float = 0.16
    management_long_activity_exit_max_pnl_to_mfe: float = 0.52
    management_long_activity_exit_adverse_pressure: float = 0.08
    # Run37: oracle-confirmed longs are the strongest slice in Run36
    # (`long/agree` PF 1.28 vs `long/neutral` PF 1.05). Keep the broad
    # activity exit for weaker longs, but require a deeper, older winner
    # before clipping a trade that the oracle agreed with at entry.
    management_long_activity_oracle_agree_min_hold_bars: int = 540
    management_long_activity_oracle_agree_min_mfe_to_target: float = 0.42
    management_long_activity_oracle_agree_min_pnl_to_target: float = 0.22
    management_long_activity_oracle_agree_max_pnl_to_mfe: float = 0.40
    management_long_activity_oracle_agree_adverse_pressure: float = 0.11
    # Run78: selective winner extension. Counterfactuals from Run77 showed
    # that stop_out/manual loser closes should not be loosened, but a subset of
    # manual take_profit winners would hit the original target if kept alive.
    # Run81 disables this again: the A/B was a risk-adjusted wash and the
    # economic variable under test must stay isolated.
    management_tp_extension_enabled: bool = False
    management_tp_extension_min_hold_bars: int = 180
    management_tp_extension_min_mfe_to_target: float = 0.50
    management_tp_extension_min_pnl_to_target: float = 0.25
    management_tp_extension_min_retained_mfe: float = 0.60
    management_tp_extension_max_hold_bars: int = 960
    entry_quality_floor: float = 0.12
    entry_long_quality_floor: float = 0.16
    entry_long_trend_pullback_quality_floor: float = 0.50
    # Hard-disable specific entry semantic targets per side. Run70 keeps the
    # repeatedly bad ``trend_pullback|long`` slice disabled and blocks
    # ``continuation_momentum|long`` again after Run69 showed it as a direct
    # PF leak while the run was otherwise stable.
    entry_long_disabled_semantics: tuple[str, ...] = ("trend_pullback", "continuation_momentum")
    entry_short_disabled_semantics: tuple[str, ...] = ()
    entry_side_filter: str = "both"
    # Run76 tried explicit, profile-derived quality bands after realized
    # weighting failed. The result was quality whack-a-mole: targeted deciles
    # improved but adjacent buckets became the new bleeders. Keep the machinery
    # as opt-in diagnostics, but Run77 defaults back to score-based oracle
    # control rather than quality-band masks.
    entry_short_breakout_quality_band_filter_enabled: bool = False
    entry_short_breakout_quality_reject_low_min: float = 0.42
    entry_short_breakout_quality_reject_low_max: float = 0.48
    entry_short_breakout_quality_reject_mid_min: float = 0.538
    entry_short_breakout_quality_reject_mid_max: float = 0.545
    entry_short_breakout_quality_reject_high_min: float = 0.557
    entry_short_breakout_quality_reject_high_max: float = 0.5735
    entry_short_breakout_quality_reject_top_min: float = 0.582
    entry_short_breakout_quality_reject_top_max: float = 0.5925
    entry_long_breakout_quality_band_filter_enabled: bool = False
    entry_long_breakout_quality_reject_low_min: float = 0.0
    entry_long_breakout_quality_reject_low_max: float = 0.0
    entry_long_breakout_quality_reject_mid_min: float = 0.0
    entry_long_breakout_quality_reject_mid_max: float = 0.0
    entry_long_breakout_quality_reject_high_min: float = 0.610
    entry_long_breakout_quality_reject_high_max: float = 0.655
    entry_long_breakout_quality_reject_top_min: float = 0.0
    entry_long_breakout_quality_reject_top_max: float = 0.0
    entry_long_breakout_htf_trend_filter_enabled: bool = False
    entry_long_breakout_htf_h4_delta_min_points: float = 0.0
    entry_long_breakout_htf_d1_delta_min_points: float = 0.0
    entry_long_breakout_htf_sma_gap_min_points: float = 0.0
    entry_long_breakout_htf_sma_slope_min_points: float = 0.0
    entry_long_breakout_htf_breakout240_min: float = 0.0
    entry_long_range_quality_band_filter_enabled: bool = False
    entry_long_range_quality_reject_low_min: float = 0.160
    entry_long_range_quality_reject_low_max: float = 0.16265
    entry_long_range_quality_reject_mid_min: float = 0.1684
    entry_long_range_quality_reject_mid_max: float = 0.1733
    entry_short_quality_floor: float = 0.26
    # Run35 lowers side-selection margins again. The activity bottleneck is
    # mostly slot turnover, but once a slot is free we should not require a
    # wide side-score spread before taking a valid setup.
    entry_quality_margin: float = 0.03
    entry_short_quality_margin: float = 0.08
    entry_long_regime_bonus_scale: float = 0.08
    entry_short_regime_penalty_scale: float = 0.12
    entry_short_early_session_penalty: float = 0.12
    # Run60: train entry_outcome from an execution-path EV label instead of the
    # older loose MFE/MAE heuristic. The label answers: "if we execute on the
    # next bar open with this SL/TP, is the forward path bad/neutral/good?"
    entry_outcome_target_mode: str = "path_ev"
    entry_outcome_horizon_bars: int = 240
    entry_outcome_neutral_ev_band_points: float = 0.25
    entry_outcome_good_mfe_to_target: float = 0.55
    entry_outcome_good_max_mae_to_stop: float = 0.75
    entry_outcome_bad_max_mfe_to_target: float = 0.35
    entry_outcome_bad_min_mae_to_stop: float = 0.55
    build_entry_outcome_targets: bool = True
    hard_mask_inactive_entries: bool = True
    reward_no_edge_entry_penalty: float = 0.04
    reward_negative_quality_penalty_scale: float = 0.02
    reward_negative_quality_fixed_penalty: float = 0.01
    reward_negative_quality_penalty_clip: float = 0.06
    reward_realized_pnl_scale: float = 0.01
    reward_unrealized_delta_scale: float = 0.0025
    reward_use_equity_delta: bool = False
    reward_shift_execution_cost_to_entry: bool = False
    reward_equity_delta_scale: float = 0.0025
    reward_equity_delta_clip: float = 0.08
    reward_drawdown_scale: float = 0.0015
    reward_false_manual_close_penalty: float = 0.02
    reward_churn_penalty_per_event: float = 0.0025
    reward_auto_target_penalty: float = 0.004
    reward_auto_stop_penalty: float = 0.015
    reward_hedge_quality_bonus: float = 0.015
    reward_hedge_quality_penalty: float = 0.01
    reward_valid_entry_bonus: float = 0.0
    reward_missed_entry_opportunity_penalty: float = 0.0
    reward_positive_quality_bonus_scale: float = 0.008
    reward_quick_close_penalty: float = 0.005
    reward_quick_close_min_hold_bars: int = 5
    reward_winner_target_capture_bonus_scale: float = 0.18
    reward_winner_target_capture_bonus_clip: float = 0.06
    reward_low_target_capture_penalty_scale: float = 0.34
    reward_low_target_capture_threshold: float = 0.82
    reward_low_mfe_capture_penalty_scale: float = 0.26
    reward_low_mfe_capture_threshold: float = 0.88
    reward_premature_winner_retrace_penalty_scale: float = 0.24
    reward_premature_winner_min_mfe_points: float = 6.0
    reward_premature_winner_retrace_threshold: float = 0.84
    reward_short_winner_capture_scale: float = 0.35
    reward_high_sl_usage_penalty_scale: float = 0.055
    reward_high_sl_usage_threshold: float = 0.62
    reward_loser_giveback_penalty_scale: float = 0.060
    reward_loser_giveback_min_mfe_to_target: float = 0.30
    reward_loser_giveback_min_sl_usage: float = 0.35
    reward_capture_penalty_clip: float = 0.075
    trading_day_bars: int = 1379
    metric_checkpoint_steps: tuple[int, ...] = (3000, 6000)
    log_dir: str = "logs"
    run_name: str = "revival_v1"
    log_observation_vectors: bool = False
    log_action_masks: bool = False
    log_policy_trace: bool = False
    log_reward_breakdown: bool = True
    log_trade_events: bool = True
    # Diagnostic-only counterfactual: after a trade is closed, look ahead in
    # the historical path and record what would have happened if the position
    # had not been closed. This is logged only on trade_close and must never
    # feed observations, targets, rewards, or actions.
    log_forward_close_counterfactuals: bool = True
    forward_close_counterfactual_horizons: tuple[int, ...] = (64, 180, 480, 960)
    log_step_summary: bool = True
    log_step_summary_every: int = 1000
    flush_logs_every_step: bool = False
    flush_logs_every_n_events: int = 128


@dataclass
class PositionSlot:
    slot_id: int
    trade_id: int = 0
    cooldown_remaining: int = 0
    consecutive_wins: int = 0
    consecutive_losses: int = 0
    is_open: bool = False
    side: int = 0
    entry_price: float = 0.0
    entry_index: int = -1
    entry_time_real: int = 0
    reward_entry_cost_charged: bool = False
    stop_price: float = 0.0
    target_price: float = 0.0
    stop_points: float = 0.0
    target_points: float = 0.0
    target_enabled: bool = True
    max_hold_bars: int = 0
    force_close_on_max_hold_bar: bool = False
    envelope_regime: str = "default"
    entry_source: str = "default"
    entry_atr_points: float = 0.0
    teacher_setup: str = ""
    teacher_tier: str = ""
    teacher_signal_index: int = -1
    teacher_tier_a_signal_index: int = -1
    teacher_tier_a_exit_index: int = -1
    teacher_pullback_index: int = -1
    teacher_signal_time: int = 0
    teacher_opening_range_low: float = 0.0
    teacher_opening_range_high: float = 0.0
    teacher_h4_delta: float = 0.0
    teacher_d1_delta: float = 0.0
    teacher_sma_fast: float = 0.0
    teacher_sma_slow: float = 0.0
    teacher_exit_index: int = -1
    teacher_exit_price: float = 0.0
    teacher_exit_reason: str = ""
    teacher_net_points: float = 0.0
    lot_size: float = 0.01
    hold_bars: int = 0
    mfe_points: float = 0.0
    mae_points: float = 0.0
    mfe_peak_index: int = -1
    last_realized_pnl_usd: float = 0.0
    last_exit_reason: str = ""
    sticky_close_semantic_target: int = -1
    sticky_close_until_index: int = -1
    sticky_close_subtype: str | None = None
    pending_management_subtype: str | None = None
    deferred_manual_close_request_index: int = -1
    deferred_manual_close_request_hold_bars: int = -1
    deferred_manual_close_target_hold_bars: int = -1
    deferred_manual_close_semantic_action: int = -1
    deferred_manual_close_semantic_target: int = -1
    entry_quality_score: float = 0.0
    entry_semantic_target_label: str = ""
    entry_oracle_directional_label: str = "neutral"
    giveback_would_fire_count: int = 0
    giveback_first_fire_bar: int = -1
    giveback_last_fire_bar: int = -1
    sft_late_giveback_score_count: int = 0
    sft_late_giveback_would_cut_count: int = 0
    sft_late_giveback_last_scored_bar: int = -1
    sft_late_giveback_first_bar: int = -1
    sft_late_giveback_last_bar: int = -1
    sft_late_giveback_first_score: float = 0.0
    sft_late_giveback_last_score: float = 0.0
    sft_late_giveback_max_score: float = -1.0
    sft_late_giveback_max_score_bar: int = -1
    sft_late_giveback_max_score_pnl_points: float = 0.0
    sft_late_giveback_max_score_mfe_points: float = 0.0
    sft_late_giveback_max_score_retrace_fraction: float = 0.0
    sft_late_giveback_first_threshold_bar: int = -1
    sft_late_giveback_first_threshold_score: float = 0.0
    sft_late_giveback_first_threshold_pnl_points: float = 0.0
    sft_late_giveback_first_threshold_mfe_points: float = 0.0
    sft_late_giveback_first_threshold_retrace_fraction: float = 0.0
    tp_extension_defer_count: int = 0
    tp_extension_first_defer_bar: int = -1
    tp_extension_last_defer_bar: int = -1
    tp_extension_first_subtype: str = ""
    tp_extension_last_subtype: str = ""
    tp_extension_first_pnl_points: float = 0.0
    tp_extension_first_mfe_points: float = 0.0
    tp_extension_max_pnl_points: float = 0.0
    tp_extension_max_mfe_points: float = 0.0

    def side_label(self) -> str:
        if self.side > 0:
            return "long"
        if self.side < 0:
            return "short"
        return "flat"

    def to_dict(self, current_price: float, point_value_usd: float, point_size: float) -> dict[str, Any]:
        unrealized_points = 0.0
        unrealized_usd = 0.0
        if self.is_open:
            unrealized_points = (current_price - self.entry_price) / point_size * self.side
            unrealized_usd = unrealized_points * point_value_usd * (self.lot_size / 0.01)
        return {
            "slot_id": self.slot_id,
            "trade_id": self.trade_id,
            "is_open": self.is_open,
            "side": self.side,
            "side_label": self.side_label(),
            "entry_price": self.entry_price,
            "entry_index": self.entry_index,
            "entry_time_real": self.entry_time_real,
            "stop_price": self.stop_price,
            "target_price": self.target_price,
            "stop_points": self.stop_points,
            "target_points": self.target_points,
            "target_enabled": self.target_enabled,
            "max_hold_bars": self.max_hold_bars,
            "entry_source": self.entry_source,
            "teacher_setup": self.teacher_setup,
            "teacher_tier": self.teacher_tier,
            "lot_size": self.lot_size,
            "hold_bars": self.hold_bars,
            "cooldown_remaining": self.cooldown_remaining,
            "consecutive_wins": self.consecutive_wins,
            "consecutive_losses": self.consecutive_losses,
            "mfe_points": self.mfe_points,
            "mae_points": self.mae_points,
            "mfe_peak_index": self.mfe_peak_index,
            "last_realized_pnl_usd": self.last_realized_pnl_usd,
            "last_exit_reason": self.last_exit_reason,
            "deferred_manual_close_active": self.deferred_manual_close_target_hold_bars >= 0,
            "deferred_manual_close_request_hold_bars": self.deferred_manual_close_request_hold_bars,
            "deferred_manual_close_target_hold_bars": self.deferred_manual_close_target_hold_bars,
            "unrealized_points": unrealized_points,
            "unrealized_usd": unrealized_usd,
        }


@dataclass
class PerformanceTracker:
    initial_equity_usd: float = 0.0
    realized_pnl_usd: float = 0.0
    unrealized_pnl_usd: float = 0.0
    peak_equity_usd: float = 0.0
    current_drawdown_usd: float = 0.0
    max_drawdown_usd: float = 0.0
    gross_profit_usd: float = 0.0
    gross_loss_usd: float = 0.0
    trade_count: int = 0
    entry_count: int = 0
    win_count: int = 0
    loss_count: int = 0
    breakeven_count: int = 0
    auto_tp_count: int = 0
    auto_stop_count: int = 0
    manual_close_count: int = 0
    invalid_action_count: int = 0
    hedge_entry_count: int = 0
    teacher_opportunity_count: int = 0
    teacher_accept_count: int = 0
    teacher_skip_count: int = 0
    teacher_initial_opportunity_count: int = 0
    teacher_initial_accept_count: int = 0
    teacher_initial_skip_count: int = 0
    teacher_reentry_opportunity_count: int = 0
    teacher_reentry_accept_count: int = 0
    teacher_reentry_skip_count: int = 0
    discovery_opportunity_count: int = 0
    discovery_accept_count: int = 0
    discovery_skip_count: int = 0
    time_since_last_entry: int = 0
    time_since_last_close: int = 0
    bars_seen: int = 0

    def advance_timers(self) -> None:
        self.time_since_last_entry += 1
        self.time_since_last_close += 1
        self.bars_seen += 1

    def snapshot(self, *, trading_day_bars: int = 1379) -> dict[str, Any]:
        pnl = self.realized_pnl_usd + self.unrealized_pnl_usd
        equity = self.initial_equity_usd + pnl
        avg_win = self.gross_profit_usd / max(self.win_count, 1)
        avg_loss = self.gross_loss_usd / max(self.loss_count, 1)
        profit_factor = self.gross_profit_usd / max(self.gross_loss_usd, 1e-6)
        trading_days = self.bars_seen / max(trading_day_bars, 1) if self.bars_seen > 0 else 0.0
        trades_per_day = self.trade_count / trading_days if trading_days > 0.0 else 0.0
        return {
            "initial_equity_usd": self.initial_equity_usd,
            "realized_pnl_usd": self.realized_pnl_usd,
            "unrealized_pnl_usd": self.unrealized_pnl_usd,
            "pnl_usd": pnl,
            "equity_usd": equity,
            "portfolio_current_usd": equity,
            "peak_equity_usd": self.peak_equity_usd,
            "portfolio_peak_usd": self.peak_equity_usd,
            "current_drawdown_usd": self.current_drawdown_usd,
            "max_drawdown_usd": self.max_drawdown_usd,
            "gross_profit_usd": self.gross_profit_usd,
            "gross_loss_usd": self.gross_loss_usd,
            "trade_count": self.trade_count,
            "entry_count": self.entry_count,
            "win_count": self.win_count,
            "loss_count": self.loss_count,
            "breakeven_count": self.breakeven_count,
            "win_rate": self.win_count / max(self.trade_count, 1),
            "profit_factor": profit_factor,
            "avg_win_usd": avg_win,
            "avg_loss_usd": avg_loss,
            "avg_winner_usd": avg_win,
            "avg_loser_usd": -avg_loss,
            "auto_tp_count": self.auto_tp_count,
            "auto_stop_count": self.auto_stop_count,
            "manual_close_count": self.manual_close_count,
            "invalid_action_count": self.invalid_action_count,
            "hedge_entry_count": self.hedge_entry_count,
            "teacher_opportunity_count": self.teacher_opportunity_count,
            "teacher_accept_count": self.teacher_accept_count,
            "teacher_skip_count": self.teacher_skip_count,
            "teacher_accept_rate": self.teacher_accept_count
            / max(self.teacher_opportunity_count, 1),
            "teacher_skip_rate": self.teacher_skip_count
            / max(self.teacher_opportunity_count, 1),
            "teacher_initial_opportunity_count": self.teacher_initial_opportunity_count,
            "teacher_initial_accept_count": self.teacher_initial_accept_count,
            "teacher_initial_skip_count": self.teacher_initial_skip_count,
            "teacher_initial_accept_rate": self.teacher_initial_accept_count
            / max(self.teacher_initial_opportunity_count, 1),
            "teacher_reentry_opportunity_count": self.teacher_reentry_opportunity_count,
            "teacher_reentry_accept_count": self.teacher_reentry_accept_count,
            "teacher_reentry_skip_count": self.teacher_reentry_skip_count,
            "teacher_reentry_accept_rate": self.teacher_reentry_accept_count
            / max(self.teacher_reentry_opportunity_count, 1),
            "discovery_opportunity_count": self.discovery_opportunity_count,
            "discovery_accept_count": self.discovery_accept_count,
            "discovery_skip_count": self.discovery_skip_count,
            "discovery_accept_rate": self.discovery_accept_count
            / max(self.discovery_opportunity_count, 1),
            "time_since_last_entry": self.time_since_last_entry,
            "time_since_last_close": self.time_since_last_close,
            "bars_seen": self.bars_seen,
            "trading_days": trading_days,
            "trades_per_day": trades_per_day,
        }


class JsonlLogger:
    def __init__(self, config: RevivalConfig) -> None:
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        self.run_id = f"{config.run_name}_{config.split}_{timestamp}"
        log_dir = Path(config.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        self.path = log_dir / f"{self.run_id}.jsonl"
        self.handle = self.path.open("a", encoding="utf-8")
        self.flush_every_step = config.flush_logs_every_step
        self.flush_every_n_events = max(int(config.flush_logs_every_n_events), 1)
        self._pending_events = 0

    def log(self, event: str, payload: Mapping[str, Any]) -> None:
        record = {
            "event": event,
            "logged_at": datetime.now(UTC).isoformat(),
            "run_id": self.run_id,
            **to_serializable(payload),
        }
        self.handle.write(json.dumps(record, ensure_ascii=True) + "\n")
        self._pending_events += 1
        if self.flush_every_step or self._pending_events >= self.flush_every_n_events:
            self.handle.flush()
            self._pending_events = 0

    def flush(self) -> None:
        if self.handle.closed:
            return
        self.handle.flush()
        self._pending_events = 0

    def close(self) -> None:
        if not self.handle.closed:
            self.flush()
            self.handle.close()


class SFTLateGivebackRuntime:
    """Small inference wrapper for the offline late-giveback SFT checkpoint."""

    def __init__(
        self,
        *,
        checkpoint_path: str,
        device_name: str,
        score_threshold: float,
    ) -> None:
        self.checkpoint_path = str(checkpoint_path)
        self.device_name = str(device_name)
        self.score_threshold = float(score_threshold)
        self.status: dict[str, Any] = {
            "enabled": True,
            "ready": False,
            "checkpoint": self.checkpoint_path,
            "device": self.device_name,
        }
        self.model: Any = None
        self.device: Any = None
        self.input_dim = 0
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.min_hold_bars = 180
        self.min_mfe_to_target = 0.45
        self.max_pnl_to_mfe = 0.55
        self.min_current_pnl_to_target = 0.0
        self._load()

    def _load(self) -> None:
        path = Path(self.checkpoint_path)
        if not path.exists():
            self.status.update({"ready": False, "reason": "checkpoint_missing"})
            return
        try:
            import torch
            from torch import nn

            class _LateGivebackNet(nn.Module):
                def __init__(self, input_dim: int, hidden_dim: int) -> None:
                    super().__init__()
                    mid_dim = max(hidden_dim // 2, 64)
                    self.net = nn.Sequential(
                        nn.Linear(input_dim, hidden_dim),
                        nn.LayerNorm(hidden_dim),
                        nn.SiLU(),
                        nn.Dropout(0.0),
                        nn.Linear(hidden_dim, hidden_dim),
                        nn.LayerNorm(hidden_dim),
                        nn.SiLU(),
                        nn.Dropout(0.0),
                        nn.Linear(hidden_dim, mid_dim),
                        nn.LayerNorm(mid_dim),
                        nn.SiLU(),
                        nn.Linear(mid_dim, 1),
                    )

                def forward(self, x: Any) -> Any:
                    return self.net(x)

            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            raw_config = dict(checkpoint.get("config") or {})
            self.input_dim = int(checkpoint["input_dim"])
            hidden_dim = int(raw_config.get("hidden_dim", 192))
            self.model = _LateGivebackNet(self.input_dim, hidden_dim)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            requested_device = self.device_name
            if requested_device == "auto":
                requested_device = "cuda" if torch.cuda.is_available() else "cpu"
            self.device = torch.device(requested_device)
            self.model.to(self.device)
            self.model.eval()
            normalization = checkpoint["normalization"]
            self.mean = np.asarray(normalization["mean"], dtype=np.float32)
            self.std = np.asarray(normalization["std"], dtype=np.float32)
            self.std = np.where(self.std < 1e-6, 1.0, self.std).astype(np.float32)
            self.min_hold_bars = int(raw_config.get("min_hold_bars", self.min_hold_bars))
            self.min_mfe_to_target = float(raw_config.get("min_mfe_to_target", self.min_mfe_to_target))
            self.max_pnl_to_mfe = float(raw_config.get("max_pnl_to_mfe", self.max_pnl_to_mfe))
            self.min_current_pnl_to_target = float(
                raw_config.get("min_current_pnl_to_target", self.min_current_pnl_to_target)
            )
            self.status.update(
                {
                    "ready": True,
                    "device": str(self.device),
                    "input_dim": self.input_dim,
                    "score_threshold": self.score_threshold,
                    "min_hold_bars": self.min_hold_bars,
                    "min_mfe_to_target": self.min_mfe_to_target,
                    "max_pnl_to_mfe": self.max_pnl_to_mfe,
                    "min_current_pnl_to_target": self.min_current_pnl_to_target,
                }
            )
        except Exception as exc:
            self.status.update({"ready": False, "reason": "load_failed", "error": str(exc)})
            self.model = None

    @property
    def ready(self) -> bool:
        return bool(self.status.get("ready")) and self.model is not None and self.mean is not None and self.std is not None

    def eligible(self, *, hold_bars: int, pnl_points: float, mfe_points: float, target_points: float) -> bool:
        if not self.ready:
            return False
        if int(hold_bars) < self.min_hold_bars:
            return False
        if float(mfe_points) < self.min_mfe_to_target * max(float(target_points), 1e-6):
            return False
        if float(pnl_points) < self.min_current_pnl_to_target * max(float(target_points), 1e-6):
            return False
        if float(mfe_points) <= 0.0:
            return False
        return float(pnl_points) <= float(mfe_points) * self.max_pnl_to_mfe

    def score(self, feature: np.ndarray) -> float | None:
        if not self.ready:
            return None
        if feature.shape[0] != self.input_dim or self.mean is None or self.std is None:
            self.status.update(
                {
                    "ready": False,
                    "reason": "feature_dim_mismatch",
                    "feature_dim": int(feature.shape[0]),
                    "input_dim": int(self.input_dim),
                }
            )
            return None
        import torch

        z = ((feature.astype(np.float32, copy=False) - self.mean) / self.std).astype(np.float32, copy=False)
        with torch.inference_mode():
            tensor = torch.from_numpy(z).unsqueeze(0).to(self.device)
            value = torch.sigmoid(self.model(tensor)).reshape(()).detach().cpu().item()
        return float(value)


class RevivalEnv:
    def __init__(
        self,
        config: RevivalConfig | None = None,
        *,
        reward_system: RewardV1 | None = None,
        reward_config: RewardV1Config | None = None,
    ) -> None:
        self.config = config or RevivalConfig()
        self._entry_side_filter = str(self.config.entry_side_filter).strip().lower()
        if self._entry_side_filter not in {"both", "long", "short"}:
            raise ValueError(
                "entry_side_filter must be one of {'both', 'long', 'short'}, "
                f"got {self.config.entry_side_filter!r}"
            )
        if bool(self.config.session_breakdown_reentry_enabled):
            if not bool(self.config.session_breakdown_setup_enabled):
                raise ValueError(
                    "session_breakdown_reentry_enabled requires "
                    "session_breakdown_setup_enabled"
                )
            if int(self.config.session_breakdown_reentry_wait_bars_after_exit) < 1:
                raise ValueError("session breakdown reentry wait must be at least one bar")
            if int(self.config.session_breakdown_reentry_end_minutes) <= 0:
                raise ValueError("session breakdown reentry window must be positive")
            if float(self.config.session_breakdown_reentry_depth_atr) < 0.0:
                raise ValueError("session breakdown reentry depth cannot be negative")
            if int(self.config.session_breakdown_max_entries_per_day) < 2:
                raise ValueError("session breakdown reentry requires at least two daily entries")
            if float(self.config.session_breakdown_reentry_supervision_weight) < 1.0:
                raise ValueError("session breakdown reentry supervision weight must be >= 1")
        if bool(self.config.session_breakdown_discovery_enabled):
            if not bool(self.config.session_breakdown_setup_enabled):
                raise ValueError(
                    "session_breakdown_discovery_enabled requires "
                    "session_breakdown_setup_enabled"
                )
            if int(self.config.session_breakdown_discovery_end_minute) <= int(
                self.config.session_breakdown_discovery_start_minute
            ):
                raise ValueError("session breakdown discovery window is invalid")
            if int(self.config.session_breakdown_discovery_impulse_bars) < 1:
                raise ValueError("session breakdown discovery impulse bars must be positive")
            if float(self.config.session_breakdown_discovery_impulse_atr_multiple) <= 0.0:
                raise ValueError("session breakdown discovery impulse threshold must be positive")
            if int(self.config.session_breakdown_discovery_breakout_lookback_bars) < 2:
                raise ValueError("session breakdown discovery lookback must be at least two")
            if int(self.config.session_breakdown_discovery_armed_bars) < 1:
                raise ValueError("session breakdown discovery arm must be positive")
            if not 0.0 <= float(
                self.config.session_breakdown_discovery_max_close_location
            ) <= 1.0:
                raise ValueError("session breakdown discovery close location must be in [0, 1]")
            if float(self.config.session_breakdown_discovery_stop_atr_multiple) <= 0.0:
                raise ValueError("session breakdown discovery stop multiple must be positive")
            if int(self.config.session_breakdown_discovery_max_hold_bars) < 1:
                raise ValueError("session breakdown discovery max hold must be positive")
            if int(self.config.session_breakdown_discovery_max_entries_per_day) < 1:
                raise ValueError("session breakdown discovery daily cap must be positive")
            if int(self.config.session_breakdown_discovery_min_entry_gap_bars) < 0:
                raise ValueError("session breakdown discovery entry gap cannot be negative")
        if not 1 <= int(self.config.session_breakdown_max_concurrent_positions) <= 2:
            raise ValueError("session breakdown max concurrent positions must be 1 or 2")
        if bool(self.config.session_breakdown_source_slot_routing_enabled):
            if not bool(self.config.session_breakdown_discovery_enabled):
                raise ValueError(
                    "session breakdown source slot routing requires discovery"
                )
            if int(self.config.session_breakdown_max_concurrent_positions) != 2:
                raise ValueError(
                    "session breakdown source slot routing requires two concurrent slots"
                )
            if self._entry_side_filter != "short":
                raise ValueError(
                    "session breakdown source slot routing requires short-only entries"
                )
        if reward_system is not None:
            self.reward_system = reward_system
        else:
            effective_reward_config = reward_config or RewardV1Config(
                realized_pnl_scale=self.config.reward_realized_pnl_scale,
                unrealized_delta_scale=self.config.reward_unrealized_delta_scale,
                drawdown_scale=self.config.reward_drawdown_scale,
                auto_target_penalty=self.config.reward_auto_target_penalty,
                auto_stop_penalty=self.config.reward_auto_stop_penalty,
                no_edge_entry_penalty=self.config.reward_no_edge_entry_penalty,
                negative_quality_penalty_scale=self.config.reward_negative_quality_penalty_scale,
                negative_quality_fixed_penalty=self.config.reward_negative_quality_fixed_penalty,
                negative_quality_penalty_clip=self.config.reward_negative_quality_penalty_clip,
                false_manual_close_penalty=self.config.reward_false_manual_close_penalty,
                churn_penalty_per_event=self.config.reward_churn_penalty_per_event,
                hedge_quality_bonus=self.config.reward_hedge_quality_bonus,
                hedge_quality_penalty=self.config.reward_hedge_quality_penalty,
                valid_entry_bonus=self.config.reward_valid_entry_bonus,
                missed_entry_opportunity_penalty=self.config.reward_missed_entry_opportunity_penalty,
                positive_quality_bonus_scale=self.config.reward_positive_quality_bonus_scale,
                use_equity_delta_reward=self.config.reward_use_equity_delta,
                shift_execution_cost_to_entry=self.config.reward_shift_execution_cost_to_entry,
                equity_delta_scale=self.config.reward_equity_delta_scale,
                clip_equity_delta_term=self.config.reward_equity_delta_clip,
                quick_close_penalty=self.config.reward_quick_close_penalty,
                quick_close_min_hold_bars=self.config.reward_quick_close_min_hold_bars,
                winner_target_capture_bonus_scale=self.config.reward_winner_target_capture_bonus_scale,
                winner_target_capture_bonus_clip=self.config.reward_winner_target_capture_bonus_clip,
                low_target_capture_penalty_scale=self.config.reward_low_target_capture_penalty_scale,
                low_target_capture_threshold=self.config.reward_low_target_capture_threshold,
                low_mfe_capture_penalty_scale=self.config.reward_low_mfe_capture_penalty_scale,
                low_mfe_capture_threshold=self.config.reward_low_mfe_capture_threshold,
                premature_winner_retrace_penalty_scale=self.config.reward_premature_winner_retrace_penalty_scale,
                premature_winner_min_mfe_points=self.config.reward_premature_winner_min_mfe_points,
                premature_winner_retrace_threshold=self.config.reward_premature_winner_retrace_threshold,
                short_winner_capture_scale=self.config.reward_short_winner_capture_scale,
                high_sl_usage_penalty_scale=self.config.reward_high_sl_usage_penalty_scale,
                high_sl_usage_threshold=self.config.reward_high_sl_usage_threshold,
                loser_giveback_penalty_scale=self.config.reward_loser_giveback_penalty_scale,
                loser_giveback_min_mfe_to_target=self.config.reward_loser_giveback_min_mfe_to_target,
                loser_giveback_min_sl_usage=self.config.reward_loser_giveback_min_sl_usage,
                capture_penalty_clip=self.config.reward_capture_penalty_clip,
            )
            self.reward_system = RewardV1(effective_reward_config)
        self.rng = random.Random(self.config.seed)
        self.metadata = json.loads(Path(self.config.metadata_path).read_text(encoding="utf-8"))
        self.bundle = self._load_bundle(self.config.bundle_path, preload=self.config.preload_bundle_in_memory)
        # Optional collect-path profiling. When ``None`` (default), the hot
        # paths' ``is not None`` guards short-circuit at negligible cost.
        # The trainer flips this on when ``--profile-collect`` is set and
        # reads the accumulators between updates.
        self._profile_accum: dict[str, int] | None = None
        # Hot-path bundle array refs to avoid repeated dict lookups during the
        # collect loop. Same arrays, same dtypes, same indexing — only the
        # access path changes.
        self._close_arr = self.bundle["close"]
        self._open_arr = self.bundle["open"]
        self._high_arr = self.bundle["high"]
        self._low_arr = self.bundle["low"]
        self._micro_features_arr = self.bundle["micro_features"]
        self._indicator_features_arr = self.bundle["indicator_features"]
        self._time_features_arr = self.bundle["time_features"]
        self._bypass_features_arr = self.bundle["bypass_features"]
        self._atr14_points_arr = self.bundle["atr14_points"]
        self._valid_mask_arr = self.bundle["valid_mask"]
        self._time_arr = self.bundle["time"]
        self._time_real_arr = self.bundle["time_real"]
        self._oracle_context_fast_arr = self.bundle["oracle_context_fast"]
        self._oracle_context_mid_arr = self.bundle["oracle_context_mid"]
        self._oracle_context_slow_arr = self.bundle["oracle_context_slow"]
        self._session_breakdown_signals: SessionBreakdownSignals | None = None
        self._session_breakdown_spec: SessionBreakdownSpec | None = None
        self._session_breakdown_reentry_state = SessionBreakdownReentryState()
        self._session_breakdown_discovery_state = SessionBreakdownDiscoveryState()
        self._session_breakdown_discovery_mask = np.zeros(
            self._close_arr.shape,
            dtype=bool,
        )
        self._session_breakdown_discovery_event_mask = np.zeros(
            self._close_arr.shape,
            dtype=bool,
        )
        if bool(self.config.session_breakdown_setup_enabled):
            self._session_breakdown_spec = SessionBreakdownSpec(
                timezone=str(self.config.session_breakdown_timezone),
                start_minute=int(self.config.session_breakdown_start_minute),
                range_minutes=int(self.config.session_breakdown_range_minutes),
                trade_minutes=int(self.config.session_breakdown_trade_minutes),
                stop_atr_multiple=float(self.config.session_breakdown_stop_atr_multiple),
                min_stop_points=float(self.config.session_breakdown_min_stop_points),
                max_hold_bars=int(self.config.session_breakdown_max_hold_bars),
            )
            self._session_breakdown_signals = build_session_breakdown_signals(
                close=self._close_arr,
                high=self._high_arr,
                low=self._low_arr,
                atr14_points=self._atr14_points_arr,
                time_real=self._time_real_arr,
                valid_mask=self._valid_mask_arr,
                spec=self._session_breakdown_spec,
            )
            if bool(self.config.session_breakdown_discovery_enabled):
                (
                    self._session_breakdown_discovery_mask,
                    self._session_breakdown_discovery_event_mask,
                ) = build_short_discovery_masks(
                    close=self._close_arr,
                    high=self._high_arr,
                    low=self._low_arr,
                    atr14_points=self._atr14_points_arr,
                    local_minute=self._session_breakdown_signals.local_minute,
                    local_day=self._session_breakdown_signals.local_day,
                    valid_mask=self._valid_mask_arr,
                    start_minute=int(
                        self.config.session_breakdown_discovery_start_minute
                    ),
                    end_minute=int(
                        self.config.session_breakdown_discovery_end_minute
                    ),
                    impulse_bars=int(
                        self.config.session_breakdown_discovery_impulse_bars
                    ),
                    impulse_atr_multiple=float(
                        self.config.session_breakdown_discovery_impulse_atr_multiple
                    ),
                    breakout_lookback_bars=int(
                        self.config.session_breakdown_discovery_breakout_lookback_bars
                    ),
                    armed_bars=int(
                        self.config.session_breakdown_discovery_armed_bars
                    ),
                    max_close_location=float(
                        self.config.session_breakdown_discovery_max_close_location
                    ),
                )
        self.micro_window = int(self.metadata["config"]["micro_window"])
        self.max_hold_bars = int(self.metadata["config"]["max_hold_bars"])
        self.market_features_dim = (
            int(self.bundle["micro_features"].shape[1]) * self.micro_window
            + int(self.bundle["indicator_features"].shape[1])
            + int(self.bundle["time_features"].shape[1])
        )
        micro_names = self.metadata.get("feature_names", {}).get("micro_features", [])
        indicator_names = self.metadata.get("feature_names", {}).get("indicator_features", [])
        bypass_names = self.metadata.get("feature_names", {}).get("bypass_features", [])
        self._micro_index = {str(name): idx for idx, name in enumerate(micro_names)}
        self._indicator_index = {str(name): idx for idx, name in enumerate(indicator_names)}
        self._bypass_index = {str(name): idx for idx, name in enumerate(bypass_names)}
        observation_schema_name = str(
            self.metadata.get("observation_schema", {}).get(
                "name",
                self.metadata.get("config", {}).get("market_observation_schema", "standard_v1"),
            )
        )
        if observation_schema_name == RAW_COMPACT_OBSERVATION_SCHEMA:
            if not bool(self.config.raw_account_zero_spread):
                raise ValueError(
                    "raw_compact_v1 is a RAW-only observation schema and requires "
                    "raw_account_zero_spread=True."
                )
            if "spread_to_stop" in self._micro_index or "spread_z60" in self._indicator_index:
                raise ValueError(
                    "raw_compact_v1 metadata still contains a spread observation channel."
                )
        raw_micro_replacements = RAW_MICRO_REPLACEMENT_FEATURES.intersection(
            self._micro_index
        )
        if raw_micro_replacements and not bool(self.config.raw_account_zero_spread):
            replacement_names = ", ".join(sorted(raw_micro_replacements))
            raise ValueError(
                f"{replacement_names} replaces the spread observation slot "
                "and is valid only with raw_account_zero_spread=True."
            )
        self._micro_to_stop_columns = tuple(
            idx for name, idx in self._micro_index.items() if str(name).endswith("_to_stop")
        )
        self._micro_to_target_columns = tuple(
            idx for name, idx in self._micro_index.items() if str(name).endswith("_to_target")
        )
        self._indicator_to_stop_columns = tuple(
            idx for name, idx in self._indicator_index.items() if str(name).endswith("_to_stop")
        )
        self._indicator_to_target_columns = tuple(
            idx for name, idx in self._indicator_index.items() if str(name).endswith("_to_target")
        )
        self._bypass_to_stop_columns = tuple(
            idx for name, idx in self._bypass_index.items() if str(name).endswith("_to_stop")
        )
        self._bypass_to_target_columns = tuple(
            idx for name, idx in self._bypass_index.items() if str(name).endswith("_to_target")
        )
        self._entry_label_index = {
            str(name): idx for idx, name in enumerate(self.metadata.get("labels", {}).get("entry_semantic", []))
        }
        self._management_label_index = {
            str(name): idx for idx, name in enumerate(self.metadata.get("labels", {}).get("management_semantic", []))
        }
        self.position_slots = int(self.config.position_slots)
        if self.position_slots < LEGACY_POSITION_SLOTS:
            raise ValueError(
                f"position_slots must be >= {LEGACY_POSITION_SLOTS}, got {self.position_slots}."
            )
        self.position_features_dim = (
            self.position_slots * PER_SLOT_FEATURE_DIM + GLOBAL_POSITION_FEATURE_DIM
        )
        self.position_legacy_features_dim = (
            LEGACY_POSITION_SLOTS * PER_SLOT_FEATURE_DIM + GLOBAL_POSITION_FEATURE_DIM
        )
        self.bypass_features_dim = int(self.bundle["bypass_features"].shape[1])
        self.oracle_fast_context_dim = int(self.bundle["oracle_context_fast"].shape[1])
        self.oracle_mid_context_dim = int(self.bundle["oracle_context_mid"].shape[1])
        self.oracle_slow_context_dim = int(self.bundle["oracle_context_slow"].shape[1])
        self.sft_late_giveback_runtime: SFTLateGivebackRuntime | None = None
        if bool(self.config.sft_late_giveback_enabled):
            self.sft_late_giveback_runtime = SFTLateGivebackRuntime(
                checkpoint_path=self.config.sft_late_giveback_checkpoint,
                device_name=self.config.sft_late_giveback_device,
                score_threshold=self.config.sft_late_giveback_score_threshold,
            )

        split_start, split_end = self.metadata["split_ranges"][self.config.split]
        self.split_start = int(split_start)
        self.split_end = int(split_end)
        self.decision_start = max(self.split_start + self.micro_window - 1, self.split_start)
        self.decision_end = max(self.decision_start + 1, self.split_end - self.max_hold_bars - 1)
        self.valid_mask = self.bundle["valid_mask"].astype(bool)
        self._management_only_episodes: list[dict[str, Any]] = []
        self._active_management_only_episode: dict[str, Any] | None = None
        self._management_only_enabled = bool(str(self.config.management_only_episodes_path).strip())
        self._management_teacher_labels: dict[tuple[int, int, int], dict[str, int]] = {}
        self._management_teacher_labels_enabled = bool(str(self.config.management_teacher_labels_path).strip())
        if self._management_teacher_labels_enabled:
            self._management_teacher_labels = self._load_management_teacher_labels()
        if self._management_only_enabled:
            self._management_only_episodes = self._load_management_only_episodes()
            min_entry = min(int(ep["m15_entry_index"]) for ep in self._management_only_episodes)
            max_exit = max(int(ep["m15_exit_index"]) for ep in self._management_only_episodes)
            self.split_start = max(0, min_entry - self.micro_window + 1)
            self.split_end = min(int(len(self.bundle["time"])), max_exit + 1)
            self.decision_start = min_entry
            self.decision_end = self.split_end
        if (
            self.config.build_entry_outcome_targets
            and not bool(self.config.regime_envelope_enabled)
            and not bool(self.config.session_breakdown_setup_enabled)
        ):
            self.entry_outcome_long, self.entry_outcome_short = self._build_entry_outcome_targets()
        else:
            n_rows = int(len(self.bundle["time"]))
            self.entry_outcome_long = np.ones(n_rows, dtype=np.int8)
            self.entry_outcome_short = np.ones(n_rows, dtype=np.int8)
            self.entry_outcome_long_ev = np.zeros(n_rows, dtype=np.float32)
            self.entry_outcome_short_ev = np.zeros(n_rows, dtype=np.float32)
        self._split_valid_mask = np.zeros(len(self.bundle["time"]), dtype=bool)
        self._split_valid_mask[self.split_start : self.split_end] = True
        self._split_valid_mask &= self.valid_mask
        # Regime references are frozen from the training split for train,
        # validation, test, and live inference. Per-split medians leak future
        # distribution information and make the same rule mean different
        # things across environments.
        self._median_bandwidth_20 = self._split_indicator_median("bollinger_bandwidth_20")
        self._median_realized_vol_60_to_stop = self._split_indicator_median("realized_vol_60_to_stop")
        self._refresh_market_derived_arrays()
        self.logger = JsonlLogger(self.config)

        self.current_index = self.decision_start
        self.episode_steps = 0
        self.episode_id = 0
        self.prev_episode_start = True
        self.performance = self._new_tracker()
        self.global_performance = self._new_tracker()
        self.positions = [
            PositionSlot(slot_id=index + 1, lot_size=self.config.lot_size)
            for index in range(self.position_slots)
        ]
        self._session_breakdown_reentry_state = SessionBreakdownReentryState()
        self._session_breakdown_discovery_state = SessionBreakdownDiscoveryState()
        self.last_step_events: dict[str, Any] = {
            "entries": [],
            "closes": [],
            "close_deferrals": [],
            "invalid_reasons": [],
            "reward_breakdown": None,
            "current_index": self.current_index,
        }
        self._episode_perf_cache: dict[str, Any] | None = None
        self._global_perf_cache: dict[str, Any] | None = None
        self._decision_cache_index: int | None = None
        self._decision_cache_long_signal: dict[str, Any] | None = None
        self._decision_cache_short_signal: dict[str, Any] | None = None
        self._decision_cache_management_guidance: dict[str, Any] | None = None
        self._decision_cache_supervision: dict[str, Any] | None = None
        self.metric_checkpoints = sorted({int(step) for step in self.config.metric_checkpoint_steps if int(step) > 0})
        self._next_metric_checkpoint_index = 0

        self._candidate_reset_indices = self._build_reset_candidates()
        self._next_sequential_candidate = 0
        self.logger.log(
            "run_start",
            {
                "config": asdict(self.config),
                "bundle_preloaded": self.config.preload_bundle_in_memory,
                "split_start": self.split_start,
                "split_end": self.split_end,
                "decision_start": self.decision_start,
                "decision_end": self.decision_end,
                "market_features_dim": self.market_features_dim,
                "position_features_dim": self.position_features_dim,
                "bypass_features_dim": self.bypass_features_dim,
                "metric_checkpoints": self.metric_checkpoints,
                "reset_candidate_count": len(self._candidate_reset_indices),
                "entry_outcome_labels": ENTRY_OUTCOME_LABELS,
                "entry_outcome_horizon_bars": int(self.config.entry_outcome_horizon_bars),
                "entry_outcome_target_mode": str(self.config.entry_outcome_target_mode),
                "entry_outcome_neutral_ev_band_points": float(self.config.entry_outcome_neutral_ev_band_points),
                "sft_late_giveback": (
                    self.sft_late_giveback_runtime.status
                    if self.sft_late_giveback_runtime is not None
                    else {"enabled": False, "ready": False}
                ),
            },
        )

    def close(self) -> None:
        if hasattr(self.bundle, "close"):
            try:
                self.bundle.close()
            except Exception:
                pass
        self.logger.close()

    @staticmethod
    def _load_bundle(path: str, *, preload: bool) -> dict[str, np.ndarray] | np.lib.npyio.NpzFile:
        loaded = np.load(path)
        if not preload:
            return loaded
        try:
            return {name: loaded[name] for name in loaded.files}
        finally:
            loaded.close()

    def _build_entry_outcome_targets(self) -> tuple[np.ndarray, np.ndarray]:
        """Classify hypothetical entries as [bad, neutral, good].

        The target is execution-quality, not direction: it asks whether a
        position opened on this bar would have reached useful MFE before being
        stopped/noised out under the same SL/TP scale as the environment.
        """
        high = np.asarray(self.bundle["high"], dtype=np.float32)
        low = np.asarray(self.bundle["low"], dtype=np.float32)
        entry = np.asarray(self.bundle["open"], dtype=np.float32)
        close = np.asarray(self.bundle["close"], dtype=np.float32)
        segment_id = np.asarray(self.bundle["segment_id"], dtype=np.int32)
        valid_mask = np.asarray(self.bundle["valid_mask"], dtype=bool)
        n = int(entry.shape[0])
        horizon = int(max(min(self.config.entry_outcome_horizon_bars, n - 1), 1))
        stop_points = float(self.config.stop_points)
        target_points = float(self.config.target_points)
        point_size = float(self.config.point_size)
        stop_price = stop_points * point_size
        target_price = target_points * point_size

        first_long_tp = np.full(n, -1, dtype=np.int32)
        first_long_sl = np.full(n, -1, dtype=np.int32)
        first_short_tp = np.full(n, -1, dtype=np.int32)
        first_short_sl = np.full(n, -1, dtype=np.int32)
        long_mfe = np.zeros(n, dtype=np.float32)
        long_mae = np.zeros(n, dtype=np.float32)
        short_mfe = np.zeros(n, dtype=np.float32)
        short_mae = np.zeros(n, dtype=np.float32)
        terminal_close = np.full(n, np.nan, dtype=np.float32)
        terminal_dt = np.zeros(n, dtype=np.int32)

        for offset in range(1, horizon + 1):
            end = n - offset
            if end <= 0:
                break
            future_high = high[offset:]
            future_low = low[offset:]
            # Decisions at bar i are executed at open[i + 1]. Offset 1 is the
            # execution bar itself; later offsets continue the same trade.
            base_entry = entry[1 : end + 1]
            same_segment = segment_id[:end] == segment_id[offset:]
            execution_valid = valid_mask[1 : end + 1]
            valid_path = valid_mask[:end] & execution_valid & valid_mask[offset:] & same_segment

            long_fav = (future_high - base_entry) / point_size
            long_adv = (base_entry - future_low) / point_size
            short_fav = (base_entry - future_low) / point_size
            short_adv = (future_high - base_entry) / point_size

            np.maximum(long_mfe[:end], np.where(valid_path, long_fav, 0.0), out=long_mfe[:end])
            np.maximum(long_mae[:end], np.where(valid_path, long_adv, 0.0), out=long_mae[:end])
            np.maximum(short_mfe[:end], np.where(valid_path, short_fav, 0.0), out=short_mfe[:end])
            np.maximum(short_mae[:end], np.where(valid_path, short_adv, 0.0), out=short_mae[:end])

            terminal_close[:end] = np.where(valid_path, close[offset:], terminal_close[:end])
            terminal_dt[:end] = np.where(valid_path, offset, terminal_dt[:end])

            if offset <= int(self.config.barrier_grace_bars):
                continue

            long_tp_hit = valid_path & (first_long_tp[:end] < 0) & (future_high >= base_entry + target_price)
            long_sl_hit = valid_path & (first_long_sl[:end] < 0) & (future_low <= base_entry - stop_price)
            short_tp_hit = valid_path & (first_short_tp[:end] < 0) & (future_low <= base_entry - target_price)
            short_sl_hit = valid_path & (first_short_sl[:end] < 0) & (future_high >= base_entry + stop_price)

            view = first_long_tp[:end]
            view[long_tp_hit] = offset
            view = first_long_sl[:end]
            view[long_sl_hit] = offset
            view = first_short_tp[:end]
            view[short_tp_hit] = offset
            view = first_short_sl[:end]
            view[short_sl_hit] = offset

        def classify_legacy(first_tp: np.ndarray, first_sl: np.ndarray, mfe: np.ndarray, mae: np.ndarray) -> np.ndarray:
            target = np.full(n, 1, dtype=np.int8)
            tp_before_sl = (first_tp >= 0) & ((first_sl < 0) | (first_tp < first_sl))
            sl_before_tp = (first_sl >= 0) & ((first_tp < 0) | (first_sl <= first_tp))
            useful_mfe = mfe >= (float(self.config.entry_outcome_good_mfe_to_target) * target_points)
            tolerable_mae = mae <= (float(self.config.entry_outcome_good_max_mae_to_stop) * stop_points)
            weak_mfe = mfe <= (float(self.config.entry_outcome_bad_max_mfe_to_target) * target_points)
            heavy_mae = mae >= (float(self.config.entry_outcome_bad_min_mae_to_stop) * stop_points)
            good = tp_before_sl | (useful_mfe & tolerable_mae)
            bad = (sl_before_tp & weak_mfe) | (heavy_mae & weak_mfe)
            target[bad] = 0
            target[good] = 2
            invalid_tail = np.arange(n) >= (n - horizon)
            target[invalid_tail] = 1
            target[-1] = 1
            target[~valid_mask] = 1
            target[terminal_dt <= 0] = 1
            return target

        def classify_path_ev(
            first_tp: np.ndarray,
            first_sl: np.ndarray,
            mfe: np.ndarray,
            mae: np.ndarray,
            terminal_ev: np.ndarray,
        ) -> np.ndarray:
            target = np.full(n, 1, dtype=np.int8)
            # Same-bar TP/SL ambiguity is assigned to TP after the grace window,
            # matching the offline diagnostic that separated actual PnL.
            tp_before_sl = (first_tp >= 0) & ((first_sl < 0) | (first_tp <= first_sl))
            sl_before_tp = (first_sl >= 0) & ((first_tp < 0) | (first_sl < first_tp))
            useful_mfe = mfe >= (float(self.config.entry_outcome_good_mfe_to_target) * target_points)
            tolerable_mae = mae <= (float(self.config.entry_outcome_good_max_mae_to_stop) * stop_points)
            weak_mfe = mfe <= (float(self.config.entry_outcome_bad_max_mfe_to_target) * target_points)
            heavy_mae = mae >= (float(self.config.entry_outcome_bad_min_mae_to_stop) * stop_points)
            good = tp_before_sl | ((terminal_ev > 0.0) & useful_mfe & tolerable_mae)
            bad = sl_before_tp | ((terminal_ev < 0.0) & weak_mfe & heavy_mae)
            target[bad] = 0
            target[good] = 2
            invalid_tail = np.arange(n) >= (n - horizon)
            target[invalid_tail] = 1
            target[-1] = 1
            target[~valid_mask] = 1
            target[terminal_dt <= 0] = 1
            return target

        def classify_first_hit_ev(terminal_ev: np.ndarray) -> np.ndarray:
            target = np.full(n, 1, dtype=np.int8)
            neutral_band = max(float(self.config.entry_outcome_neutral_ev_band_points), 0.0)
            target[terminal_ev < -neutral_band] = 0
            target[terminal_ev > neutral_band] = 2
            invalid_tail = np.arange(n) >= (n - horizon)
            target[invalid_tail] = 1
            target[-1] = 1
            target[~valid_mask] = 1
            target[terminal_dt <= 0] = 1
            target[~np.isfinite(terminal_ev)] = 1
            return target

        mode = str(self.config.entry_outcome_target_mode).lower()
        if mode in {"legacy", "mfe_mae", "mfe_mae_v1"}:
            return (
                classify_legacy(first_long_tp, first_long_sl, long_mfe, long_mae),
                classify_legacy(first_short_tp, first_short_sl, short_mfe, short_mae),
            )
        first_hit_modes = {"first_hit_ev", "resolution_matched_path_ev", "realized_multi_horizon"}
        if mode not in {"path_ev", "path_ev_v1", "offline_ev"} | first_hit_modes:
            raise ValueError(f"Unsupported entry_outcome_target_mode={self.config.entry_outcome_target_mode!r}")

        execution_entry = np.full(n, np.nan, dtype=np.float32)
        execution_entry[:-1] = entry[1:]
        long_terminal_ev = (terminal_close - execution_entry) / point_size
        short_terminal_ev = (execution_entry - terminal_close) / point_size
        long_ev = np.where(
            (first_long_tp >= 0) & ((first_long_sl < 0) | (first_long_tp <= first_long_sl)),
            target_points,
            np.where(
                (first_long_sl >= 0) & ((first_long_tp < 0) | (first_long_sl < first_long_tp)),
                -stop_points,
                long_terminal_ev,
            ),
        )
        short_ev = np.where(
            (first_short_tp >= 0) & ((first_short_sl < 0) | (first_short_tp <= first_short_sl)),
            target_points,
            np.where(
                (first_short_sl >= 0) & ((first_short_tp < 0) | (first_short_sl < first_short_tp)),
                -stop_points,
                short_terminal_ev,
            ),
        )
        long_exec_terminal_ev = (terminal_close - execution_entry) / point_size
        short_exec_terminal_ev = (execution_entry - terminal_close) / point_size
        # Run79 target: follow the same first-hit priority as the executable env.
        # If TP and SL are both inside one bar, the env treats it as stop-first.
        long_tp_first = (first_long_tp >= 0) & ((first_long_sl < 0) | (first_long_tp < first_long_sl))
        long_sl_first = (first_long_sl >= 0) & ((first_long_tp < 0) | (first_long_sl <= first_long_tp))
        short_tp_first = (first_short_tp >= 0) & ((first_short_sl < 0) | (first_short_tp < first_short_sl))
        short_sl_first = (first_short_sl >= 0) & ((first_short_tp < 0) | (first_short_sl <= first_short_tp))
        long_first_hit_ev = np.where(
            long_tp_first,
            target_points,
            np.where(long_sl_first, -stop_points, long_exec_terminal_ev),
        )
        short_first_hit_ev = np.where(
            short_tp_first,
            target_points,
            np.where(short_sl_first, -stop_points, short_exec_terminal_ev),
        )
        if mode in first_hit_modes:
            self.entry_outcome_long_ev = long_first_hit_ev.astype(np.float32)
            self.entry_outcome_short_ev = short_first_hit_ev.astype(np.float32)
            return (
                classify_first_hit_ev(long_first_hit_ev),
                classify_first_hit_ev(short_first_hit_ev),
            )

        self.entry_outcome_long_ev = long_ev.astype(np.float32)
        self.entry_outcome_short_ev = short_ev.astype(np.float32)
        return (
            classify_path_ev(first_long_tp, first_long_sl, long_mfe, long_mae, long_ev),
            classify_path_ev(first_short_tp, first_short_sl, short_mfe, short_mae, short_ev),
        )

    def reset(self, *, start_index: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        self.episode_id += 1
        self.episode_steps = 0
        self.prev_episode_start = True
        self.performance = self._new_tracker()
        self._invalidate_performance_cache()
        self._next_metric_checkpoint_index = 0
        self.positions = [
            PositionSlot(slot_id=index + 1, lot_size=self.config.lot_size)
            for index in range(self.position_slots)
        ]
        self._session_breakdown_reentry_state = SessionBreakdownReentryState()
        self._session_breakdown_discovery_state = SessionBreakdownDiscoveryState()
        self.last_step_events = {
            "entries": [],
            "closes": [],
            "close_deferrals": [],
            "invalid_reasons": [],
            "reward_breakdown": None,
            "current_index": self.current_index,
        }
        self.global_performance.unrealized_pnl_usd = 0.0
        self.global_performance.current_drawdown_usd = max(
            self.global_performance.peak_equity_usd
            - (self.global_performance.initial_equity_usd + self.global_performance.realized_pnl_usd),
            0.0,
        )
        self.global_performance.max_drawdown_usd = max(
            self.global_performance.max_drawdown_usd,
            self.global_performance.current_drawdown_usd,
        )
        self.current_index = self._choose_start_index(start_index)
        self._invalidate_decision_cache()
        teacher_entry_event = None
        if self._management_only_enabled:
            teacher_entry_event = self._open_management_only_episode_slot()

        episode_perf, global_perf = self._performance_snapshots()
        observation = self._build_observation()
        info = self._build_info(observation, episode_start=True)
        if teacher_entry_event is not None and self.config.log_trade_events:
            self.logger.log("trade_open", {"episode_id": self.episode_id, "step": self.episode_steps, **teacher_entry_event})
        self.logger.log(
            "episode_start",
            {
                "episode_id": self.episode_id,
                "split": self.config.split,
                "start_index": self.current_index,
                "time": int(self.bundle["time"][self.current_index]),
                "time_real": int(self.bundle["time_real"][self.current_index]),
                "segment_id": int(self.bundle["segment_id"][self.current_index]),
                "performance": episode_perf,
                "global_performance": global_perf,
                "management_only_episode": self._active_management_only_episode if self._management_only_enabled else None,
                "teacher_entry": teacher_entry_event,
                "observation": observation if self.config.log_observation_vectors else None,
                "action_masks": observation["action_masks"] if self.config.log_action_masks else None,
            },
        )
        return observation, info

    def step(
        self,
        action: Mapping[str, int],
        *,
        policy_trace: Mapping[str, Any] | None = None,
        observation: dict[str, Any] | None = None,
        minimal_info: bool = False,
        decision_context: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any] | None, float, bool, bool, dict[str, Any]]:
        prof = self._profile_accum
        if self.current_index + 1 >= self.split_end:
            raise RuntimeError("Cannot step beyond the configured split.")

        current_idx = self.current_index
        next_idx = current_idx + 1
        if observation is None or int(observation.get("index", -1)) != current_idx:
            observation = self._build_observation()
        next_episode_steps = self.episode_steps + 1
        terminated = next_idx >= self.decision_end
        timeout_reached = next_episode_steps >= self.config.episode_max_steps
        truncated = timeout_reached and not bool(self.config.defer_episode_truncation_until_flat)
        done = terminated or truncated
        should_log_step_summary = self.config.log_step_summary and (
            done or next_episode_steps % max(self.config.log_step_summary_every, 1) == 0
        )
        step_before = self._step_context(current_idx) if should_log_step_summary else None
        invalid_reasons: list[str] = []
        closes: list[dict[str, Any]] = []
        close_deferrals: list[dict[str, Any]] = []
        entries: list[dict[str, Any]] = []
        current_price = float(self.bundle["close"][current_idx])

        prev_unrealized = self._total_unrealized_pnl(current_price)
        prev_drawdown = self.performance.current_drawdown_usd
        execution_price = self._execution_open_price(next_idx)
        due_deferred_closes = self._close_due_deferred_manual_closes(
            next_idx=next_idx,
            execution_price=execution_price,
        )
        closes.extend(due_deferred_closes)
        due_deferred_slot_ids = {
            int(event["slot_id"]) for event in due_deferred_closes
        }

        management_action = int(action.get("management_operational", 0))
        management_semantic_provided = "management_semantic" in action
        management_semantic = int(
            action.get("management_semantic", len(self.metadata["labels"]["management_semantic"]) - 1)
        )
        no_exit = len(self.metadata["labels"]["management_semantic"]) - 1
        if management_action in due_deferred_slot_ids:
            # The action was sampled from the observation immediately before
            # the deterministic due close. Do not turn that stale slot intent
            # into an invalid action after the overlay has closed it.
            pass
        elif 1 <= management_action <= len(self.positions):
            slot = self.positions[management_action - 1]
            forced_max_hold = self._forced_max_hold_due(
                slot,
                current_idx,
                enforce=bool(self.config.enforce_max_hold_exit),
            )
            if not management_semantic_provided:
                management_semantic = self._management_semantic_index("take_profit")
            elif bool(self.config.free_management_closes) and management_semantic == no_exit:
                management_semantic = self._management_semantic_index("take_profit")
            if forced_max_hold:
                management_semantic = self._management_semantic_index("time_decay")
            if not slot.is_open:
                invalid_reasons.append(f"management_close_empty_slot_{management_action}")
            elif self._manual_close_locked(slot) and not forced_max_hold:
                invalid_reasons.append(
                    "manual_close_before_min_hold_"
                    f"{int(max(self._effective_min_manual_close_bars(), 0))}"
                )
            elif management_semantic == no_exit and not bool(self.config.free_management_closes):
                invalid_reasons.append(f"management_close_without_exit_intent_{management_action}")
            elif self._deferred_manual_close_active(slot):
                # Masks normally make this unreachable. Keep the runtime
                # defensive for externally supplied actions.
                invalid_reasons.append(f"management_close_already_deferred_{management_action}")
            else:
                semantic_target = self._effective_management_target(slot, current_idx, current_price)
                if forced_max_hold:
                    semantic_target = self._management_semantic_index("time_decay")
                elif bool(self.config.free_management_closes) and semantic_target == no_exit:
                    semantic_target = management_semantic
                if not forced_max_hold and self._manual_close_deferral_bars() > 0:
                    close_deferrals.append(
                        self._arm_deferred_manual_close(
                            slot,
                            request_index=current_idx,
                            semantic_action=management_semantic,
                            semantic_target=semantic_target,
                        )
                    )
                else:
                    closes.append(
                        self._close_slot(
                            slot,
                            execution_price,
                            next_idx,
                            reason="max_hold" if forced_max_hold else "manual_close",
                            semantic_action=management_semantic,
                            semantic_target=semantic_target,
                            was_auto_exit=forced_max_hold,
                        )
                    )

        entry_action = int(action.get("entry_operational", 1))
        entry_semantic = int(action.get("entry_semantic", len(self.metadata["labels"]["entry_semantic"]) - 1))
        action_masks = observation.get("action_masks", {}) if isinstance(observation, Mapping) else {}
        entry_action_mask = np.asarray(
            action_masks.get("entry_operational", [False, True, False]),
            dtype=bool,
        )
        missed_entry_opportunities = int(
            entry_action == 1
            and entry_action_mask.shape[0] >= 3
            and bool(entry_action_mask[0] or entry_action_mask[2])
        )
        entry_attempt_events: list[dict[str, Any]] = []
        teacher_signal = (
            self._entry_signal_for_side(-1, int(current_idx))
            if bool(self.config.session_breakdown_setup_enabled)
            else {}
        )
        teacher_setup = str(teacher_signal.get("teacher_setup") or "")
        teacher_tier = str(teacher_signal.get("teacher_tier") or "")
        teacher_opportunity = bool(
            teacher_setup and teacher_signal.get("actionable", False)
        )
        discovery_opportunity = bool(
            teacher_signal.get("discovery", False)
            and teacher_signal.get("entry_allowed", False)
            and entry_action_mask.shape[0] >= 1
            and bool(entry_action_mask[0])
        )
        if entry_action in (0, 2):
            side = -1 if entry_action == 0 else 1
            eligible_slot = self._first_eligible_slot(
                side=side,
                index=current_idx,
            )
            if eligible_slot is None:
                invalid_reasons.append("entry_without_free_slot")
            else:
                if not self._entry_side_allowed_by_filter(side) or (
                    self.config.hard_mask_inactive_entries
                    and not self._entry_side_is_allowed_by_signal(side, current_idx)
                ):
                    invalid_reasons.append(f"entry_side_without_edge_{'short' if side < 0 else 'long'}")
                    blocked_signal = self._entry_signal_for_side(side, current_idx)
                    blocked_target_label = self.metadata["labels"]["entry_semantic"][
                        int(blocked_signal["semantic_target"])
                    ]
                    disabled_for_side = (
                        self.config.entry_long_disabled_semantics
                        if side > 0
                        else self.config.entry_short_disabled_semantics
                    )
                    is_disabled_combo = blocked_target_label in disabled_for_side
                    blocked_reason = str(
                        blocked_signal.get("blocked_reason")
                        or ("semantic_disabled" if is_disabled_combo else "mask_inactive")
                    )
                    outcome_target = (
                        int(self.entry_outcome_long[current_idx])
                        if side > 0
                        else int(self.entry_outcome_short[current_idx])
                    )
                    entry_attempt_events.append(
                        {
                            "side": int(side),
                            "side_label": "long" if side > 0 else "short",
                            "attempted_action": int(entry_action),
                            "blocked_reason": blocked_reason,
                            "semantic_target": int(blocked_signal["semantic_target"]),
                            "semantic_target_label": blocked_target_label,
                            "quality_score": float(blocked_signal["quality_score"]),
                            "required_floor": float(blocked_signal["required_floor"]),
                            "actionable": bool(blocked_signal["actionable"]),
                            "entry_allowed": bool(
                                blocked_signal.get(
                                    "entry_allowed",
                                    blocked_signal["actionable"],
                                )
                            ),
                            "entry_outcome_target": outcome_target,
                            "entry_outcome_target_label": ENTRY_OUTCOME_LABELS[outcome_target],
                            "bar_index": int(current_idx),
                        }
                    )
                else:
                    entry_target = self._entry_target_for_side(side, current_idx)
                    quality_score = self._entry_quality_for_side(side, current_idx)
                    is_hedge = any(
                        pos.is_open and pos.side != side for pos in self.positions if pos.slot_id != eligible_slot.slot_id
                    )
                    hedge_helpful = is_hedge and self._total_unrealized_pnl(execution_price) < 0.0 and quality_score > 0.0
                    entries.append(
                        self._open_slot(
                            eligible_slot,
                            side=side,
                            price=execution_price,
                            bar_index=next_idx,
                            semantic_action=entry_semantic,
                            semantic_target=entry_target,
                            quality_score=quality_score,
                            is_hedge=is_hedge,
                            hedge_helpful=hedge_helpful,
                        )
                    )
        elif entry_action != 1:
            invalid_reasons.append(f"invalid_entry_action_{entry_action}")

        if teacher_opportunity:
            accepted_teacher = any(
                str(event.get("teacher_setup") or "") == teacher_setup
                for event in entries
            )
            for tracker in (self.performance, self.global_performance):
                tracker.teacher_opportunity_count += 1
                if accepted_teacher:
                    tracker.teacher_accept_count += 1
                else:
                    tracker.teacher_skip_count += 1
                if teacher_tier == "post_exit_reentry":
                    tracker.teacher_reentry_opportunity_count += 1
                    if accepted_teacher:
                        tracker.teacher_reentry_accept_count += 1
                    else:
                        tracker.teacher_reentry_skip_count += 1
                else:
                    tracker.teacher_initial_opportunity_count += 1
                    if accepted_teacher:
                        tracker.teacher_initial_accept_count += 1
                    else:
                        tracker.teacher_initial_skip_count += 1

        if discovery_opportunity:
            accepted_discovery = any(
                str(event.get("envelope_regime") or "")
                == "session_short_discovery"
                for event in entries
            )
            for tracker in (self.performance, self.global_performance):
                tracker.discovery_opportunity_count += 1
                if accepted_discovery:
                    tracker.discovery_accept_count += 1
                else:
                    tracker.discovery_skip_count += 1

        if entries and decision_context:
            context_payload = self._serialize_decision_context(decision_context)
            for entry_event in entries:
                entry_event["decision_context"] = context_payload
                slot_id = int(entry_event.get("slot_id", 0) or 0)
                if 1 <= slot_id <= len(self.positions):
                    oracle_payload = context_payload.get("oracle")
                    if isinstance(oracle_payload, Mapping):
                        self.positions[slot_id - 1].entry_oracle_directional_label = str(
                            oracle_payload.get("directional_label") or "neutral"
                        )

        if invalid_reasons:
            self.performance.invalid_action_count += len(invalid_reasons)
            self.global_performance.invalid_action_count += len(invalid_reasons)
            self._invalidate_performance_cache()

        if prof is not None:
            t_apply = time.perf_counter_ns()
        closes.extend(self._apply_bar_to_open_positions(next_idx))
        if self._management_only_enabled:
            closes.extend(self._management_only_horizon_closes(next_idx))
            if self._management_only_episode_resolved(next_idx):
                terminated = True
                truncated = False
                done = True
        elif timeout_reached and bool(self.config.defer_episode_truncation_until_flat):
            truncated = not any(slot.is_open for slot in self.positions)
            done = terminated or truncated
        self.performance.advance_timers()
        self.global_performance.advance_timers()
        self._invalidate_performance_cache()
        for slot in self.positions:
            if slot.cooldown_remaining > 0:
                slot.cooldown_remaining -= 1

        current_close = float(self.bundle["close"][next_idx])
        unrealized_pnl = self._total_unrealized_pnl(current_close)
        self.performance.unrealized_pnl_usd = unrealized_pnl
        self.global_performance.unrealized_pnl_usd = unrealized_pnl
        self._update_drawdown(self.performance)
        self._update_drawdown(self.global_performance)
        self._invalidate_performance_cache()
        if prof is not None:
            prof["env.apply_bar"] = (
                prof.get("env.apply_bar", 0) + (time.perf_counter_ns() - t_apply)
            )

        reward_context = RewardContext(
            realized_pnl_usd=sum(event["pnl_usd"] for event in closes),
            delta_unrealized_usd=self.performance.unrealized_pnl_usd - prev_unrealized,
            previous_drawdown_usd=prev_drawdown,
            current_drawdown_usd=self.performance.current_drawdown_usd,
            entry_execution_cost_usd=sum(
                float(event.get("reward_advanced_execution_cost_usd", 0.0))
                for event in entries
            ),
            realized_execution_cost_usd=sum(
                float(event.get("execution_cost_usd", 0.0))
                for event in closes
                if bool(event.get("reward_entry_cost_was_advanced", False))
            ),
            drawdown_scale_multiplier=self._drawdown_scale_multiplier(closes),
            invalid_action_count=len(invalid_reasons),
            missed_entry_opportunities=missed_entry_opportunities,
            entries=tuple(
                EntryFeedback(
                    slot_id=event["slot_id"],
                    side=event["side"],
                    quality_score=event["quality_score"],
                    semantic_match=event["semantic_match"],
                    semantic_target_is_no_edge=bool(event["semantic_target_label"] == "no_edge"),
                    is_hedge=event["is_hedge"],
                    hedge_helpful=event["hedge_helpful"],
                    semantic_reward_enabled=not bool(self.config.ignore_semantic_reward_signals),
                )
                for event in entries
            ),
            closes=tuple(
                CloseFeedback(
                    slot_id=event["slot_id"],
                    pnl_usd=event["pnl_usd"],
                    pnl_points=event["pnl_points"],
                    hold_bars=event["hold_bars"],
                    semantic_match=event["semantic_match"],
                    semantic_mismatch=event["semantic_mismatch"],
                    was_auto_exit=event["was_auto_exit"],
                    exit_reason=event["reason"],
                    close_signal_expected=bool(event.get("close_signal_expected", True)),
                    mfe_points=event["mfe_points"],
                    mae_points=event["mae_points"],
                    target_points=event["target_points"],
                    stop_points=event["stop_points"],
                    side=event["side"],
                    semantic_reward_enabled=not bool(self.config.ignore_semantic_reward_signals),
                )
                for event in closes
            ),
        )
        if prof is not None:
            t_reward = time.perf_counter_ns()
        reward_breakdown = self.reward_system.compute(reward_context)
        reward_breakdown = self._apply_management_teacher_delta_reward(reward_breakdown, closes)
        if prof is not None:
            prof["env.reward"] = (
                prof.get("env.reward", 0) + (time.perf_counter_ns() - t_reward)
            )
        self.last_step_events = {
            "entries": [dict(event) for event in entries],
            "closes": [dict(event) for event in closes],
            "close_deferrals": [dict(event) for event in close_deferrals],
            "invalid_reasons": list(invalid_reasons),
            "reward_breakdown": reward_breakdown.to_dict(),
            "current_index": next_idx,
            "teacher_opportunity": teacher_opportunity,
            "teacher_setup": teacher_setup or None,
            "teacher_tier": teacher_tier or None,
            "discovery_opportunity": discovery_opportunity,
        }

        self.current_index = next_idx
        self.episode_steps = next_episode_steps
        self._invalidate_decision_cache()

        if prof is not None:
            t_next_obs = time.perf_counter_ns()
        next_observation = None if done else self._build_observation()
        if prof is not None:
            prof["env.next_obs"] = (
                prof.get("env.next_obs", 0) + (time.perf_counter_ns() - t_next_obs)
            )
            t_info = time.perf_counter_ns()
        metric_events = self._collect_metric_events(done=done)
        info = self._build_info(
            next_observation,
            episode_start=False,
            metric_events=metric_events,
            minimal=minimal_info,
        )
        step_after = self._step_context(next_idx) if should_log_step_summary else None
        if prof is not None:
            prof["env.build_info"] = (
                prof.get("env.build_info", 0) + (time.perf_counter_ns() - t_info)
            )
            t_log = time.perf_counter_ns()
        self._log_step(
            current_idx=current_idx,
            next_idx=next_idx,
            observation=observation,
            action=action,
            policy_trace=policy_trace,
            invalid_reasons=invalid_reasons,
            entries=entries,
            closes=closes,
            close_deferrals=close_deferrals,
            reward_breakdown=reward_breakdown,
            step_before=step_before,
            step_after=step_after,
            done=done,
            terminated=terminated,
            truncated=truncated,
            entry_attempt_events=entry_attempt_events,
        )
        if prof is not None:
            prof["env.log_step"] = (
                prof.get("env.log_step", 0) + (time.perf_counter_ns() - t_log)
            )
        if done:
            episode_perf, global_perf = self._performance_snapshots()
            self.logger.log(
                "episode_end",
                {
                    "episode_id": self.episode_id,
                    "split": self.config.split,
                    "steps": self.episode_steps,
                    "last_index": self.current_index,
                    "time_real": int(self.bundle["time_real"][self.current_index]),
                    "performance": episode_perf,
                    "global_performance": global_perf,
                },
            )
            self.logger.flush()
        return next_observation, float(reward_breakdown.total), terminated, truncated, info

    def _apply_management_teacher_delta_reward(
        self,
        reward_breakdown: RewardBreakdown,
        closes: list[dict[str, Any]],
    ) -> RewardBreakdown:
        if not bool(self.config.management_teacher_delta_reward_enabled):
            return reward_breakdown
        delta_term = sum(
            float((event.get("management_teacher_delta") or {}).get("reward", 0.0))
            for event in closes
            if isinstance(event.get("management_teacher_delta"), Mapping)
        )
        if abs(delta_term) <= 1e-12:
            return reward_breakdown
        return RewardBreakdown(
            realized_pnl_term=reward_breakdown.realized_pnl_term,
            floating_quality_term=reward_breakdown.floating_quality_term,
            equity_delta_term=reward_breakdown.equity_delta_term,
            teacher_delta_term=float(reward_breakdown.teacher_delta_term + delta_term),
            close_quality_term=reward_breakdown.close_quality_term,
            reentry_quality_term=reward_breakdown.reentry_quality_term,
            hedge_quality_term=reward_breakdown.hedge_quality_term,
            activity_term=reward_breakdown.activity_term,
            drawdown_penalty=reward_breakdown.drawdown_penalty,
            churn_penalty=reward_breakdown.churn_penalty,
            invalid_action_penalty=reward_breakdown.invalid_action_penalty,
            total=float(reward_breakdown.total + delta_term),
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "current_index": self.current_index,
            "episode_steps": self.episode_steps,
            "episode_id": self.episode_id,
            "prev_episode_start": self.prev_episode_start,
            "performance": asdict(self.performance),
            "global_performance": asdict(self.global_performance),
            "positions": [asdict(slot) for slot in self.positions],
            "rng_state": self.rng.getstate(),
            "next_sequential_candidate": self._next_sequential_candidate,
            "next_metric_checkpoint_index": self._next_metric_checkpoint_index,
            "active_management_only_episode": self._active_management_only_episode,
            "session_breakdown_reentry_state": asdict(
                self._session_breakdown_reentry_state
            ),
            "session_breakdown_discovery_state": asdict(
                self._session_breakdown_discovery_state
            ),
        }

    def restore(self, snapshot: Mapping[str, Any], *, fallback_index: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        self.current_index = int(snapshot.get("current_index", fallback_index or self.decision_start))
        self.current_index = min(max(self.current_index, self.decision_start), self.decision_end - 1)
        self.episode_steps = int(snapshot.get("episode_steps", 0))
        self.episode_id = int(snapshot.get("episode_id", self.episode_id))
        self.prev_episode_start = bool(snapshot.get("prev_episode_start", False))
        performance_data = snapshot.get("performance")
        if performance_data:
            self.performance = PerformanceTracker(**performance_data)
        else:
            self.performance = self._new_tracker()
        global_performance_data = snapshot.get("global_performance")
        if global_performance_data:
            self.global_performance = PerformanceTracker(**global_performance_data)
        else:
            self.global_performance = self._new_tracker()
        self._invalidate_performance_cache()

        positions_data = snapshot.get("positions", [])
        restored_positions: list[PositionSlot] = []
        for slot_id, data in enumerate(positions_data, start=1):
            restored_positions.append(PositionSlot(**data))
        while len(restored_positions) < self.position_slots:
            restored_positions.append(PositionSlot(slot_id=len(restored_positions) + 1, lot_size=self.config.lot_size))
        self.positions = restored_positions[: self.position_slots]

        rng_state = snapshot.get("rng_state")
        if rng_state is not None:
            try:
                self.rng.setstate(rng_state)
            except Exception:
                pass
        self._next_sequential_candidate = int(snapshot.get("next_sequential_candidate", 0))
        self._next_metric_checkpoint_index = int(snapshot.get("next_metric_checkpoint_index", 0))
        active_management_episode = snapshot.get("active_management_only_episode")
        self._active_management_only_episode = (
            dict(active_management_episode)
            if self._management_only_enabled and isinstance(active_management_episode, Mapping)
            else None
        )
        self._session_breakdown_reentry_state = (
            SessionBreakdownReentryState.from_mapping(
                snapshot.get("session_breakdown_reentry_state")
            )
            if bool(getattr(self.config, "session_breakdown_reentry_enabled", False))
            else SessionBreakdownReentryState()
        )
        self._session_breakdown_discovery_state = (
            SessionBreakdownDiscoveryState.from_mapping(
                snapshot.get("session_breakdown_discovery_state")
            )
            if bool(getattr(self.config, "session_breakdown_discovery_enabled", False))
            else SessionBreakdownDiscoveryState()
        )
        if self._management_only_enabled and self._active_management_only_episode is None:
            self._active_management_only_episode = self._find_management_only_episode_for_index(self.current_index)
        observation = self._build_observation()
        info = self._build_info(observation, episode_start=self.prev_episode_start)
        episode_perf, global_perf = self._performance_snapshots()
        self.logger.log(
            "episode_restore",
            {
                "episode_id": self.episode_id,
                "current_index": self.current_index,
                "time_real": int(self.bundle["time_real"][self.current_index]),
                "performance": episode_perf,
                "global_performance": global_perf,
            },
        )
        return observation, info

    def progress_snapshot(self) -> dict[str, Any]:
        episode_perf, global_perf = self._performance_snapshots()
        episode_equity = float(episode_perf["portfolio_current_usd"])
        episode_peak = float(episode_perf["portfolio_peak_usd"])
        global_equity = float(global_perf["portfolio_current_usd"])
        global_peak = float(global_perf["portfolio_peak_usd"])
        return {
            "episode_id": self.episode_id,
            "episode_step": self.episode_steps,
            "episode_max_steps": self.config.episode_max_steps,
            "episode_progress": self.episode_steps / max(self.config.episode_max_steps, 1),
            "dataset_index": self.current_index,
            "time_real": int(self.bundle["time_real"][self.current_index]),
            "portfolio_episode_usd": episode_equity,
            "portfolio_peak_episode_usd": episode_peak,
            "portfolio_global_usd": global_equity,
            "portfolio_peak_global_usd": global_peak,
            "dd_global_usd": global_perf["current_drawdown_usd"],
            "dd_peak_global_usd": global_perf["max_drawdown_usd"],
            "portfolio_current_usd": global_perf["portfolio_current_usd"],
            "portfolio_peak_usd": global_perf["portfolio_peak_usd"],
            "dd_episode_usd": episode_perf["current_drawdown_usd"],
            "dd_peak_usd": global_perf["max_drawdown_usd"],
            "win_rate_episode": episode_perf["win_rate"],
            "win_rate_global": global_perf["win_rate"],
            "avg_loser_episode_usd": episode_perf["avg_loser_usd"],
            "avg_winner_episode_usd": episode_perf["avg_winner_usd"],
            "avg_loser_global_usd": global_perf["avg_loser_usd"],
            "avg_winner_global_usd": global_perf["avg_winner_usd"],
            "trades_per_day_episode": episode_perf["trades_per_day"],
            "trades_per_day_global": global_perf["trades_per_day"],
            "open_positions_current": sum(1 for slot in self.positions if slot.is_open),
            "entry_count_episode": episode_perf["entry_count"],
            "entry_count_global": global_perf["entry_count"],
            "trade_count_episode": episode_perf["trade_count"],
            "trade_count_global": global_perf["trade_count"],
            "manual_close_count_episode": episode_perf["manual_close_count"],
            "manual_close_count_global": global_perf["manual_close_count"],
            "auto_tp_count_episode": episode_perf["auto_tp_count"],
            "auto_tp_count_global": global_perf["auto_tp_count"],
            "auto_stop_count_episode": episode_perf["auto_stop_count"],
            "auto_stop_count_global": global_perf["auto_stop_count"],
            "invalid_action_count_episode": episode_perf["invalid_action_count"],
            "invalid_action_count_global": global_perf["invalid_action_count"],
            "teacher_opportunity_count_episode": episode_perf["teacher_opportunity_count"],
            "teacher_opportunity_count_global": global_perf["teacher_opportunity_count"],
            "teacher_accept_count_episode": episode_perf["teacher_accept_count"],
            "teacher_accept_count_global": global_perf["teacher_accept_count"],
            "teacher_skip_count_episode": episode_perf["teacher_skip_count"],
            "teacher_skip_count_global": global_perf["teacher_skip_count"],
            "teacher_accept_rate_episode": episode_perf["teacher_accept_rate"],
            "teacher_accept_rate_global": global_perf["teacher_accept_rate"],
            "teacher_initial_opportunity_count_episode": episode_perf[
                "teacher_initial_opportunity_count"
            ],
            "teacher_initial_opportunity_count_global": global_perf[
                "teacher_initial_opportunity_count"
            ],
            "teacher_initial_accept_count_episode": episode_perf[
                "teacher_initial_accept_count"
            ],
            "teacher_initial_accept_count_global": global_perf[
                "teacher_initial_accept_count"
            ],
            "teacher_reentry_opportunity_count_episode": episode_perf[
                "teacher_reentry_opportunity_count"
            ],
            "teacher_reentry_opportunity_count_global": global_perf[
                "teacher_reentry_opportunity_count"
            ],
            "teacher_reentry_accept_count_episode": episode_perf[
                "teacher_reentry_accept_count"
            ],
            "teacher_reentry_accept_count_global": global_perf[
                "teacher_reentry_accept_count"
            ],
            "session_breakdown_reentry_phase": self._session_breakdown_reentry_state.phase,
            "session_breakdown_reentry_entries_this_day": int(
                self._session_breakdown_reentry_state.entries_this_day
            ),
            "discovery_opportunity_count_episode": episode_perf[
                "discovery_opportunity_count"
            ],
            "discovery_opportunity_count_global": global_perf[
                "discovery_opportunity_count"
            ],
            "discovery_accept_count_episode": episode_perf[
                "discovery_accept_count"
            ],
            "discovery_accept_count_global": global_perf[
                "discovery_accept_count"
            ],
            "discovery_accept_rate_episode": episode_perf[
                "discovery_accept_rate"
            ],
            "discovery_accept_rate_global": global_perf[
                "discovery_accept_rate"
            ],
            "session_breakdown_discovery_entries_this_day": int(
                self._session_breakdown_discovery_state.entries_this_day
            ),
        }

    def _performance_snapshots(self) -> tuple[dict[str, Any], dict[str, Any]]:
        if self._episode_perf_cache is None or self._global_perf_cache is None:
            self._episode_perf_cache = self.performance.snapshot(trading_day_bars=self.config.trading_day_bars)
            self._global_perf_cache = self.global_performance.snapshot(trading_day_bars=self.config.trading_day_bars)
        return self._episode_perf_cache, self._global_perf_cache

    @staticmethod
    def _update_drawdown(tracker: PerformanceTracker) -> None:
        equity = tracker.initial_equity_usd + tracker.realized_pnl_usd + tracker.unrealized_pnl_usd
        tracker.peak_equity_usd = max(tracker.peak_equity_usd, equity)
        tracker.current_drawdown_usd = tracker.peak_equity_usd - equity
        tracker.max_drawdown_usd = max(tracker.max_drawdown_usd, tracker.current_drawdown_usd)

    def _new_tracker(self) -> PerformanceTracker:
        return PerformanceTracker(
            initial_equity_usd=self.config.initial_portfolio_usd,
            peak_equity_usd=self.config.initial_portfolio_usd,
        )

    def _invalidate_performance_cache(self) -> None:
        self._episode_perf_cache = None
        self._global_perf_cache = None

    def _invalidate_decision_cache(self) -> None:
        self._decision_cache_index = None
        self._decision_cache_long_signal = None
        self._decision_cache_short_signal = None
        self._decision_cache_management_guidance = None
        self._decision_cache_supervision = None

    def _ensure_decision_cache_index(self, index: int) -> None:
        if self._decision_cache_index == index:
            return
        self._invalidate_decision_cache()
        self._decision_cache_index = index

    def _collect_metric_events(self, *, done: bool) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        while self._next_metric_checkpoint_index < len(self.metric_checkpoints):
            checkpoint_step = self.metric_checkpoints[self._next_metric_checkpoint_index]
            if self.episode_steps < checkpoint_step:
                break
            event = self._build_metric_event(stage=f"step_{checkpoint_step}", checkpoint_step=checkpoint_step)
            events.append(event)
            self.logger.log("metric_checkpoint", event)
            self.logger.flush()
            self._next_metric_checkpoint_index += 1

        if done:
            event = self._build_metric_event(stage="episode_end", checkpoint_step=self.episode_steps)
            events.append(event)
            self.logger.log("metric_checkpoint", event)
            self.logger.flush()
        return events

    def _build_metric_event(self, *, stage: str, checkpoint_step: int) -> dict[str, Any]:
        episode_perf, global_perf = self._performance_snapshots()
        episode_equity = float(episode_perf["portfolio_current_usd"])
        episode_peak = float(episode_perf["portfolio_peak_usd"])
        global_equity = float(global_perf["portfolio_current_usd"])
        global_peak = float(global_perf["portfolio_peak_usd"])
        return {
            "episode_id": self.episode_id,
            "stage": stage,
            "checkpoint_step": checkpoint_step,
            "episode_step": self.episode_steps,
            "episode_max_steps": self.config.episode_max_steps,
            "dataset_index": self.current_index,
            "time_real": int(self.bundle["time_real"][self.current_index]),
            "portfolio_episode_usd": episode_equity,
            "portfolio_peak_episode_usd": episode_peak,
            "portfolio_global_usd": global_equity,
            "portfolio_peak_global_usd": global_peak,
            "dd_global_usd": global_perf["current_drawdown_usd"],
            "dd_peak_global_usd": global_perf["max_drawdown_usd"],
            "portfolio_current_usd": global_perf["portfolio_current_usd"],
            "portfolio_peak_usd": global_perf["portfolio_peak_usd"],
            "dd_episode_usd": episode_perf["current_drawdown_usd"],
            "dd_peak_usd": global_perf["max_drawdown_usd"],
            "win_rate_episode": episode_perf["win_rate"],
            "win_rate_global": global_perf["win_rate"],
            "avg_loser_episode_usd": episode_perf["avg_loser_usd"],
            "avg_winner_episode_usd": episode_perf["avg_winner_usd"],
            "avg_loser_global_usd": global_perf["avg_loser_usd"],
            "avg_winner_global_usd": global_perf["avg_winner_usd"],
            "trades_per_day_episode": episode_perf["trades_per_day"],
            "trades_per_day_global": global_perf["trades_per_day"],
            "open_positions_current": sum(1 for slot in self.positions if slot.is_open),
            "entry_count_episode": episode_perf["entry_count"],
            "entry_count_global": global_perf["entry_count"],
            "trade_count_episode": episode_perf["trade_count"],
            "trade_count_global": global_perf["trade_count"],
            "manual_close_count_episode": episode_perf["manual_close_count"],
            "manual_close_count_global": global_perf["manual_close_count"],
            "auto_tp_count_episode": episode_perf["auto_tp_count"],
            "auto_tp_count_global": global_perf["auto_tp_count"],
            "auto_stop_count_episode": episode_perf["auto_stop_count"],
            "auto_stop_count_global": global_perf["auto_stop_count"],
            "invalid_action_count_episode": episode_perf["invalid_action_count"],
            "invalid_action_count_global": global_perf["invalid_action_count"],
            "teacher_opportunity_count_episode": episode_perf["teacher_opportunity_count"],
            "teacher_opportunity_count_global": global_perf["teacher_opportunity_count"],
            "teacher_accept_count_episode": episode_perf["teacher_accept_count"],
            "teacher_accept_count_global": global_perf["teacher_accept_count"],
            "teacher_skip_count_episode": episode_perf["teacher_skip_count"],
            "teacher_skip_count_global": global_perf["teacher_skip_count"],
            "teacher_accept_rate_episode": episode_perf["teacher_accept_rate"],
            "teacher_accept_rate_global": global_perf["teacher_accept_rate"],
            "episode_performance": episode_perf,
            "global_performance": global_perf,
        }

    def _choose_start_index(self, start_index: int | None) -> int:
        if self._management_only_enabled:
            episode = self._choose_management_only_episode(start_index)
            self._active_management_only_episode = episode
            return int(episode["m15_entry_index"])
        if start_index is not None:
            if not (self.decision_start <= start_index < self.decision_end):
                raise ValueError("Requested start_index is outside the decision window.")
            return start_index
        if self.config.random_reset:
            return self.rng.choice(self._candidate_reset_indices)
        index = self._candidate_reset_indices[self._next_sequential_candidate % len(self._candidate_reset_indices)]
        self._next_sequential_candidate += 1
        return index

    def _build_reset_candidates(self) -> list[int]:
        if self._management_only_enabled:
            return [int(ep["m15_entry_index"]) for ep in self._management_only_episodes]
        upper_bound = max(self.decision_start + 1, self.decision_end - self.config.episode_max_steps)
        candidates = []
        for idx in range(self.decision_start, upper_bound):
            if self.valid_mask[idx]:
                candidates.append(idx)
        if not candidates:
            candidates = [self.decision_start]
        return candidates

    def _load_management_only_episodes(self) -> list[dict[str, Any]]:
        path = Path(str(self.config.management_only_episodes_path))
        if not path.exists():
            raise FileNotFoundError(f"management-only episodes not found: {path}")
        cost_filter = float(self.config.management_only_cost_points)
        if cost_filter <= 0.0:
            cost_filter = float(self.config.slippage_points)
        side_filter = str(self.config.management_only_side_filter).strip().lower()
        allowed_sides: set[int] | None
        if side_filter in {"", "both", "all", "any"}:
            allowed_sides = None
        elif side_filter in {"long", "buy", "1", "+1"}:
            allowed_sides = {1}
        elif side_filter in {"short", "sell", "-1"}:
            allowed_sides = {-1}
        else:
            raise ValueError(
                "management_only_side_filter must be one of "
                "'both', 'long', or 'short'; got "
                f"{self.config.management_only_side_filter!r}"
            )
        episodes: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                text = line.strip()
                if not text:
                    continue
                payload = json.loads(text)
                if str(payload.get("split")) != str(self.config.split):
                    continue
                if abs(float(payload.get("cost_points", -9999.0)) - cost_filter) > 1e-6:
                    continue
                if str(payload.get("entry_match_status")) != "ok":
                    continue
                if allowed_sides is not None and int(payload.get("side", 0)) not in allowed_sides:
                    continue
                entry_index = int(payload.get("m15_entry_index", -1))
                exit_index = int(payload.get("m15_exit_index", -1))
                if entry_index < 0 or entry_index >= int(len(self.bundle["time"])):
                    continue
                if exit_index <= entry_index or exit_index >= int(len(self.bundle["time"])):
                    continue
                if not bool(self.valid_mask[entry_index]):
                    continue
                payload["_source_line"] = int(line_no)
                episodes.append(payload)
        episodes.sort(key=lambda item: (int(item["m15_entry_index"]), int(item["m15_exit_index"])))
        if not episodes:
            raise ValueError(
                "management-only mode found no usable episodes for "
                f"split={self.config.split!r} cost={cost_filter:.4f} in {path}"
            )
        return episodes

    def _load_management_teacher_labels(self) -> dict[tuple[int, int, int], dict[str, int]]:
        path = Path(str(self.config.management_teacher_labels_path))
        if not path.exists():
            raise FileNotFoundError(f"management teacher labels not found: {path}")
        labels: dict[tuple[int, int, int], dict[str, int]] = {}
        max_semantic = len(self.metadata["labels"]["management_semantic"]) - 1
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                text = line.strip()
                if not text:
                    continue
                payload = json.loads(text)
                if str(payload.get("split")) != str(self.config.split):
                    continue
                entry_index = int(payload.get("entry_index", -1))
                bar_index = int(payload.get("bar_index", -1))
                side = int(payload.get("side", 0))
                if entry_index < 0 or bar_index < 0 or bar_index >= int(len(self.bundle["time"])):
                    continue
                op_target = int(payload.get("management_operational_target", -1))
                sem_target = int(payload.get("management_semantic_target", -1))
                if op_target not in (0, 1, 2):
                    raise ValueError(
                        f"Invalid management_operational_target={op_target} "
                        f"at {path}:{line_no}"
                    )
                if sem_target < 0 or sem_target > max_semantic:
                    raise ValueError(
                        f"Invalid management_semantic_target={sem_target} "
                        f"at {path}:{line_no}"
                    )
                labels[(entry_index, bar_index, side)] = {
                    "management_operational_target": op_target,
                    "management_semantic_target": sem_target,
                }
        if not labels:
            raise ValueError(f"management teacher labels file had no rows for split={self.config.split!r}: {path}")
        return labels

    def _choose_management_only_episode(self, start_index: int | None) -> dict[str, Any]:
        if start_index is not None:
            requested = int(start_index)
            for index, episode in enumerate(self._management_only_episodes):
                if int(episode["m15_entry_index"]) >= requested:
                    if not self.config.random_reset:
                        self._next_sequential_candidate = index + 1
                    return episode
            if not self.config.random_reset:
                self._next_sequential_candidate = 1
            return self._management_only_episodes[0]
        if self.config.random_reset:
            return self.rng.choice(self._management_only_episodes)
        index = self._next_sequential_candidate % len(self._management_only_episodes)
        self._next_sequential_candidate += 1
        return self._management_only_episodes[index]

    def _find_management_only_episode_for_index(self, index: int) -> dict[str, Any] | None:
        target = int(index)
        for episode in self._management_only_episodes:
            if int(episode["m15_entry_index"]) <= target <= int(episode["m15_exit_index"]):
                return episode
        return None

    def _management_teacher_label_for_active_episode(self, index: int) -> dict[str, int] | None:
        if not self._management_teacher_labels_enabled or not self._management_only_enabled:
            return None
        episode = self._active_management_only_episode
        if episode is None:
            return None
        slot = self.positions[0]
        if not slot.is_open:
            return None
        key = (int(episode.get("m15_entry_index", -1)), int(index), int(episode.get("side", 0)))
        return self._management_teacher_labels.get(key)

    def _build_observation(self) -> dict[str, Any]:
        prof = self._profile_accum
        idx = self.current_index
        observation_stop_points: float | None = None
        observation_target_points: float | None = None
        if bool(self.config.session_breakdown_setup_enabled):
            open_slot = next((slot for slot in self.positions if slot.is_open), None)
            if open_slot is not None:
                observation_stop_points = self._slot_stop_points(open_slot)
                observation_target_points = self._slot_target_points(open_slot)
            elif self._entry_side_is_actionable(-1, int(idx)):
                geometry = self._entry_geometry(side=-1, decision_index=int(idx))
                observation_stop_points = float(geometry["stop_points"])
                observation_target_points = float(geometry["target_points"])
        if prof is not None:
            t_mf = time.perf_counter_ns()
            market_features = self._market_features(
                idx,
                stop_points=observation_stop_points,
                target_points=observation_target_points,
            )
            prof["env.market_features"] = (
                prof.get("env.market_features", 0) + (time.perf_counter_ns() - t_mf)
            )
            t_pf = time.perf_counter_ns()
            position_features = self._position_features(idx)
            prof["env.position_features"] = (
                prof.get("env.position_features", 0) + (time.perf_counter_ns() - t_pf)
            )
            t_am = time.perf_counter_ns()
            action_masks = self._action_masks()
            prof["env.action_masks"] = (
                prof.get("env.action_masks", 0) + (time.perf_counter_ns() - t_am)
            )
            t_ob = time.perf_counter_ns()
            bypass_features = self._bypass_features(
                idx,
                stop_points=observation_stop_points,
                target_points=observation_target_points,
            )
            obs = {
                "market_features": market_features,
                "position_features": position_features,
                "bypass_features": bypass_features,
                "oracle_context_fast": self._oracle_context_fast_arr[idx].astype(np.float32, copy=True),
                "oracle_context_mid": self._oracle_context_mid_arr[idx].astype(np.float32, copy=True),
                "oracle_context_slow": self._oracle_context_slow_arr[idx].astype(np.float32, copy=True),
                "action_masks": action_masks,
                "episode_start": self.prev_episode_start,
                "time": int(self._time_arr[idx]),
                "time_real": int(self._time_real_arr[idx]),
                "index": idx,
            }
            prof["env.build_obs_other"] = (
                prof.get("env.build_obs_other", 0) + (time.perf_counter_ns() - t_ob)
            )
            return obs
        market_features = self._market_features(
            idx,
            stop_points=observation_stop_points,
            target_points=observation_target_points,
        )
        position_features = self._position_features(idx)
        bypass_features = self._bypass_features(
            idx,
            stop_points=observation_stop_points,
            target_points=observation_target_points,
        )
        action_masks = self._action_masks()
        return {
            "market_features": market_features,
            "position_features": position_features,
            "bypass_features": bypass_features,
            "oracle_context_fast": self._oracle_context_fast_arr[idx].astype(np.float32, copy=True),
            "oracle_context_mid": self._oracle_context_mid_arr[idx].astype(np.float32, copy=True),
            "oracle_context_slow": self._oracle_context_slow_arr[idx].astype(np.float32, copy=True),
            "action_masks": action_masks,
            "episode_start": self.prev_episode_start,
            "time": int(self._time_arr[idx]),
            "time_real": int(self._time_real_arr[idx]),
            "index": idx,
        }

    def _market_features(
        self,
        index: int,
        *,
        stop_points: float | None = None,
        target_points: float | None = None,
    ) -> np.ndarray:
        # Reusable buffer + slice copies. Concatenate is the dominant alloc
        # in the collect path; this trades it for a single ``.copy()`` on
        # return so callers can hold the returned ndarray without seeing it
        # mutated by the next observation.
        if not hasattr(self, "_market_feature_buffer") or self._market_feature_buffer is None:
            micro_dim = int(self._micro_features_arr.shape[1])
            indicator_dim = int(self._indicator_features_arr.shape[1])
            time_dim = int(self._time_features_arr.shape[1])
            self._market_feature_buffer = np.empty(
                micro_dim * self.micro_window + indicator_dim + time_dim,
                dtype=np.float32,
            )
            self._market_feature_micro_dim = micro_dim
            self._market_feature_indicator_dim = indicator_dim
            self._market_feature_time_dim = time_dim
            self._market_feature_micro_end = micro_dim * self.micro_window
            self._market_feature_indicator_end = (
                self._market_feature_micro_end + indicator_dim
            )

        micro_dim = self._market_feature_micro_dim
        micro_end = self._market_feature_micro_end
        indicator_end = self._market_feature_indicator_end
        buf = self._market_feature_buffer

        start = max(index - self.micro_window + 1, self.split_start)
        window = self._micro_features_arr[start : index + 1]
        window_len = len(window)
        pad_rows = self.micro_window - window_len
        if pad_rows > 0:
            # Zero the leading pad rows in the flat slice, then drop the window
            # into the trailing rows. No np.vstack alloc.
            buf[: pad_rows * micro_dim] = 0.0
            np.copyto(buf[pad_rows * micro_dim : micro_end].reshape(window_len, micro_dim), window)
        else:
            np.copyto(buf[:micro_end].reshape(self.micro_window, micro_dim), window)
        np.copyto(buf[micro_end:indicator_end], self._indicator_features_arr[index])
        np.copyto(buf[indicator_end:], self._time_features_arr[index])

        if stop_points is None or target_points is None:
            stop_points, target_points, _ = self._effective_envelope_points(index)
        stop_scale = self._feature_scale_to_stop(stop_points)
        target_scale = self._feature_scale_to_target(target_points)
        if stop_scale != 1.0:
            for column in self._micro_to_stop_columns:
                buf[column:micro_end:micro_dim] *= stop_scale
            for column in self._indicator_to_stop_columns:
                buf[micro_end + column] *= stop_scale
        if target_scale != 1.0:
            for column in self._micro_to_target_columns:
                buf[column:micro_end:micro_dim] *= target_scale
            for column in self._indicator_to_target_columns:
                buf[micro_end + column] *= target_scale

        if bool(self.config.raw_account_zero_spread):
            spread_micro_column = self._micro_index.get("spread_to_stop")
            if spread_micro_column is not None:
                buf[spread_micro_column:micro_end:micro_dim] = 0.0
            spread_indicator_column = self._indicator_index.get("spread_z60")
            if spread_indicator_column is not None:
                buf[micro_end + spread_indicator_column] = 0.0

        return buf.copy()

    def raw_spread_market_feature_indices(self) -> tuple[int, ...]:
        """Flattened market-observation indices reserved for spread channels."""
        micro_dim = int(self._micro_features_arr.shape[1])
        micro_end = micro_dim * self.micro_window
        indices: list[int] = []
        spread_micro_column = self._micro_index.get("spread_to_stop")
        if spread_micro_column is not None:
            indices.extend(
                row * micro_dim + int(spread_micro_column)
                for row in range(self.micro_window)
            )
        spread_indicator_column = self._indicator_index.get("spread_z60")
        if spread_indicator_column is not None:
            indices.append(micro_end + int(spread_indicator_column))
        return tuple(indices)

    def _bypass_features(
        self,
        index: int,
        *,
        stop_points: float | None = None,
        target_points: float | None = None,
    ) -> np.ndarray:
        values = self._bypass_features_arr[index].astype(np.float32, copy=False)
        if stop_points is None or target_points is None:
            stop_points, target_points, _ = self._effective_envelope_points(index)
        return self._scale_feature_array_for_envelope(
            values,
            to_stop_columns=self._bypass_to_stop_columns,
            to_target_columns=self._bypass_to_target_columns,
            stop_points=stop_points,
            target_points=target_points,
        )

    def _position_slot_offset(self, slot_idx: int) -> int:
        """Offset of a slot block inside the position observation.

        Legacy slots keep their original offsets and the globals stay at
        ``LEGACY_POSITION_SLOTS * PER_SLOT_FEATURE_DIM``. Slots beyond the
        legacy pair are appended after the globals, so widening the observation
        never moves an existing channel.
        """
        if slot_idx < LEGACY_POSITION_SLOTS:
            return slot_idx * PER_SLOT_FEATURE_DIM
        return (
            LEGACY_POSITION_SLOTS * PER_SLOT_FEATURE_DIM
            + GLOBAL_POSITION_FEATURE_DIM
            + (slot_idx - LEGACY_POSITION_SLOTS) * PER_SLOT_FEATURE_DIM
        )

    def _position_features(self, index: int) -> np.ndarray:
        current_price = float(self._close_arr[index])
        point_value_usd = self._point_value_usd()
        current_atr = max(float(self._atr14_points_arr[index]), 1.0)
        n_slots = len(self.positions)
        per_slot_dim = PER_SLOT_FEATURE_DIM
        global_dim = GLOBAL_POSITION_FEATURE_DIM
        buf = np.empty(n_slots * per_slot_dim + global_dim, dtype=np.float32)
        point_size = self.config.point_size
        global_max_hold_denom = max(
            int(self.config.session_breakdown_max_hold_bars)
            if bool(self.config.session_breakdown_setup_enabled)
            else int(self.max_hold_bars),
            1,
        )

        open_positions = 0
        net_exposure_sum = 0
        gross_exposure_sum = 0
        active_target_points: list[float] = []
        for slot_idx, slot in enumerate(self.positions):
            is_open = slot.is_open
            side = slot.side
            target_points = self._slot_target_points(slot)
            stop_points = self._slot_stop_points(slot)
            if is_open:
                price_delta_points = (current_price - slot.entry_price) / point_size
                unrealized_points = price_delta_points * side
                age_ratio = min(slot.hold_bars / self._slot_max_hold_bars(slot), 1.0)
                normalized_distance_emit = price_delta_points / current_atr
                open_positions += 1
                net_exposure_sum += side
                gross_exposure_sum += abs(side)
                active_target_points.append(target_points)
            else:
                unrealized_points = 0.0
                age_ratio = 0.0
                normalized_distance_emit = 0.0
            base = self._position_slot_offset(slot_idx)
            buf[base + 0] = 1.0 if is_open else 0.0
            buf[base + 1] = 1.0 if side > 0 else 0.0
            buf[base + 2] = 1.0 if side < 0 else 0.0
            buf[base + 3] = age_ratio
            buf[base + 4] = unrealized_points / target_points
            buf[base + 5] = unrealized_points / stop_points
            buf[base + 6] = slot.mfe_points / target_points
            buf[base + 7] = slot.mae_points / stop_points
            buf[base + 8] = normalized_distance_emit
            buf[base + 9] = slot.cooldown_remaining / 25.0
            buf[base + 10] = min(slot.consecutive_wins / 3.0, 1.0)
            buf[base + 11] = min(slot.consecutive_losses / 3.0, 1.0)

        global_target_points = float(np.mean(active_target_points)) if active_target_points else float(self.config.target_points)
        target_value_usd = max(global_target_points * point_value_usd, 1.0)
        # Globals stay at the legacy offset; extra slots live after them.
        g = LEGACY_POSITION_SLOTS * per_slot_dim
        buf[g + 0] = open_positions / 2.0
        buf[g + 1] = net_exposure_sum / 2.0
        buf[g + 2] = gross_exposure_sum / 2.0
        buf[g + 3] = self._total_unrealized_pnl(current_price) / target_value_usd
        buf[g + 4] = self.performance.realized_pnl_usd / target_value_usd
        buf[g + 5] = self.performance.current_drawdown_usd / target_value_usd
        buf[g + 6] = min(self.performance.time_since_last_entry / global_max_hold_denom, 1.0)
        buf[g + 7] = min(self.performance.time_since_last_close / global_max_hold_denom, 1.0)
        return buf

    def _action_masks(self) -> dict[str, np.ndarray]:
        if self._management_only_enabled:
            entry_semantic_mask = np.zeros(len(self.metadata["labels"]["entry_semantic"]), dtype=bool)
            entry_semantic_mask[-1] = True
            management_semantic_mask = np.zeros(len(self.metadata["labels"]["management_semantic"]), dtype=bool)
            has_open = any(slot.is_open for slot in self.positions)
            if has_open:
                management_semantic_mask[self._management_semantic_index("take_profit")] = True
            else:
                management_semantic_mask[-1] = True
            return {
                "entry_operational": np.array([False, True, False], dtype=bool),
                "entry_opportunity": np.array([False, True, False], dtype=bool),
                "management_operational": np.array(
                    [True]
                    + [
                        slot.is_open
                        and not self._management_only_manual_close_locked(slot)
                        and not self._deferred_manual_close_active(slot)
                        for slot in self.positions
                    ],
                    dtype=bool,
                ),
                "entry_semantic": entry_semantic_mask,
                "management_semantic": management_semantic_mask,
            }
        entry_mask = np.array([False, True, False], dtype=bool)
        entry_opportunity_mask = np.array([False, True, False], dtype=bool)
        short_eligible_slot = self._first_eligible_slot(
            side=-1,
            index=self.current_index,
        )
        long_eligible_slot = self._first_eligible_slot(
            side=1,
            index=self.current_index,
        )
        eligible_slot = short_eligible_slot or long_eligible_slot
        long_actionable = False
        short_actionable = False
        has_entry_features = self._has_entry_runtime_features()
        episode_entry_lockout = bool(self.config.defer_episode_truncation_until_flat) and (
            self.episode_steps >= int(self.config.episode_max_steps)
        )
        if has_entry_features and not episode_entry_lockout and not self.config.hard_mask_inactive_entries:
            entry_opportunity_mask[0] = self._entry_side_allowed_by_filter(-1)
            entry_opportunity_mask[2] = self._entry_side_allowed_by_filter(1)
        elif has_entry_features and not episode_entry_lockout:
            short_actionable = self._entry_side_is_allowed_by_signal(
                -1, self.current_index
            )
            long_actionable = self._entry_side_is_allowed_by_signal(
                1, self.current_index
            )
            entry_opportunity_mask[0] = short_actionable
            entry_opportunity_mask[2] = long_actionable
        if has_entry_features and not episode_entry_lockout:
            if not self.config.hard_mask_inactive_entries:
                entry_mask[0] = bool(
                    short_eligible_slot is not None
                    and self._entry_side_allowed_by_filter(-1)
                )
                entry_mask[2] = bool(
                    long_eligible_slot is not None
                    and self._entry_side_allowed_by_filter(1)
                )
            else:
                short_actionable = self._entry_side_is_allowed_by_signal(
                    -1, self.current_index
                )
                long_actionable = self._entry_side_is_allowed_by_signal(
                    1, self.current_index
                )
                entry_mask[0] = bool(
                    short_eligible_slot is not None and short_actionable
                )
                entry_mask[2] = bool(
                    long_eligible_slot is not None and long_actionable
                )
        management_guidance = self._management_guidance(self.current_index)
        has_open = any(slot.is_open for slot in self.positions)
        management_mask = np.array(
            [True] + [slot.is_open for slot in self.positions], dtype=bool
        )
        if not has_open:
            management_mask[1:] = False
        elif self._has_management_runtime_features():
            if not management_guidance["close_signal"]:
                management_mask[1:] = False
            elif bool(self.config.management_target_slot_only_mask_enabled):
                target_slot = int(management_guidance.get("target_slot") or 0)
                management_mask[1:] = False
                if target_slot in (1, 2) and self.positions[target_slot - 1].is_open:
                    management_mask[target_slot] = True
        if bool(self.config.free_management_closes):
            management_mask = np.array(
                [True] + [slot.is_open for slot in self.positions], dtype=bool
            )
        for idx, slot in enumerate(self.positions, start=1):
            if self._manual_close_locked(slot) or self._deferred_manual_close_active(slot):
                management_mask[idx] = False
        forced_max_hold_slot_id = next(
            (
                int(slot.slot_id)
                for slot in self.positions
                if self._forced_max_hold_due(
                    slot,
                    self.current_index,
                    enforce=bool(self.config.enforce_max_hold_exit),
                )
            ),
            None,
        )
        if forced_max_hold_slot_id is not None:
            management_mask[:] = False
            management_mask[forced_max_hold_slot_id] = True
        entry_semantic_mask = np.ones(len(self.metadata["labels"]["entry_semantic"]), dtype=bool)
        management_semantic_mask = np.ones(len(self.metadata["labels"]["management_semantic"]), dtype=bool)
        if eligible_slot is None:
            entry_semantic_mask[:] = False
            entry_semantic_mask[-1] = True
        elif has_entry_features and not episode_entry_lockout and not self.config.hard_mask_inactive_entries:
            entry_semantic_mask[:] = True
        elif not (long_actionable or short_actionable):
            entry_semantic_mask[:] = False
            entry_semantic_mask[-1] = True
        else:
            entry_semantic_mask[-1] = False
        if not has_open:
            management_semantic_mask[:] = False
            management_semantic_mask[-1] = True
        elif self._has_management_runtime_features():
            management_semantic_mask[-1] = False
        if bool(self.config.free_management_closes) and has_open:
            management_semantic_mask[:] = True
            management_semantic_mask[-1] = False
        if has_open and not management_mask[1:].any():
            management_semantic_mask[:] = False
            management_semantic_mask[-1] = True
        if forced_max_hold_slot_id is not None:
            management_semantic_mask[:] = False
            management_semantic_mask[self._management_semantic_index("time_decay")] = True
        return {
            "entry_operational": entry_mask,
            "entry_opportunity": entry_opportunity_mask,
            "management_operational": management_mask,
            "entry_semantic": entry_semantic_mask,
            "management_semantic": management_semantic_mask,
        }

    def _first_eligible_slot(
        self,
        *,
        side: int | None = None,
        index: int | None = None,
    ) -> PositionSlot | None:
        if bool(self.config.session_breakdown_setup_enabled):
            open_count = sum(1 for slot in self.positions if slot.is_open)
            if open_count >= int(self.config.session_breakdown_max_concurrent_positions):
                return None
        if bool(
            getattr(
                self.config,
                "session_breakdown_source_slot_routing_enabled",
                False,
            )
        ) and side is not None and index is not None:
            if int(side) >= 0:
                return None
            signal = self._entry_signal_for_side(int(side), int(index))
            if bool(signal.get("discovery", False)):
                reserved_slot_id = 2
            elif bool(signal.get("teacher_setup")) and bool(
                signal.get("actionable", False)
            ):
                reserved_slot_id = 1
            else:
                return None
            slot = self.positions[reserved_slot_id - 1]
            if not slot.is_open and slot.cooldown_remaining == 0:
                return slot
            return None
        for slot in self.positions:
            if not slot.is_open and slot.cooldown_remaining == 0:
                return slot
        return None

    def _entry_slot_states(self) -> list[dict[str, Any]]:
        states: list[dict[str, Any]] = []
        for slot in self.positions:
            if slot.is_open:
                status = "open"
            elif slot.cooldown_remaining > 0:
                status = "cooldown"
            else:
                status = "eligible"
            states.append(
                {
                    "slot_id": int(slot.slot_id),
                    "status": status,
                    "is_open": bool(slot.is_open),
                    "side": int(slot.side),
                    "cooldown_remaining": int(slot.cooldown_remaining),
                }
            )
        return states

    def _entry_mask_reason_for_side(
        self,
        side: int,
        index: int,
        action_masks: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Explain why the env entry mask allows or blocks one side.

        This is diagnostics-only and mirrors ``_action_masks`` without changing
        the mask itself. The policy may still apply oracle/outcome vetoes after
        this env-level reason.
        """

        masks = action_masks if action_masks is not None else self._action_masks()
        side_index = 2 if side > 0 else 0
        entry_mask = np.asarray(masks.get("entry_operational", [False, True, False]), dtype=bool)
        opportunity_mask = np.asarray(masks.get("entry_opportunity", entry_mask), dtype=bool)
        env_allowed = bool(entry_mask[side_index])
        opportunity_allowed = bool(opportunity_mask[side_index])
        has_entry_features = self._has_entry_runtime_features()
        eligible_slot = self._first_eligible_slot(side=side, index=index)
        signal = self._entry_signal_for_side(side, index) if has_entry_features else {}
        signal_actionable = bool(signal.get("actionable", True)) if signal else True
        signal_entry_allowed = (
            bool(signal.get("entry_allowed", signal_actionable)) if signal else True
        )

        if env_allowed:
            if not has_entry_features:
                reason = "allowed_missing_entry_runtime_features"
            elif not self.config.hard_mask_inactive_entries:
                reason = "allowed_hard_mask_disabled"
            else:
                reason = "allowed"
        elif eligible_slot is None:
            slot_states = self._entry_slot_states()
            if all(state["is_open"] for state in slot_states):
                reason = "all_slots_open"
            elif all((state["is_open"] or state["cooldown_remaining"] > 0) for state in slot_states):
                reason = "no_eligible_slot_cooldown"
            else:
                reason = "no_eligible_slot"
        elif not has_entry_features:
            reason = "missing_entry_runtime_features"
        elif not self.config.hard_mask_inactive_entries:
            reason = "blocked_unexpected_hard_mask_disabled"
        elif not signal_entry_allowed:
            reason = str(signal.get("blocked_reason") or "signal_not_actionable")
        else:
            reason = "blocked_unexpected"

        return {
            "side": int(side),
            "side_label": "long" if side > 0 else "short",
            "env_allowed": env_allowed,
            "opportunity_allowed": opportunity_allowed,
            "reason": reason,
            "eligible_slot_id": int(eligible_slot.slot_id) if eligible_slot is not None else None,
            "has_entry_runtime_features": bool(has_entry_features),
            "hard_mask_inactive_entries": bool(self.config.hard_mask_inactive_entries),
            "signal_actionable": bool(signal_actionable),
            "signal_entry_allowed": bool(signal_entry_allowed),
            "signal_discovery": bool(signal.get("discovery", False)) if signal else False,
            "signal_blocked_reason": signal.get("blocked_reason") if isinstance(signal, Mapping) else None,
            "slot_states": self._entry_slot_states(),
        }

    def _entry_mask_diagnostics(
        self,
        index: int | None = None,
        action_masks: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        target_index = self.current_index if index is None else int(index)
        return {
            "short": self._entry_mask_reason_for_side(-1, target_index, action_masks),
            "long": self._entry_mask_reason_for_side(1, target_index, action_masks),
        }

    def _effective_envelope_points(self, index: int) -> tuple[float, float, str]:
        if not bool(self.config.regime_envelope_enabled):
            return float(self.config.stop_points), float(self.config.target_points), "default"
        idx = min(max(int(index), 0), len(self._atr14_points_arr) - 1)
        atr_points = float(self._atr14_points_arr[idx])
        low_threshold = float(self.config.regime_envelope_low_atr_threshold_points)
        high_threshold = float(self.config.regime_envelope_high_atr_threshold_points)
        if high_threshold > low_threshold and atr_points >= high_threshold:
            return (
                float(self.config.regime_envelope_high_stop_points),
                float(self.config.regime_envelope_high_target_points),
                "high",
            )
        if high_threshold > low_threshold and atr_points < low_threshold:
            return (
                float(self.config.regime_envelope_low_stop_points),
                float(self.config.regime_envelope_low_target_points),
                "low",
            )
        return (
            float(self.config.regime_envelope_mid_stop_points),
            float(self.config.regime_envelope_mid_target_points),
            "mid",
        )

    def _slot_stop_points(self, slot: PositionSlot) -> float:
        return max(float(slot.stop_points or self.config.stop_points), 1e-6)

    def _slot_target_points(self, slot: PositionSlot) -> float:
        return max(float(slot.target_points or self.config.target_points), 1e-6)

    def _slot_max_hold_bars(self, slot: PositionSlot) -> int:
        configured = int(getattr(slot, "max_hold_bars", 0) or 0)
        return max(configured if configured > 0 else int(self.max_hold_bars), 1)

    def _long_max_hold_grace_active(
        self,
        slot: PositionSlot,
        price_index: int,
    ) -> bool:
        if (
            not bool(
                getattr(
                    self.config,
                    "management_long_max_hold_grace_enabled",
                    False,
                )
            )
            or not slot.is_open
            or int(slot.side) <= 0
            or str(slot.envelope_regime or "default") != "default"
        ):
            return False

        grace_bars = max(
            int(self.config.management_long_max_hold_grace_bars),
            0,
        )
        base_max_hold = self._slot_max_hold_bars(slot)
        hold_bars = int(slot.hold_bars)
        if (
            grace_bars <= 0
            or hold_bars < base_max_hold
            or hold_bars >= base_max_hold + grace_bars
        ):
            return False

        price = float(self.bundle["close"][int(price_index)])
        pnl_points = (
            (price - float(slot.entry_price))
            / max(float(self.config.point_size), 1e-12)
        ) * int(slot.side)
        target_points = self._slot_target_points(slot)
        mfe_points = max(float(slot.mfe_points), 0.0)
        retained_mfe = pnl_points / max(mfe_points, 1e-6)
        return bool(
            np.isfinite(pnl_points)
            and np.isfinite(mfe_points)
            and pnl_points / target_points
            >= float(self.config.management_long_max_hold_grace_min_pnl_to_target)
            and mfe_points / target_points
            >= float(self.config.management_long_max_hold_grace_min_mfe_to_target)
            and retained_mfe
            >= float(self.config.management_long_max_hold_grace_min_retained_mfe)
        )

    def _forced_max_hold_due(
        self,
        slot: PositionSlot,
        price_index: int,
        *,
        enforce: bool,
    ) -> bool:
        if (
            not bool(enforce)
            or not slot.is_open
            or int(slot.hold_bars) < self._slot_max_hold_bars(slot)
        ):
            return False
        return not self._long_max_hold_grace_active(slot, price_index)

    def _register_session_breakdown_teacher_open(
        self,
        slot: PositionSlot,
        *,
        decision_index: int,
        trade_id: int,
    ) -> None:
        if not bool(getattr(self.config, "session_breakdown_reentry_enabled", False)):
            return
        if slot.teacher_setup == "ny_opening_range_breakdown":
            if self._session_breakdown_signals is None:
                raise RuntimeError("session breakdown signals unavailable while arming reentry")
            arm_session_breakdown_reentry(
                self._session_breakdown_reentry_state,
                signal_index=int(decision_index),
                trade_id=int(trade_id),
                local_day=int(
                    self._session_breakdown_signals.local_day[int(decision_index)]
                ),
                segment_id=int(self.bundle["segment_id"][int(decision_index)]),
                opening_range_low=float(slot.teacher_opening_range_low),
                opening_range_high=float(slot.teacher_opening_range_high),
                atr_points=float(slot.entry_atr_points),
            )
        elif slot.teacher_setup == "ny_post_exit_pullback_rebreak":
            if not mark_session_breakdown_reentry_open(
                self._session_breakdown_reentry_state,
                signal_index=int(decision_index),
                trade_id=int(trade_id),
                max_entries_per_day=int(
                    getattr(self.config, "session_breakdown_max_entries_per_day", 2)
                ),
            ):
                raise RuntimeError("attempted to consume an invalid session reentry signal")

    def _register_session_breakdown_teacher_close(
        self,
        *,
        setup: str,
        trade_id: int,
        exit_index: int,
    ) -> None:
        if not bool(getattr(self.config, "session_breakdown_reentry_enabled", False)):
            return
        close_session_breakdown_teacher_trade(
            self._session_breakdown_reentry_state,
            setup=str(setup),
            trade_id=int(trade_id),
            exit_index=int(exit_index),
        )

    def _register_session_breakdown_discovery_open(
        self,
        slot: PositionSlot,
        *,
        decision_index: int,
    ) -> None:
        if slot.envelope_regime != "session_short_discovery":
            return
        if self._session_breakdown_signals is None:
            raise RuntimeError("session discovery signals unavailable at open")
        mark_session_breakdown_discovery_open(
            self._session_breakdown_discovery_state,
            local_day=int(
                self._session_breakdown_signals.local_day[int(decision_index)]
            ),
            index=int(decision_index),
            max_entries_per_day=int(
                self.config.session_breakdown_discovery_max_entries_per_day
            ),
            min_entry_gap_bars=int(
                self.config.session_breakdown_discovery_min_entry_gap_bars
            ),
        )

    def _entry_geometry(
        self,
        *,
        side: int,
        decision_index: int,
    ) -> dict[str, Any]:
        stop_points, target_points, regime = self._effective_envelope_points(decision_index)
        geometry: dict[str, Any] = {
            "stop_points": float(stop_points),
            "target_points": float(target_points),
            "target_enabled": True,
            "max_hold_bars": int(self.max_hold_bars),
            "force_close_on_max_hold_bar": False,
            "envelope_regime": str(regime),
            "entry_source": "default",
            "teacher": None,
        }
        signals = self._session_breakdown_signals
        spec = self._session_breakdown_spec
        tier_a_signal = bool(
            signals is not None and signals.signal_mask[int(decision_index)]
        )
        reentry_state = getattr(
            self,
            "_session_breakdown_reentry_state",
            SessionBreakdownReentryState(),
        )
        tier_b_signal = bool(
            getattr(self.config, "session_breakdown_reentry_enabled", False)
            and reentry_state.phase == "signaled"
            and int(reentry_state.reentry_signal_index) == int(decision_index)
        )
        discovery_signal = bool(
            getattr(self.config, "session_breakdown_discovery_enabled", False)
            and not tier_a_signal
            and not tier_b_signal
            and self._entry_signal_for_side(-1, int(decision_index)).get(
                "discovery", False
            )
            and self._entry_signal_for_side(-1, int(decision_index)).get(
                "entry_allowed", False
            )
        )
        if (
            not bool(self.config.session_breakdown_setup_enabled)
            or int(side) >= 0
            or signals is None
            or spec is None
            or not (tier_a_signal or tier_b_signal or discovery_signal)
        ):
            return geometry
        if discovery_signal:
            frozen_stop = max(
                float(self.config.session_breakdown_discovery_stop_atr_multiple)
                * float(self._atr14_points_arr[int(decision_index)]),
                float(self.config.session_breakdown_min_stop_points),
            )
            reference_target = max(
                frozen_stop
                * max(float(self.config.session_breakdown_target_reference_r), 1e-6),
                1e-6,
            )
            geometry.update(
                {
                    "stop_points": frozen_stop,
                    "target_points": reference_target,
                    "target_enabled": False,
                    "max_hold_bars": int(
                        self.config.session_breakdown_discovery_max_hold_bars
                    ),
                    "force_close_on_max_hold_bar": True,
                    "envelope_regime": "session_short_discovery",
                    "entry_source": "discovery",
                    "teacher": None,
                    "discovery": True,
                }
            )
            return geometry
        frozen_stop = float(signals.stop_points[int(decision_index)])
        reference_target = max(
            frozen_stop * max(float(self.config.session_breakdown_target_reference_r), 1e-6),
            1e-6,
        )
        details = signals.details(int(decision_index))
        teacher_setup = (
            "ny_opening_range_breakdown"
            if tier_a_signal
            else "ny_post_exit_pullback_rebreak"
        )
        opening_range_low = (
            float(details["opening_range_low"])
            if tier_a_signal
            else float(reentry_state.opening_range_low)
        )
        opening_range_high = (
            float(details["opening_range_high"])
            if tier_a_signal
            else float(reentry_state.opening_range_high)
        )
        geometry.update(
            {
                "stop_points": frozen_stop,
                "target_points": reference_target,
                "target_enabled": bool(self.config.session_breakdown_target_enabled),
                "max_hold_bars": int(spec.max_hold_bars),
                "force_close_on_max_hold_bar": bool(
                    self.config.session_breakdown_force_close_on_horizon
                ),
                "envelope_regime": "session_breakdown",
                "entry_source": "tier_a" if tier_a_signal else "tier_b",
                "teacher": {
                    "setup": teacher_setup,
                    "signal_index": int(decision_index),
                    "signal_time": int(self._time_real_arr[int(decision_index)]),
                    "opening_range_low": opening_range_low,
                    "opening_range_high": opening_range_high,
                    "h4_delta": float(details["h4_delta"]),
                    "d1_delta": float(details["d1_delta"]),
                    "sma_fast": float(details["sma_fast"]),
                    "sma_slow": float(details["sma_slow"]),
                    "tier": "initial_break" if tier_a_signal else "post_exit_reentry",
                    "tier_a_signal_index": (
                        int(decision_index)
                        if tier_a_signal
                        else int(reentry_state.tier_a_signal_index)
                    ),
                    "tier_a_exit_index": (
                        None
                        if tier_a_signal
                        else int(reentry_state.tier_a_exit_index)
                    ),
                    "pullback_index": (
                        None
                        if tier_a_signal
                        else int(reentry_state.pullback_index)
                    ),
                },
            }
        )
        return geometry

    def _feature_scale_to_stop(self, stop_points: float) -> float:
        return float(self.config.stop_points) / max(float(stop_points), 1e-6)

    def _feature_scale_to_target(self, target_points: float) -> float:
        return float(self.config.target_points) / max(float(target_points), 1e-6)

    def _scale_feature_array_for_envelope(
        self,
        values: np.ndarray,
        *,
        to_stop_columns: tuple[int, ...],
        to_target_columns: tuple[int, ...],
        stop_points: float,
        target_points: float,
    ) -> np.ndarray:
        stop_scale = self._feature_scale_to_stop(stop_points)
        target_scale = self._feature_scale_to_target(target_points)
        if stop_scale == 1.0 and target_scale == 1.0:
            return values
        scaled = values.astype(np.float32, copy=True)
        if stop_scale != 1.0:
            for column in to_stop_columns:
                scaled[column] *= stop_scale
        if target_scale != 1.0:
            for column in to_target_columns:
                scaled[column] *= target_scale
        return scaled

    def _indicator_value_for_envelope(self, index: int, name: str, *, stop_points: float, target_points: float) -> float:
        value = self._indicator_value(index, name)
        if name.endswith("_to_stop"):
            value *= self._feature_scale_to_stop(stop_points)
        elif name.endswith("_to_target"):
            value *= self._feature_scale_to_target(target_points)
        return float(value)

    def _micro_value_for_envelope(self, index: int, name: str, *, stop_points: float, target_points: float) -> float:
        value = self._micro_value(index, name)
        if name.endswith("_to_stop"):
            value *= self._feature_scale_to_stop(stop_points)
        elif name.endswith("_to_target"):
            value *= self._feature_scale_to_target(target_points)
        return float(value)

    def _drawdown_scale_multiplier(self, closes: list[dict[str, Any]]) -> float:
        stop_values = [
            float(event["stop_points"])
            for event in closes
            if float(event.get("stop_points", 0.0)) > 0.0
        ]
        stop_values.extend(
            self._slot_stop_points(slot)
            for slot in self.positions
            if slot.is_open
        )
        if not stop_values:
            return 1.0
        effective_stop = float(np.mean(stop_values))
        return self._feature_scale_to_stop(effective_stop)

    def _execution_open_price(self, index: int) -> float:
        # Market geometry must stay side-neutral. Synthetic execution cost is
        # charged exactly once when the trade realizes in ``_close_slot``.
        return float(self.bundle["open"][index])

    def _point_value_usd(self) -> float:
        return self.config.usd_per_point_at_base_lot

    def _indicator_value(self, index: int, name: str) -> float:
        if bool(self.config.raw_account_zero_spread) and name == "spread_z60":
            return 0.0
        column = self._indicator_index.get(name)
        if column is None:
            return 0.0
        return float(self.bundle["indicator_features"][index, column])

    def _micro_value(self, index: int, name: str) -> float:
        if bool(self.config.raw_account_zero_spread) and name == "spread_to_stop":
            return 0.0
        column = self._micro_index.get(name)
        if column is None:
            return 0.0
        return float(self.bundle["micro_features"][index, column])

    def _split_indicator_median(self, name: str) -> float:
        if name not in self._indicator_index:
            return 0.0
        values = np.asarray(self.bundle["indicator_features"][:, self._indicator_index[name]], dtype=np.float32)
        train_start, train_end = self.metadata.get("split_ranges", {}).get("train", (0, len(values)))
        train_start = max(int(train_start), 0)
        train_end = min(max(int(train_end), train_start), len(values))
        train_mask = np.asarray(self.valid_mask[train_start:train_end], dtype=bool)
        data = values[train_start:train_end][train_mask]
        if data.size == 0:
            data = values
        return float(np.nanmedian(data))

    def _refresh_market_derived_arrays(self) -> None:
        """Rebuild causal arrays that depend on the currently attached OHLC."""
        self._long_htf_h4_delta_arr = self._past_delta_array(self._close_arr, 48)
        self._long_htf_d1_delta_arr = self._past_delta_array(self._close_arr, 288)
        long_htf_sma192 = self._rolling_mean_array(self._close_arr, 192)
        long_htf_sma576 = self._rolling_mean_array(self._close_arr, 576)
        close_values = np.asarray(self._close_arr, dtype=np.float64)
        self._long_htf_sma_gap_arr = close_values - long_htf_sma192
        self._long_htf_sma_slope_arr = long_htf_sma192 - long_htf_sma576

    @staticmethod
    def _rolling_mean_array(values: np.ndarray, window: int) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        out = np.full(values.shape, np.nan, dtype=np.float64)
        if window <= 1:
            return values.copy()
        if values.size < window:
            return out
        csum = np.cumsum(np.insert(values, 0, 0.0))
        out[window - 1 :] = (csum[window:] - csum[:-window]) / float(window)
        return out

    @staticmethod
    def _past_delta_array(values: np.ndarray, bars: int) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        out = np.full(values.shape, np.nan, dtype=np.float64)
        if bars <= 0 or values.size <= bars:
            return out
        out[bars:] = values[bars:] - values[:-bars]
        return out

    def _long_breakout_htf_trend_pass(self, index: int) -> tuple[bool, dict[str, float]]:
        h4_delta = float(self._long_htf_h4_delta_arr[index])
        d1_delta = float(self._long_htf_d1_delta_arr[index])
        sma_gap = float(self._long_htf_sma_gap_arr[index])
        sma_slope = float(self._long_htf_sma_slope_arr[index])
        breakout240 = self._indicator_value(index, "breakout_pressure_240")
        htf_up = (
            np.isfinite(h4_delta)
            and np.isfinite(d1_delta)
            and h4_delta > float(self.config.entry_long_breakout_htf_h4_delta_min_points)
            and d1_delta > float(self.config.entry_long_breakout_htf_d1_delta_min_points)
        )
        slow_sma_up = (
            np.isfinite(sma_gap)
            and np.isfinite(sma_slope)
            and sma_gap > float(self.config.entry_long_breakout_htf_sma_gap_min_points)
            and sma_slope > float(self.config.entry_long_breakout_htf_sma_slope_min_points)
        )
        breakout_ok = breakout240 > float(self.config.entry_long_breakout_htf_breakout240_min)
        return bool((htf_up or slow_sma_up) and breakout_ok), {
            "long_htf_h4_delta": h4_delta if np.isfinite(h4_delta) else 0.0,
            "long_htf_d1_delta": d1_delta if np.isfinite(d1_delta) else 0.0,
            "long_htf_sma_gap": sma_gap if np.isfinite(sma_gap) else 0.0,
            "long_htf_sma_slope": sma_slope if np.isfinite(sma_slope) else 0.0,
            "long_htf_breakout240": float(breakout240),
            "long_htf_up": float(htf_up),
            "long_slow_sma_up": float(slow_sma_up),
            "long_htf_breakout_ok": float(breakout_ok),
        }

    def _entry_semantic_index(self, label: str) -> int:
        return int(self._entry_label_index[label])

    def _management_semantic_index(self, label: str) -> int:
        return int(self._management_label_index[label])

    def _has_entry_runtime_features(self) -> bool:
        if bool(self.config.session_breakdown_setup_enabled):
            return self._session_breakdown_signals is not None
        required_micro = set(ENTRY_RUNTIME_REQUIRED_MICRO)
        if bool(self.config.raw_account_zero_spread):
            required_micro.discard("spread_to_stop")
        return ENTRY_RUNTIME_REQUIRED_INDICATORS.issubset(
            self._indicator_index
        ) and required_micro.issubset(self._micro_index)

    def _has_management_runtime_features(self) -> bool:
        return MANAGEMENT_RUNTIME_REQUIRED_INDICATORS.issubset(self._indicator_index)

    def _advance_session_breakdown_reentry(self, index: int) -> bool:
        signals = self._session_breakdown_signals
        spec = self._session_breakdown_spec
        if (
            not bool(getattr(self.config, "session_breakdown_reentry_enabled", False))
            or signals is None
            or spec is None
        ):
            return False
        return advance_session_breakdown_reentry(
            self._session_breakdown_reentry_state,
            index=int(index),
            open_price=self._open_arr,
            high=self._high_arr,
            low=self._low_arr,
            close=self._close_arr,
            segment_id=self.bundle["segment_id"],
            valid_mask=self.valid_mask,
            local_minute=signals.local_minute,
            local_day=signals.local_day,
            start_minute=int(spec.start_minute),
            range_minutes=int(spec.range_minutes),
            depth_atr=float(getattr(self.config, "session_breakdown_reentry_depth_atr", 0.50)),
            reentry_end_minutes=int(
                getattr(self.config, "session_breakdown_reentry_end_minutes", 210)
            ),
            wait_bars_after_exit=int(
                getattr(self.config, "session_breakdown_reentry_wait_bars_after_exit", 3)
            ),
            max_entries_per_day=int(
                getattr(self.config, "session_breakdown_max_entries_per_day", 2)
            ),
            max_search_bars=96,
        )

    def _session_breakdown_signal_for_side(self, side: int, index: int) -> dict[str, Any]:
        no_edge = self._entry_semantic_index("no_edge")
        signals = self._session_breakdown_signals
        if signals is None or side > 0:
            return {
                "semantic_target": no_edge,
                "quality_score": -1.0,
                "required_floor": 0.0,
                "actionable": False,
                "entry_allowed": False,
                "discovery": False,
                "blocked_reason": "session_setup_short_only" if side > 0 else "session_setup_unavailable",
                "teacher_setup": None,
                "teacher_tier": None,
            }
        if bool(signals.signal_mask[int(index)]):
            return {
                "semantic_target": self._entry_semantic_index("breakout_expansion"),
                "quality_score": 1.0,
                "required_floor": 0.0,
                "actionable": True,
                "entry_allowed": True,
                "discovery": False,
                "blocked_reason": None,
                "teacher_setup": "ny_opening_range_breakdown",
                "teacher_tier": "initial_break",
                **signals.details(int(index)),
            }
        if self._advance_session_breakdown_reentry(int(index)):
            state = self._session_breakdown_reentry_state
            return {
                "semantic_target": self._entry_semantic_index("breakout_expansion"),
                "quality_score": 1.0,
                "required_floor": 0.0,
                "actionable": True,
                "entry_allowed": True,
                "discovery": False,
                "blocked_reason": None,
                "teacher_setup": "ny_post_exit_pullback_rebreak",
                "teacher_tier": "post_exit_reentry",
                "signal": True,
                "local_minute": int(signals.local_minute[int(index)]),
                "local_day": int(signals.local_day[int(index)]),
                "opening_range_low": float(state.opening_range_low),
                "opening_range_high": float(state.opening_range_high),
                "h4_delta": float(signals.h4_delta[int(index)]),
                "d1_delta": float(signals.d1_delta[int(index)]),
                "sma_fast": float(signals.sma_fast[int(index)]),
                "sma_slow": float(signals.sma_slow[int(index)]),
                "stop_points": float(signals.stop_points[int(index)]),
                "tier_a_signal_index": int(state.tier_a_signal_index),
                "tier_a_exit_index": int(state.tier_a_exit_index),
                "pullback_index": int(state.pullback_index),
            }
        if (
            bool(getattr(self.config, "session_breakdown_discovery_enabled", False))
            and bool(self._session_breakdown_discovery_mask[int(index)])
        ):
            allowed, blocked_reason = session_breakdown_discovery_entry_allowed(
                self._session_breakdown_discovery_state,
                local_day=int(signals.local_day[int(index)]),
                index=int(index),
                max_entries_per_day=int(
                    self.config.session_breakdown_discovery_max_entries_per_day
                ),
                min_entry_gap_bars=int(
                    self.config.session_breakdown_discovery_min_entry_gap_bars
                ),
            )
            return {
                # Discovery is deliberately not a positive supervision label.
                "semantic_target": no_edge,
                "quality_score": 0.0,
                "required_floor": 0.0,
                "actionable": False,
                "entry_allowed": bool(allowed),
                "discovery": True,
                "discovery_event": bool(
                    self._session_breakdown_discovery_event_mask[int(index)]
                ),
                "blocked_reason": blocked_reason,
                "teacher_setup": None,
                "teacher_tier": None,
                "local_minute": int(signals.local_minute[int(index)]),
                "local_day": int(signals.local_day[int(index)]),
                "stop_points": float(signals.stop_points[int(index)]),
            }
        return {
            "semantic_target": no_edge,
            "quality_score": -1.0,
            "required_floor": 0.0,
            "actionable": False,
            "entry_allowed": False,
            "discovery": False,
            "blocked_reason": "outside_session_teacher_signal",
            "teacher_setup": None,
            "teacher_tier": None,
            "reentry_phase": self._session_breakdown_reentry_state.phase,
        }

    def _entry_signal_for_side(self, side: int, index: int) -> dict[str, Any]:
        self._ensure_decision_cache_index(index)
        cached_signal = self._decision_cache_long_signal if side > 0 else self._decision_cache_short_signal
        if cached_signal is not None:
            return cached_signal
        no_edge = self._entry_semantic_index("no_edge")
        if bool(self.config.session_breakdown_setup_enabled):
            signal = self._session_breakdown_signal_for_side(side, index)
            if side > 0:
                self._decision_cache_long_signal = signal
            else:
                self._decision_cache_short_signal = signal
            return signal
        if not self._has_entry_runtime_features():
            missing_indicators = sorted(ENTRY_RUNTIME_REQUIRED_INDICATORS.difference(self._indicator_index))
            required_micro = set(ENTRY_RUNTIME_REQUIRED_MICRO)
            if bool(self.config.raw_account_zero_spread):
                required_micro.discard("spread_to_stop")
            missing_micro = sorted(required_micro.difference(self._micro_index))
            signal = {
                "semantic_target": no_edge,
                "quality_score": -1.0,
                "required_floor": float(self.config.entry_quality_floor),
                "actionable": False,
                "blocked_reason": "missing_runtime_features",
                "missing_runtime_indicators": missing_indicators,
                "missing_runtime_micro": missing_micro,
            }
            if side > 0:
                self._decision_cache_long_signal = signal
            else:
                self._decision_cache_short_signal = signal
            return signal
        entry_stop_points, entry_target_points, _ = self._effective_envelope_points(index)
        price_to_ema20 = self._indicator_value(index, "price_to_ema20")
        price_to_ema50 = self._indicator_value(index, "price_to_ema50")
        ema_gap_20_50 = self._indicator_value(index, "ema_gap_20_50")
        ema_gap_50_200 = self._indicator_value(index, "ema_gap_50_200")
        ema_slope_20 = self._indicator_value(index, "ema_slope_20")
        efficiency_ratio_120 = self._indicator_value(index, "efficiency_ratio_120")
        directional_persistence_30 = self._indicator_value(index, "directional_persistence_30")
        breakout_pressure_60 = self._indicator_value(index, "breakout_pressure_60")
        rejection_pressure_10 = self._indicator_value(index, "rejection_pressure_10")
        bearish_rejection_10 = self._indicator_value(index, "bearish_rejection_10")
        rsi14_centered = self._indicator_value(index, "rsi14_centered")
        session_position = self._indicator_value(index, "session_position")
        bollinger_bandwidth_20 = self._indicator_value(index, "bollinger_bandwidth_20")
        atr14_to_stop = self._indicator_value_for_envelope(
            index,
            "atr14_to_stop",
            stop_points=entry_stop_points,
            target_points=entry_target_points,
        )
        close_location_value = self._micro_value(index, "close_location_value")
        range_to_atr = self._micro_value(index, "range_to_atr")
        spread_to_stop = self._micro_value_for_envelope(
            index,
            "spread_to_stop",
            stop_points=entry_stop_points,
            target_points=entry_target_points,
        )

        signed_price_to_ema20 = side * price_to_ema20
        signed_price_to_ema50 = side * price_to_ema50
        signed_ema_gap_20_50 = side * ema_gap_20_50
        signed_ema_gap_50_200 = side * ema_gap_50_200
        signed_ema_slope_20 = side * ema_slope_20
        signed_persistence_30 = side * directional_persistence_30
        signed_breakout_pressure_60 = side * breakout_pressure_60
        signed_close_location = side * close_location_value
        signed_rsi14_centered = side * rsi14_centered

        trend_gap_20_50 = 0.20 if side > 0 else 0.24
        trend_gap_50_200 = 0.12 if side > 0 else 0.16
        trend_slope_20 = 0.02 if side > 0 else 0.03
        trend_efficiency = 0.16 if side > 0 else 0.20
        breakout_pressure_threshold = 0.55 if side > 0 else 0.65
        breakout_close_location_threshold = 0.30 if side > 0 else 0.38
        pullback_price_to_ema20_threshold = -0.10 if side > 0 else -0.14
        pullback_price_to_ema50_threshold = -1.25 if side > 0 else -1.10
        pullback_rsi_threshold = 0.10 if side > 0 else 0.05
        continuation_persistence_threshold = 0.16 if side > 0 else 0.22
        reversal_session_threshold = 0.25 if side > 0 else 0.78
        range_session_threshold = 0.30 if side > 0 else 0.78

        trend = (
            (signed_ema_gap_20_50 > trend_gap_20_50)
            and (signed_ema_gap_50_200 > trend_gap_50_200)
            and (signed_ema_slope_20 > trend_slope_20)
            and (efficiency_ratio_120 > trend_efficiency)
        )
        breakout = (
            (signed_breakout_pressure_60 > breakout_pressure_threshold)
            and (signed_close_location > breakout_close_location_threshold)
            and (range_to_atr > 0.80)
        )
        pullback = (
            trend
            and (signed_price_to_ema20 < pullback_price_to_ema20_threshold)
            and (signed_price_to_ema50 > pullback_price_to_ema50_threshold)
            and (signed_rsi14_centered < pullback_rsi_threshold)
        )
        continuation = trend and (signed_persistence_30 > continuation_persistence_threshold)
        reversal = (
            (rejection_pressure_10 > 0.18)
            and (session_position < reversal_session_threshold)
            and (rsi14_centered < -0.20)
            if side > 0
            else (bearish_rejection_10 > 0.18)
            and (session_position > reversal_session_threshold)
            and (rsi14_centered > 0.20)
        )
        range_reversion = (
            (efficiency_ratio_120 < 0.12)
            and (bollinger_bandwidth_20 < self._median_bandwidth_20)
            and (session_position < range_session_threshold if side > 0 else session_position > range_session_threshold)
        )

        best_score = -0.12
        best_label = no_edge

        def consider(label: str, score: float) -> None:
            nonlocal best_label, best_score
            if score > best_score:
                best_label = self._entry_semantic_index(label)
                best_score = score

        if breakout:
            consider(
                "breakout_expansion",
                0.36
                + 0.18 * min(max(signed_breakout_pressure_60 - 0.55, 0.0), 0.60)
                + 0.10 * min(max(range_to_atr - 0.80, 0.0), 0.80)
                + 0.10 * min(max(signed_close_location - 0.30, 0.0), 0.70),
            )
        if side > 0 and pullback:
            consider(
                "trend_pullback",
                0.28
                + 0.16 * min(max(-signed_price_to_ema20 - 0.10, 0.0), 0.80)
                + 0.10 * min(max(signed_ema_gap_20_50 - 0.20, 0.0), 0.60)
                + 0.06 * min(max(0.10 - signed_rsi14_centered, 0.0), 0.50),
            )
        if side > 0 and continuation:
            consider(
                "continuation_momentum",
                0.24
                + 0.14 * min(max(signed_persistence_30 - 0.16, 0.0), 0.60)
                + 0.10 * min(max(signed_breakout_pressure_60, 0.0), 0.60)
                + 0.06 * min(max(signed_ema_gap_20_50 - 0.20, 0.0), 0.60),
            )
        if reversal:
            consider(
                "reversal_rejection",
                0.26
                + 0.16 * min(max((rejection_pressure_10 if side > 0 else bearish_rejection_10) - 0.18, 0.0), 0.60)
                + 0.10 * min(max(abs(rsi14_centered) - 0.20, 0.0), 0.60)
                + 0.06 * min(max(0.25 - session_position, 0.0), 0.25)
                if side > 0
                else 0.26
                + 0.16 * min(max(bearish_rejection_10 - 0.18, 0.0), 0.60)
                + 0.10 * min(max(abs(rsi14_centered) - 0.20, 0.0), 0.60)
                + 0.06 * min(max(session_position - 0.75, 0.0), 0.25),
            )
        if side > 0 and range_reversion:
            consider(
                "range_reversion",
                0.18
                + 0.18 * min(max(0.12 - efficiency_ratio_120, 0.0), 0.12)
                + 0.08 * min(max(self._median_bandwidth_20 - bollinger_bandwidth_20, 0.0), self._median_bandwidth_20),
            )

        spread_penalty = max(spread_to_stop - 3.0, 0.0) * 0.015
        atr_penalty = max(atr14_to_stop - 0.40, 0.0) * 0.10
        regime_bias = 0.65 * ema_gap_50_200 + 0.35 * ema_gap_20_50 + 0.20 * ema_slope_20
        regime_adjustment = 0.0
        required_floor = self.config.entry_long_quality_floor if side > 0 else self.config.entry_short_quality_floor
        breakout_label = self._entry_semantic_index("breakout_expansion")
        reversal_label = self._entry_semantic_index("reversal_rejection")
        range_label = self._entry_semantic_index("range_reversion")
        trend_pullback_label = self._entry_semantic_index("trend_pullback")

        if side > 0 and best_label == trend_pullback_label:
            # Run18 D1: trend_pullback|long was the largest single PnL leak in
            # Run17 (PF 0.67, -1174 USD over 614 trades). Apply a tighter floor
            # only on this slice to cut the weak tail without touching other
            # long entries.
            required_floor = max(
                required_floor, self.config.entry_long_trend_pullback_quality_floor
            )

        if side > 0:
            regime_adjustment += self.config.entry_long_regime_bonus_scale * min(max(regime_bias - 0.05, 0.0), 0.80)
            regime_adjustment -= 0.05 * min(max(-regime_bias - 0.10, 0.0), 0.60)
        else:
            regime_adjustment += 0.04 * min(max(-regime_bias - 0.12, 0.0), 0.80)
            regime_adjustment -= self.config.entry_short_regime_penalty_scale * min(max(regime_bias + 0.02, 0.0), 0.80)
            if not breakout and not reversal and session_position < 0.45:
                regime_adjustment -= self.config.entry_short_early_session_penalty
            if best_label not in (breakout_label, reversal_label):
                regime_adjustment -= 0.10
                required_floor += 0.06

        quality_score = float(
            np.clip(best_score + regime_adjustment - min(spread_penalty + atr_penalty, 0.18), -1.0, 1.0)
        )
        penalty_total = float(min(spread_penalty + atr_penalty, 0.18))
        actionable = best_label != no_edge and quality_score >= required_floor
        blocked_reason = ""
        if (
            side < 0
            and best_label == breakout_label
            and bool(self.config.entry_short_breakout_quality_band_filter_enabled)
        ):
            short_bands = (
                (
                    "low",
                    float(self.config.entry_short_breakout_quality_reject_low_min),
                    float(self.config.entry_short_breakout_quality_reject_low_max),
                ),
                (
                    "mid",
                    float(self.config.entry_short_breakout_quality_reject_mid_min),
                    float(self.config.entry_short_breakout_quality_reject_mid_max),
                ),
                (
                    "high",
                    float(self.config.entry_short_breakout_quality_reject_high_min),
                    float(self.config.entry_short_breakout_quality_reject_high_max),
                ),
                (
                    "top",
                    float(self.config.entry_short_breakout_quality_reject_top_min),
                    float(self.config.entry_short_breakout_quality_reject_top_max),
                ),
            )
            for band_name, band_min, band_max in short_bands:
                if band_min < band_max and band_min <= quality_score < band_max:
                    actionable = False
                    blocked_reason = f"short_breakout_quality_band_{band_name}"
                    break
        if (
            side > 0
            and best_label == breakout_label
            and bool(self.config.entry_long_breakout_quality_band_filter_enabled)
        ):
            long_bands = (
                (
                    "low",
                    float(self.config.entry_long_breakout_quality_reject_low_min),
                    float(self.config.entry_long_breakout_quality_reject_low_max),
                ),
                (
                    "mid",
                    float(self.config.entry_long_breakout_quality_reject_mid_min),
                    float(self.config.entry_long_breakout_quality_reject_mid_max),
                ),
                (
                    "high",
                    float(self.config.entry_long_breakout_quality_reject_high_min),
                    float(self.config.entry_long_breakout_quality_reject_high_max),
                ),
                (
                    "top",
                    float(self.config.entry_long_breakout_quality_reject_top_min),
                    float(self.config.entry_long_breakout_quality_reject_top_max),
                ),
            )
            for band_name, band_min, band_max in long_bands:
                if band_min < band_max and band_min <= quality_score < band_max:
                    actionable = False
                    blocked_reason = f"long_breakout_quality_band_{band_name}"
                    break
        long_htf_details: dict[str, float] = {}
        if (
            side > 0
            and best_label == breakout_label
            and bool(self.config.entry_long_breakout_htf_trend_filter_enabled)
        ):
            long_htf_pass, long_htf_details = self._long_breakout_htf_trend_pass(index)
            if actionable and not long_htf_pass:
                actionable = False
                blocked_reason = "long_breakout_htf_trend_filter"
        if (
            side > 0
            and best_label == range_label
            and bool(self.config.entry_long_range_quality_band_filter_enabled)
        ):
            range_bands = (
                (
                    "low",
                    float(self.config.entry_long_range_quality_reject_low_min),
                    float(self.config.entry_long_range_quality_reject_low_max),
                ),
                (
                    "mid",
                    float(self.config.entry_long_range_quality_reject_mid_min),
                    float(self.config.entry_long_range_quality_reject_mid_max),
                ),
            )
            for band_name, band_min, band_max in range_bands:
                if band_min < band_max and band_min <= quality_score < band_max:
                    actionable = False
                    blocked_reason = f"long_range_quality_band_{band_name}"
                    break
        # Run20 M2: side-specific semantic disable list. When the winning
        # semantic is on the disable list for this side, the combination is
        # rejected outright regardless of quality. Used to drop
        # trend_pullback|long whose PF stayed at 0.70 even after the Run18
        # floor 0.50 (D1).
        disabled_semantics = (
            self.config.entry_long_disabled_semantics
            if side > 0
            else self.config.entry_short_disabled_semantics
        )
        disabled_label_indices = {
            self._entry_semantic_index(label)
            for label in disabled_semantics
            if label in self._entry_label_index
        }
        if int(best_label) in disabled_label_indices:
            actionable = False
            blocked_reason = blocked_reason or "semantic_disabled"
        if not self._entry_side_allowed_by_filter(side):
            actionable = False
            blocked_reason = "side_filter"
        signal = {
            "semantic_target": int(best_label),
            "quality_score": quality_score,
            "actionable": actionable,
            "required_floor": float(required_floor),
            "best_score": float(best_score),
            "regime_adjustment": float(regime_adjustment),
            "spread_to_stop": float(spread_to_stop),
            "spread_penalty": float(spread_penalty),
            "atr14_to_stop": float(atr14_to_stop),
            "atr_penalty": float(atr_penalty),
            "penalty_total": penalty_total,
            "envelope_stop_points": float(entry_stop_points),
            "envelope_target_points": float(entry_target_points),
        }
        if long_htf_details:
            signal.update(long_htf_details)
        if blocked_reason:
            signal["blocked_reason"] = blocked_reason
        if side > 0:
            self._decision_cache_long_signal = signal
        else:
            self._decision_cache_short_signal = signal
        return signal

    def _entry_quality_for_side(self, side: int, index: int) -> float:
        return float(self._entry_signal_for_side(side, index)["quality_score"])

    def _entry_target_for_side(self, side: int, index: int) -> int:
        return int(self._entry_signal_for_side(side, index)["semantic_target"])

    def _entry_side_is_actionable(self, side: int, index: int) -> bool:
        return bool(self._entry_signal_for_side(side, index)["actionable"])

    def _entry_side_is_allowed_by_signal(self, side: int, index: int) -> bool:
        signal = self._entry_signal_for_side(side, index)
        return bool(signal.get("entry_allowed", signal.get("actionable", False)))

    def _entry_side_allowed_by_filter(self, side: int) -> bool:
        return self._entry_side_filter == "both" or (
            self._entry_side_filter == "long"
        ) == (int(side) > 0)

    def _entry_operational_target(self, index: int) -> int:
        target = self._entry_opportunity_target(index)
        target_side = -1 if target == 0 else (1 if target == 2 else None)
        if target_side is None:
            return 1
        if self._first_eligible_slot(side=target_side, index=index) is None:
            return 1
        return target

    def _entry_opportunity_target(self, index: int) -> int:
        """Market-opportunity entry target, independent of slot availability.

        Execution still requires a free slot through ``_action_masks``. This
        target is for supervised learning: the entry head should learn where an
        entry exists even when both live slots are already occupied.
        """
        long_score = self._entry_quality_for_side(1, index)
        short_score = self._entry_quality_for_side(-1, index)
        long_ok = self._entry_side_is_actionable(1, index)
        short_ok = self._entry_side_is_actionable(-1, index)
        if long_ok and (not short_ok or long_score >= short_score + self.config.entry_quality_margin):
            return 2
        if short_ok and (not long_ok or short_score >= long_score + self.config.entry_short_quality_margin):
            return 0
        return 1

    def _maybe_defer_take_profit_extension(
        self,
        slot: PositionSlot,
        index: int,
        *,
        subtype: str,
        pnl_points: float,
        pnl_target_ratio: float,
        mfe_target_ratio: float,
        retained_mfe_ratio: float,
    ) -> bool:
        """Run78 selective take-profit extension.

        This is intentionally narrow: only low-priority positive close subtypes
        call it after stop/regime checks have already had a chance to fire.
        """
        if not bool(self.config.management_tp_extension_enabled):
            return False
        if subtype not in {"win_guard_take_profit", "long_activity_take_profit"}:
            return False
        if pnl_points <= 0.0:
            return False
        if slot.hold_bars < int(self.config.management_tp_extension_min_hold_bars):
            return False
        if slot.hold_bars >= int(self.config.management_tp_extension_max_hold_bars):
            return False
        if pnl_target_ratio >= float(self.config.management_take_profit_hard_pnl_to_target):
            return False
        if mfe_target_ratio < float(self.config.management_tp_extension_min_mfe_to_target):
            return False
        if pnl_target_ratio < float(self.config.management_tp_extension_min_pnl_to_target):
            return False
        if retained_mfe_ratio < float(self.config.management_tp_extension_min_retained_mfe):
            return False

        slot.tp_extension_defer_count += 1
        if slot.tp_extension_first_defer_bar < 0:
            slot.tp_extension_first_defer_bar = int(index)
            slot.tp_extension_first_subtype = subtype
            slot.tp_extension_first_pnl_points = float(pnl_points)
            slot.tp_extension_first_mfe_points = float(slot.mfe_points)
        slot.tp_extension_last_defer_bar = int(index)
        slot.tp_extension_last_subtype = subtype
        slot.tp_extension_max_pnl_points = max(float(slot.tp_extension_max_pnl_points), float(pnl_points))
        slot.tp_extension_max_mfe_points = max(float(slot.tp_extension_max_mfe_points), float(slot.mfe_points))
        return True

    def _management_target_for_slot(self, slot: PositionSlot, index: int, current_price: float | None = None) -> int:
        no_exit = len(self.metadata["labels"]["management_semantic"]) - 1
        slot.pending_management_subtype = None
        if not slot.is_open:
            return no_exit
        price = float(self.bundle["close"][index]) if current_price is None else current_price
        pnl_points = ((price - slot.entry_price) / self.config.point_size) * slot.side
        stop_points = self._slot_stop_points(slot)
        target_points = self._slot_target_points(slot)
        price_to_ema20 = self._indicator_value(index, "price_to_ema20")
        ema_gap_20_50 = self._indicator_value(index, "ema_gap_20_50")
        ema_gap_50_200 = self._indicator_value(index, "ema_gap_50_200")
        directional_persistence_30 = self._indicator_value(index, "directional_persistence_30")
        breakout_pressure_60 = self._indicator_value(index, "breakout_pressure_60")
        rsi14_centered = self._indicator_value(index, "rsi14_centered")
        bearish_rejection_10 = self._indicator_value(index, "bearish_rejection_10")
        rejection_pressure_10 = self._indicator_value(index, "rejection_pressure_10")
        atr14_to_stop = self._indicator_value_for_envelope(
            index,
            "atr14_to_stop",
            stop_points=stop_points,
            target_points=target_points,
        )
        post_gap_cooldown = self._indicator_value(index, "post_gap_cooldown")
        efficiency_ratio_30 = self._indicator_value(index, "efficiency_ratio_30")
        realized_vol_60_to_stop = self._indicator_value_for_envelope(
            index,
            "realized_vol_60_to_stop",
            stop_points=stop_points,
            target_points=target_points,
        )
        pnl_target_ratio = pnl_points / target_points
        mfe_target_ratio = slot.mfe_points / target_points
        retained_mfe_ratio = pnl_points / max(slot.mfe_points, 1e-6) if slot.mfe_points > 0.0 else 1.0

        if slot.side > 0:
            tp_min_hold_bars = self.config.management_take_profit_min_hold_bars
            tp_hard_pnl_to_target = self.config.management_take_profit_hard_pnl_to_target
            tp_soft_pnl_to_target = self.config.management_take_profit_soft_pnl_to_target
            tp_soft_mfe_to_target = self.config.management_take_profit_soft_mfe_to_target
            tp_retrace_fraction = self.config.management_take_profit_retrace_fraction
            regime_flip_min_hold_bars = self.config.management_regime_flip_min_hold_bars
            regime_flip_min_pnl_to_target = self.config.management_regime_flip_min_pnl_to_target
            regime_flip_min_mfe_to_target = self.config.management_regime_flip_min_mfe_to_target
            time_decay_min_bars = self.config.management_time_decay_min_bars
            time_decay_max_abs_pnl_to_stop = self.config.management_time_decay_max_abs_pnl_to_stop
            time_decay_max_mfe_to_target = self.config.management_time_decay_max_mfe_to_target
        else:
            tp_min_hold_bars = max(self.config.barrier_grace_bars + 1, 10)
            tp_hard_pnl_to_target = 0.60
            tp_soft_pnl_to_target = 0.32
            tp_soft_mfe_to_target = 0.42
            tp_retrace_fraction = 0.82
            regime_flip_min_hold_bars = 8
            regime_flip_min_pnl_to_target = 0.12
            regime_flip_min_mfe_to_target = 0.18
            time_decay_min_bars = 180
            time_decay_max_abs_pnl_to_stop = 0.10
            time_decay_max_mfe_to_target = 0.10

        if (
            slot.hold_bars >= int(self.config.management_risk_cut_min_hold_bars)
            and pnl_points
            <= float(self.config.management_risk_cut_max_pnl_to_stop) * stop_points
            and atr14_to_stop > float(self.config.management_risk_cut_min_atr_to_stop)
            and post_gap_cooldown > 0.0
        ):
            return self._management_semantic_index("risk_cut")

        if slot.hold_bars >= max(self.config.barrier_grace_bars + 1, 2):
            if (
                slot.side > 0
                and slot.hold_bars >= tp_min_hold_bars
                and pnl_target_ratio >= tp_hard_pnl_to_target
            ):
                if price_to_ema20 > 1.30 or rsi14_centered > 0.36 or bearish_rejection_10 > 0.14 or breakout_pressure_60 < -0.18:
                    return self._management_semantic_index("take_profit")
            if (
                slot.side < 0
                and slot.hold_bars >= tp_min_hold_bars
                and pnl_target_ratio >= tp_hard_pnl_to_target
            ):
                if price_to_ema20 < -1.30 or rsi14_centered < -0.36 or rejection_pressure_10 > 0.14 or breakout_pressure_60 > 0.18:
                    return self._management_semantic_index("take_profit")
            if (
                slot.hold_bars >= tp_min_hold_bars
                and mfe_target_ratio >= tp_soft_mfe_to_target
                and pnl_target_ratio >= tp_soft_pnl_to_target
                and retained_mfe_ratio <= tp_retrace_fraction
                and (
                    abs(price_to_ema20) > 1.0
                    or abs(rsi14_centered) > 0.22
                    or breakout_pressure_60 < -0.10
                    or breakout_pressure_60 > 0.10
                    or bearish_rejection_10 > 0.08
                    or rejection_pressure_10 > 0.08
                )
            ):
                return self._management_semantic_index("take_profit")
            if slot.side > 0 and pnl_points <= -(0.50 * stop_points):
                if (
                    (ema_gap_20_50 < -0.08 and directional_persistence_30 < -0.10)
                    or (ema_gap_20_50 < -0.06 and breakout_pressure_60 < -0.20)
                ):
                    return self._management_semantic_index("stop_out")
            if slot.side < 0 and pnl_points <= -(0.60 * stop_points):
                if ema_gap_20_50 > 0.10 and directional_persistence_30 > 0.12:
                    return self._management_semantic_index("stop_out")
            if (
                slot.side > 0
                and slot.hold_bars >= regime_flip_min_hold_bars
                and pnl_points > 0.0
                and pnl_target_ratio >= regime_flip_min_pnl_to_target
                and mfe_target_ratio >= regime_flip_min_mfe_to_target
            ):
                if ema_gap_20_50 < -0.14 and ema_gap_50_200 < -0.05 and breakout_pressure_60 < -0.18:
                    return self._management_semantic_index("regime_flip")
            if (
                slot.side < 0
                and slot.hold_bars >= regime_flip_min_hold_bars
                and pnl_points > 0.0
                and pnl_target_ratio >= regime_flip_min_pnl_to_target
                and mfe_target_ratio >= regime_flip_min_mfe_to_target
            ):
                if ema_gap_20_50 > 0.14 and ema_gap_50_200 > 0.05 and breakout_pressure_60 > 0.18:
                    return self._management_semantic_index("regime_flip")

            if bool(self.config.management_win_guard_enabled):
                adverse_pressure = float(self.config.management_win_guard_adverse_pressure)
                if slot.side > 0:
                    adverse_signal = (
                        breakout_pressure_60 < -adverse_pressure
                        or bearish_rejection_10 > adverse_pressure
                        or (ema_gap_20_50 < -0.06 and directional_persistence_30 < -0.05)
                    )
                else:
                    adverse_signal = (
                        breakout_pressure_60 > adverse_pressure
                        or rejection_pressure_10 > adverse_pressure
                        or (ema_gap_20_50 > 0.06 and directional_persistence_30 > 0.05)
                    )
                if (
                    adverse_signal
                    and slot.hold_bars >= int(self.config.management_win_guard_min_hold_bars)
                    and mfe_target_ratio >= float(self.config.management_win_guard_min_mfe_to_target)
                    and pnl_target_ratio >= float(self.config.management_win_guard_min_pnl_to_target)
                    and retained_mfe_ratio <= float(self.config.management_win_guard_max_pnl_to_mfe)
                ):
                    subtype = "win_guard_take_profit"
                    if self._maybe_defer_take_profit_extension(
                        slot,
                        index,
                        subtype=subtype,
                        pnl_points=pnl_points,
                        pnl_target_ratio=pnl_target_ratio,
                        mfe_target_ratio=mfe_target_ratio,
                        retained_mfe_ratio=retained_mfe_ratio,
                    ):
                        return no_exit
                    slot.pending_management_subtype = subtype
                    return self._management_semantic_index("take_profit")

            if bool(self.config.management_long_activity_exit_enabled) and slot.side > 0:
                oracle_agreed_long = str(slot.entry_oracle_directional_label) == "long"
                if oracle_agreed_long:
                    activity_min_hold_bars = int(self.config.management_long_activity_oracle_agree_min_hold_bars)
                    activity_min_mfe_to_target = float(
                        self.config.management_long_activity_oracle_agree_min_mfe_to_target
                    )
                    activity_min_pnl_to_target = float(
                        self.config.management_long_activity_oracle_agree_min_pnl_to_target
                    )
                    activity_max_pnl_to_mfe = float(
                        self.config.management_long_activity_oracle_agree_max_pnl_to_mfe
                    )
                    activity_adverse_pressure = float(
                        self.config.management_long_activity_oracle_agree_adverse_pressure
                    )
                else:
                    activity_min_hold_bars = int(self.config.management_long_activity_exit_min_hold_bars)
                    activity_min_mfe_to_target = float(self.config.management_long_activity_exit_min_mfe_to_target)
                    activity_min_pnl_to_target = float(self.config.management_long_activity_exit_min_pnl_to_target)
                    activity_max_pnl_to_mfe = float(self.config.management_long_activity_exit_max_pnl_to_mfe)
                    activity_adverse_pressure = float(self.config.management_long_activity_exit_adverse_pressure)
                activity_adverse_signal = (
                    breakout_pressure_60 < -activity_adverse_pressure
                    or bearish_rejection_10 > activity_adverse_pressure
                    or (ema_gap_20_50 < -0.04 and directional_persistence_30 < -0.04)
                    or retained_mfe_ratio <= activity_max_pnl_to_mfe
                )
                if (
                    activity_adverse_signal
                    and slot.hold_bars >= activity_min_hold_bars
                    and mfe_target_ratio >= activity_min_mfe_to_target
                    and pnl_target_ratio >= activity_min_pnl_to_target
                ):
                    subtype = "long_activity_take_profit"
                    if self._maybe_defer_take_profit_extension(
                        slot,
                        index,
                        subtype=subtype,
                        pnl_points=pnl_points,
                        pnl_target_ratio=pnl_target_ratio,
                        mfe_target_ratio=mfe_target_ratio,
                        retained_mfe_ratio=retained_mfe_ratio,
                    ):
                        return no_exit
                    slot.pending_management_subtype = subtype
                    return self._management_semantic_index("take_profit")

            # Run18 D2 / Run19 dry-run: late-stop giveback gate.
            # Operational path closed too eagerly in Run18 -- regime_flip
            # count doubled while avg PnL halved. Run19 keeps the gate
            # condition wired but routes it into a diagnostic-only counter by
            # default. When ``management_giveback_dry_run=True`` the gate
            # records the hit on the slot (without setting subtype, without
            # returning regime_flip) so trade_close events can carry stats
            # while the policy/target/reward stay untouched.
            if (
                slot.hold_bars >= int(self.config.management_giveback_min_hold_bars)
                and slot.mfe_points >= float(self.config.management_giveback_min_mfe_to_target)
                * target_points
                and slot.mfe_points > 0.0
                and retained_mfe_ratio <= float(self.config.management_giveback_max_pnl_to_mfe)
            ):
                slot.giveback_would_fire_count += 1
                if slot.giveback_first_fire_bar < 0:
                    slot.giveback_first_fire_bar = int(index)
                slot.giveback_last_fire_bar = int(index)
                if not bool(self.config.management_giveback_dry_run):
                    slot.pending_management_subtype = "giveback_close"
                    return self._management_semantic_index("regime_flip")
            if self._score_sft_late_giveback(slot, index, pnl_points):
                slot.pending_management_subtype = "sft_late_giveback_cut"
                return self._management_semantic_index("take_profit")

        if (
            slot.hold_bars >= time_decay_min_bars
            and efficiency_ratio_30 < 0.08
            and realized_vol_60_to_stop < self._median_realized_vol_60_to_stop
            and abs(price_to_ema20) < 0.35
            and abs(pnl_points) < time_decay_max_abs_pnl_to_stop * stop_points
            and mfe_target_ratio < time_decay_max_mfe_to_target
        ):
            return self._management_semantic_index("time_decay")
        return no_exit

    def supervision_targets(self, index: int | None = None) -> dict[str, Any]:
        target_index = self.current_index if index is None else index
        self._ensure_decision_cache_index(target_index)
        if self._decision_cache_supervision is not None:
            return self._decision_cache_supervision
        no_exit = len(self.metadata["labels"]["management_semantic"]) - 1
        management_guidance = self._management_guidance(target_index)
        teacher_label = self._management_teacher_label_for_active_episode(target_index)
        session_teacher_slot = next(
            (slot for slot in self.positions if slot.is_open and bool(slot.teacher_setup)),
            None,
        )
        if (
            teacher_label is None
            and self._management_teacher_labels_enabled
            and self._management_only_enabled
            and self._active_management_only_episode is not None
            and self.positions[0].is_open
        ):
            episode = self._active_management_only_episode
            if int(episode.get("m15_entry_index", -1)) <= int(target_index) < int(episode.get("m15_exit_index", -1)):
                teacher_label = {
                    "management_operational_target": 0,
                    "management_semantic_target": no_exit,
                }
        if (
            session_teacher_slot is not None
            and bool(self.config.session_breakdown_teacher_management_targets)
        ):
            management_target_pos1 = no_exit
            management_target_pos2 = no_exit
            management_operational_target = 0
            management_semantic_target = no_exit
            management_target_slot = 0
            management_close_signal = False
        elif teacher_label is not None:
            teacher_op_target = int(teacher_label["management_operational_target"])
            teacher_sem_target = int(teacher_label["management_semantic_target"])
            teacher_close_signal = teacher_op_target in (1, 2)
            management_target_pos1 = teacher_sem_target if teacher_op_target == 1 else no_exit
            management_target_pos2 = teacher_sem_target if teacher_op_target == 2 else no_exit
            management_operational_target = teacher_op_target
            management_semantic_target = teacher_sem_target
            management_target_slot = teacher_op_target if teacher_close_signal else 0
            management_close_signal = teacher_close_signal
        else:
            management_target_pos1 = (
                self._effective_management_target(self.positions[0], target_index, float(self.bundle["close"][target_index]))
                if self.positions[0].is_open
                else no_exit
            )
            management_target_pos2 = (
                self._effective_management_target(self.positions[1], target_index, float(self.bundle["close"][target_index]))
                if self.positions[1].is_open
                else no_exit
            )
            has_open_position = any(slot.is_open for slot in self.positions)
            management_operational_target = (
                int(management_guidance["operational_target"])
                if management_guidance["close_signal"]
                else (0 if has_open_position else -1)
            )
            management_semantic_target = (
                int(management_guidance["semantic_target"])
                if management_guidance["close_signal"]
                else (no_exit if has_open_position else -1)
            )
            management_target_slot = management_guidance["target_slot"]
            management_close_signal = bool(management_guidance["close_signal"])
        long_signal = self._entry_signal_for_side(1, target_index)
        short_signal = self._entry_signal_for_side(-1, target_index)
        short_teacher_tier = str(short_signal.get("teacher_tier") or "")
        entry_teacher_sample_weight = (
            float(getattr(self.config, "session_breakdown_reentry_supervision_weight", 2.50))
            if bool(short_signal.get("actionable", False))
            and short_teacher_tier == "post_exit_reentry"
            else 1.0
        )
        self._decision_cache_supervision = {
            "oracle_target_fast": int(self.bundle["oracle_target_fast"][target_index]),
            "oracle_target_mid": int(self.bundle["oracle_target_mid"][target_index]),
            "oracle_target_slow": int(self.bundle["oracle_target_slow"][target_index]),
            "entry_operational_target": self._entry_operational_target(target_index),
            "entry_opportunity_target": self._entry_opportunity_target(target_index),
            "entry_target_long": int(long_signal["semantic_target"]),
            "entry_target_short": int(short_signal["semantic_target"]),
            "entry_quality_long": float(long_signal["quality_score"]),
            "entry_quality_short": float(short_signal["quality_score"]),
            "entry_teacher_tier": short_teacher_tier or None,
            "entry_teacher_sample_weight": entry_teacher_sample_weight,
            "entry_outcome_long": int(self.entry_outcome_long[target_index]),
            "entry_outcome_short": int(self.entry_outcome_short[target_index]),
            "management_target_pos1": management_target_pos1,
            "management_target_pos2": management_target_pos2,
            "position_open_mask": [self.positions[0].is_open, self.positions[1].is_open],
            "management_operational_target": management_operational_target,
            "management_semantic_target": management_semantic_target,
            "management_target_slot": management_target_slot,
            "management_close_signal": bool(management_close_signal),
            "management_priority_pos1": int(management_guidance["priority_pos1"]),
            "management_priority_pos2": int(management_guidance["priority_pos2"]),
            "future_entry_target_long": int(self.bundle["entry_semantic_long"][target_index]),
            "future_entry_target_short": int(self.bundle["entry_semantic_short"][target_index]),
            "future_long_quality": float(self.bundle["long_quality"][target_index]),
            "future_short_quality": float(self.bundle["short_quality"][target_index]),
        }
        return self._decision_cache_supervision

    def _management_guidance(self, index: int) -> dict[str, Any]:
        self._ensure_decision_cache_index(index)
        if self._decision_cache_management_guidance is not None:
            return self._decision_cache_management_guidance
        no_exit = len(self.metadata["labels"]["management_semantic"]) - 1
        current_price = float(self.bundle["close"][index])
        candidates: list[tuple[int, float, int, int]] = []
        priorities: list[int] = [0] * len(self.positions)
        for slot_index, slot in enumerate(self.positions, start=1):
            if not slot.is_open:
                continue
            semantic_target = self._effective_management_target(slot, index, current_price)
            priority = self._management_priority(semantic_target)
            priorities[slot_index - 1] = priority
            if semantic_target == no_exit:
                continue
            tiebreak = self._management_tiebreak(slot, semantic_target, current_price)
            candidates.append((priority, tiebreak, -slot_index, semantic_target))

        if not candidates:
            self._decision_cache_management_guidance = {
                "operational_target": 0,
                "semantic_target": no_exit,
                "target_slot": None,
                "close_signal": False,
                "priority_pos1": priorities[0],
                "priority_pos2": priorities[1],
            }
            return self._decision_cache_management_guidance

        best_priority, _, neg_slot_index, semantic_target = max(candidates, key=lambda item: (item[0], item[1], item[2]))
        slot_index = -neg_slot_index
        self._decision_cache_management_guidance = {
            "operational_target": int(slot_index),
            "semantic_target": int(semantic_target),
            "target_slot": int(slot_index),
            "close_signal": best_priority > 0,
            "priority_pos1": priorities[0],
            "priority_pos2": priorities[1],
        }
        return self._decision_cache_management_guidance

    def _effective_management_target(self, slot: PositionSlot, index: int, current_price: float) -> int:
        no_exit = len(self.metadata["labels"]["management_semantic"]) - 1
        computed = int(self._management_target_for_slot(slot, index, current_price))
        if computed != no_exit:
            slot.sticky_close_semantic_target = computed
            slot.sticky_close_until_index = index + max(int(self.config.management_signal_persistence_bars), 0)
            slot.sticky_close_subtype = slot.pending_management_subtype
            return computed
        if (
            slot.sticky_close_semantic_target != -1
            and index <= slot.sticky_close_until_index
        ):
            slot.pending_management_subtype = slot.sticky_close_subtype
            return int(slot.sticky_close_semantic_target)
        slot.sticky_close_semantic_target = -1
        slot.sticky_close_until_index = -1
        slot.sticky_close_subtype = None
        return no_exit

    def _dynamic_management_target(self, slot: PositionSlot, index: int, current_price: float) -> int:
        return self._management_target_for_slot(slot, index, current_price)

    def _score_sft_late_giveback(self, slot: PositionSlot, index: int, pnl_points: float) -> bool:
        runtime = self.sft_late_giveback_runtime
        if runtime is None or not runtime.ready:
            return False
        if slot.sft_late_giveback_last_scored_bar == int(index):
            return False
        if not runtime.eligible(
            hold_bars=slot.hold_bars,
            pnl_points=pnl_points,
            mfe_points=slot.mfe_points,
            target_points=self._slot_target_points(slot),
        ):
            return False
        feature = self._sft_late_giveback_feature(slot, index, pnl_points)
        score = runtime.score(feature)
        if score is None:
            return False
        retrace_points = max(float(slot.mfe_points) - float(pnl_points), 0.0)
        retrace_fraction = retrace_points / max(float(slot.mfe_points), 1e-6)
        slot.sft_late_giveback_last_scored_bar = int(index)
        slot.sft_late_giveback_score_count += 1
        slot.sft_late_giveback_last_bar = int(index)
        slot.sft_late_giveback_last_score = float(score)
        if slot.sft_late_giveback_first_bar < 0:
            slot.sft_late_giveback_first_bar = int(index)
            slot.sft_late_giveback_first_score = float(score)
        first_threshold_hit = False
        if score >= float(runtime.score_threshold):
            slot.sft_late_giveback_would_cut_count += 1
            if slot.sft_late_giveback_first_threshold_bar < 0:
                first_threshold_hit = True
                slot.sft_late_giveback_first_threshold_bar = int(index)
                slot.sft_late_giveback_first_threshold_score = float(score)
                slot.sft_late_giveback_first_threshold_pnl_points = float(pnl_points)
                slot.sft_late_giveback_first_threshold_mfe_points = float(slot.mfe_points)
                slot.sft_late_giveback_first_threshold_retrace_fraction = float(retrace_fraction)
        if score > slot.sft_late_giveback_max_score:
            slot.sft_late_giveback_max_score = float(score)
            slot.sft_late_giveback_max_score_bar = int(index)
            slot.sft_late_giveback_max_score_pnl_points = float(pnl_points)
            slot.sft_late_giveback_max_score_mfe_points = float(slot.mfe_points)
            slot.sft_late_giveback_max_score_retrace_fraction = float(retrace_fraction)
        return bool(first_threshold_hit and self.config.sft_late_giveback_operational)

    def _sft_late_giveback_feature(self, slot: PositionSlot, index: int, pnl_points: float) -> np.ndarray:
        side_features = np.zeros(2, dtype=np.float32)
        side_idx = 0 if slot.side > 0 else 1
        side_features[side_idx] = 1.0
        target = self._slot_target_points(slot)
        stop = self._slot_stop_points(slot)
        retrace_points = max(float(slot.mfe_points) - float(pnl_points), 0.0)
        side_label = slot.side_label()
        state_features = np.array(
            [
                float(slot.hold_bars) / 2880.0,
                float(pnl_points) / target,
                float(pnl_points) / stop,
                float(slot.mfe_points) / target,
                float(slot.mae_points) / stop,
                retrace_points / target,
                retrace_points / max(float(slot.mfe_points), 1e-6),
                float(slot.entry_quality_score),
                1.0 if slot.entry_semantic_target_label == "breakout_expansion" else 0.0,
                1.0 if slot.entry_oracle_directional_label == side_label else 0.0,
            ],
            dtype=np.float32,
        )
        return np.concatenate(
            [
                self._market_features(index, stop_points=stop, target_points=target),
                self._bypass_features(index, stop_points=stop, target_points=target),
                self.bundle["oracle_context_fast"][index].astype(np.float32, copy=True),
                self.bundle["oracle_context_mid"][index].astype(np.float32, copy=True),
                self.bundle["oracle_context_slow"][index].astype(np.float32, copy=True),
                side_features,
                state_features,
            ]
        ).astype(np.float32, copy=False)

    def _management_priority(self, semantic_target: int) -> int:
        labels = self.metadata["labels"]["management_semantic"]
        if not (0 <= semantic_target < len(labels)):
            return 0
        return int(MANAGEMENT_PRIORITY_BY_LABEL.get(labels[semantic_target], 0))

    def _management_tiebreak(self, slot: PositionSlot, semantic_target: int, current_price: float) -> float:
        semantic_label = self.metadata["labels"]["management_semantic"][semantic_target]
        pnl_usd = self._pnl_usd(slot, current_price)
        hold_bars = float(slot.hold_bars)
        if semantic_label in {"stop_out", "risk_cut", "regime_flip"}:
            return max(-pnl_usd, 0.0) * 1000.0 + hold_bars
        if semantic_label in {"take_profit", "hedge_complete"}:
            return max(pnl_usd, 0.0) * 1000.0 + hold_bars
        return hold_bars

    @staticmethod
    def _serialize_decision_context(payload: Mapping[str, Any]) -> dict[str, Any]:
        """Convert arbitrary decision_context payload into a JSON-safe dict.

        The env stays agnostic about payload contents; the trainer chooses
        what to attach (e.g. an ``oracle`` snapshot computed from PolicyOutput).
        Numpy and torch scalars are coerced to native floats/ints; nested
        mappings recurse one level deep so simple nested dicts (e.g.
        ``{"oracle": {"fast_p_long": 0.42, ...}}``) serialize cleanly.
        """
        if payload is None:
            return {}

        def _coerce(value: Any) -> Any:
            if value is None:
                return None
            if isinstance(value, (str, bool)):
                return value
            if isinstance(value, (int, float)):
                return value
            if isinstance(value, Mapping):
                return {str(key): _coerce(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [_coerce(item) for item in value]
            try:
                return float(value)
            except (TypeError, ValueError):
                return str(value)

        return {str(key): _coerce(value) for key, value in payload.items()}

    def _open_management_only_episode_slot(self) -> dict[str, Any]:
        episode = self._active_management_only_episode
        if episode is None:
            raise RuntimeError("management-only reset has no active episode.")
        slot = self.positions[0]
        side = int(episode["side"])
        entry_index = int(episode["m15_entry_index"])
        entry_price = float(episode["entry_price"])
        stop_price = float(episode["stop_price"])
        target_price = float(episode["target_price"])
        point_size = max(float(self.config.point_size), 1e-12)
        stop_points = abs(entry_price - stop_price) / point_size
        target_points = abs(target_price - entry_price) / point_size
        trade_id = int(self.global_performance.entry_count) + 1
        no_edge = len(self.metadata["labels"]["entry_semantic"]) - 1

        slot.trade_id = trade_id
        slot.is_open = True
        slot.side = side
        slot.entry_price = entry_price
        slot.entry_index = entry_index
        slot.entry_time_real = int(self.bundle["time_real"][entry_index])
        slot.stop_points = float(stop_points)
        slot.target_points = float(target_points)
        slot.envelope_regime = "h4_teacher"
        slot.entry_atr_points = float(self._atr14_points_arr[entry_index])
        slot.stop_price = stop_price
        slot.target_price = target_price
        slot.hold_bars = 0
        slot.mfe_points = 0.0
        slot.mae_points = 0.0
        slot.mfe_peak_index = -1
        slot.sticky_close_semantic_target = -1
        slot.sticky_close_until_index = -1
        slot.sticky_close_subtype = None
        slot.pending_management_subtype = None
        slot.entry_quality_score = 0.0
        slot.entry_semantic_target_label = "h4_teacher"
        slot.entry_oracle_directional_label = "neutral"
        slot.giveback_would_fire_count = 0
        slot.giveback_first_fire_bar = -1
        slot.giveback_last_fire_bar = -1
        slot.sft_late_giveback_score_count = 0
        slot.sft_late_giveback_would_cut_count = 0
        slot.sft_late_giveback_last_scored_bar = -1
        slot.sft_late_giveback_first_bar = -1
        slot.sft_late_giveback_last_bar = -1
        slot.sft_late_giveback_first_score = 0.0
        slot.sft_late_giveback_last_score = 0.0
        slot.sft_late_giveback_max_score = -1.0
        slot.sft_late_giveback_max_score_bar = -1
        slot.sft_late_giveback_max_score_pnl_points = 0.0
        slot.sft_late_giveback_max_score_mfe_points = 0.0
        slot.sft_late_giveback_max_score_retrace_fraction = 0.0
        slot.sft_late_giveback_first_threshold_bar = -1
        slot.sft_late_giveback_first_threshold_score = 0.0
        slot.sft_late_giveback_first_threshold_pnl_points = 0.0
        slot.sft_late_giveback_first_threshold_mfe_points = 0.0
        slot.sft_late_giveback_first_threshold_retrace_fraction = 0.0
        slot.tp_extension_defer_count = 0
        slot.tp_extension_first_defer_bar = -1
        slot.tp_extension_last_defer_bar = -1
        slot.tp_extension_first_subtype = ""
        slot.tp_extension_last_subtype = ""
        slot.tp_extension_first_pnl_points = 0.0
        slot.tp_extension_first_mfe_points = 0.0
        slot.tp_extension_max_pnl_points = 0.0
        slot.tp_extension_max_mfe_points = 0.0
        self._record_entry(is_hedge=False)
        return {
            "slot_id": int(slot.slot_id),
            "trade_id": trade_id,
            "side": side,
            "side_label": "long" if side > 0 else "short",
            "price": entry_price,
            "bar_index": entry_index,
            "time_real": int(self.bundle["time_real"][entry_index]),
            "semantic_action": int(no_edge),
            "semantic_action_label": "h4_teacher",
            "semantic_target": int(no_edge),
            "semantic_target_label": "h4_teacher",
            "semantic_match": True,
            "quality_score": 0.0,
            "entry_outcome_target": 1,
            "entry_outcome_target_label": ENTRY_OUTCOME_LABELS[1],
            "envelope_regime": "h4_teacher",
            "entry_atr_points": float(slot.entry_atr_points),
            "stop_points": float(stop_points),
            "target_points": float(target_points),
            "is_hedge": False,
            "hedge_helpful": False,
            "cooldown_before_entry": 0,
            "management_only_episode": {
                "source_line": int(episode.get("_source_line", -1)),
                "h4_entry_index": int(episode.get("h4_entry_index", -1)),
                "h4_exit_index": int(episode.get("h4_exit_index", -1)),
                "m15_exit_index": int(episode.get("m15_exit_index", -1)),
                "m15_reason": str(episode.get("m15_reason", "")),
                "cost_points": float(episode.get("cost_points", 0.0)),
            },
        }

    def _open_slot(
        self,
        slot: PositionSlot,
        *,
        side: int,
        price: float,
        bar_index: int,
        semantic_action: int,
        semantic_target: int,
        quality_score: float,
        is_hedge: bool,
        hedge_helpful: bool,
    ) -> dict[str, Any]:
        trade_id = int(self.global_performance.entry_count) + 1
        decision_index = max(int(bar_index) - 1, 0)
        geometry = self._entry_geometry(side=side, decision_index=decision_index)
        stop_points = float(geometry["stop_points"])
        target_points = float(geometry["target_points"])
        envelope_regime = str(geometry["envelope_regime"])
        entry_source = str(geometry.get("entry_source") or "default")
        teacher = geometry.get("teacher")
        slot.trade_id = trade_id
        slot.is_open = True
        slot.side = side
        slot.entry_price = price
        slot.entry_index = bar_index
        slot.entry_time_real = int(self.bundle["time_real"][bar_index])
        reward_advanced_execution_cost_points = 0.0
        if bool(self.config.reward_shift_execution_cost_to_entry):
            reward_advanced_execution_cost_points = max(float(self.config.slippage_points), 0.0)
        reward_advanced_execution_cost_usd = (
            reward_advanced_execution_cost_points
            * self._point_value_usd()
            * (slot.lot_size / self.config.base_lot_size)
        )
        slot.reward_entry_cost_charged = reward_advanced_execution_cost_usd > 0.0
        slot.stop_points = float(stop_points)
        slot.target_points = float(target_points)
        slot.target_enabled = bool(geometry["target_enabled"])
        slot.max_hold_bars = int(geometry["max_hold_bars"])
        slot.force_close_on_max_hold_bar = bool(geometry["force_close_on_max_hold_bar"])
        slot.envelope_regime = str(envelope_regime)
        slot.entry_source = entry_source
        slot.entry_atr_points = float(self._atr14_points_arr[decision_index])
        slot.stop_price = price - side * stop_points * self.config.point_size
        slot.target_price = price + side * target_points * self.config.point_size
        if isinstance(teacher, Mapping):
            slot.teacher_setup = str(teacher["setup"])
            slot.teacher_tier = str(teacher.get("tier", ""))
            slot.teacher_signal_index = int(teacher["signal_index"])
            slot.teacher_tier_a_signal_index = int(
                teacher.get("tier_a_signal_index", teacher["signal_index"])
            )
            slot.teacher_tier_a_exit_index = int(
                teacher.get("tier_a_exit_index")
                if teacher.get("tier_a_exit_index") is not None
                else -1
            )
            slot.teacher_pullback_index = int(
                teacher.get("pullback_index")
                if teacher.get("pullback_index") is not None
                else -1
            )
            slot.teacher_signal_time = int(teacher["signal_time"])
            slot.teacher_opening_range_low = float(teacher["opening_range_low"])
            slot.teacher_opening_range_high = float(teacher["opening_range_high"])
            slot.teacher_h4_delta = float(teacher["h4_delta"])
            slot.teacher_d1_delta = float(teacher["d1_delta"])
            slot.teacher_sma_fast = float(teacher["sma_fast"])
            slot.teacher_sma_slow = float(teacher["sma_slow"])
            # Teacher outcomes require bars after the entry. Keep them out of
            # the causal open path; offline audits resolve the counterfactual.
            slot.teacher_exit_index = int(teacher.get("exit_index", -1))
            slot.teacher_exit_price = float(teacher.get("exit_price", 0.0))
            slot.teacher_exit_reason = str(teacher.get("exit_reason", ""))
            slot.teacher_net_points = float(teacher.get("net_points", 0.0))
        else:
            slot.teacher_setup = ""
            slot.teacher_tier = ""
            slot.teacher_signal_index = -1
            slot.teacher_tier_a_signal_index = -1
            slot.teacher_tier_a_exit_index = -1
            slot.teacher_pullback_index = -1
            slot.teacher_signal_time = 0
            slot.teacher_opening_range_low = 0.0
            slot.teacher_opening_range_high = 0.0
            slot.teacher_h4_delta = 0.0
            slot.teacher_d1_delta = 0.0
            slot.teacher_sma_fast = 0.0
            slot.teacher_sma_slow = 0.0
            slot.teacher_exit_index = -1
            slot.teacher_exit_price = 0.0
            slot.teacher_exit_reason = ""
            slot.teacher_net_points = 0.0
        self._register_session_breakdown_teacher_open(
            slot,
            decision_index=int(decision_index),
            trade_id=int(trade_id),
        )
        self._register_session_breakdown_discovery_open(
            slot,
            decision_index=int(decision_index),
        )
        slot.hold_bars = 0
        slot.mfe_points = 0.0
        slot.mae_points = 0.0
        slot.mfe_peak_index = -1
        slot.sticky_close_semantic_target = -1
        slot.sticky_close_until_index = -1
        slot.sticky_close_subtype = None
        slot.pending_management_subtype = None
        slot.deferred_manual_close_request_index = -1
        slot.deferred_manual_close_request_hold_bars = -1
        slot.deferred_manual_close_target_hold_bars = -1
        slot.deferred_manual_close_semantic_action = -1
        slot.deferred_manual_close_semantic_target = -1
        slot.entry_quality_score = float(quality_score)
        slot.entry_semantic_target_label = self.metadata["labels"]["entry_semantic"][semantic_target]
        slot.entry_oracle_directional_label = "neutral"
        slot.giveback_would_fire_count = 0
        slot.giveback_first_fire_bar = -1
        slot.giveback_last_fire_bar = -1
        slot.sft_late_giveback_score_count = 0
        slot.sft_late_giveback_would_cut_count = 0
        slot.sft_late_giveback_last_scored_bar = -1
        slot.sft_late_giveback_first_bar = -1
        slot.sft_late_giveback_last_bar = -1
        slot.sft_late_giveback_first_score = 0.0
        slot.sft_late_giveback_last_score = 0.0
        slot.sft_late_giveback_max_score = -1.0
        slot.sft_late_giveback_max_score_bar = -1
        slot.sft_late_giveback_max_score_pnl_points = 0.0
        slot.sft_late_giveback_max_score_mfe_points = 0.0
        slot.sft_late_giveback_max_score_retrace_fraction = 0.0
        slot.sft_late_giveback_first_threshold_bar = -1
        slot.sft_late_giveback_first_threshold_score = 0.0
        slot.sft_late_giveback_first_threshold_pnl_points = 0.0
        slot.sft_late_giveback_first_threshold_mfe_points = 0.0
        slot.sft_late_giveback_first_threshold_retrace_fraction = 0.0
        self._record_entry(is_hedge=is_hedge)
        outcome_target = (
            int(self.entry_outcome_long[decision_index])
            if side > 0
            else int(self.entry_outcome_short[decision_index])
        )
        return {
            "slot_id": slot.slot_id,
            "trade_id": trade_id,
            "side": side,
            "side_label": "long" if side > 0 else "short",
            "price": price,
            "bar_index": bar_index,
            "time_real": int(self.bundle["time_real"][bar_index]),
            "reward_advanced_execution_cost_points": float(
                reward_advanced_execution_cost_points
            ),
            "reward_advanced_execution_cost_usd": float(reward_advanced_execution_cost_usd),
            "semantic_action": semantic_action,
            "semantic_action_label": self.metadata["labels"]["entry_semantic"][semantic_action],
            "semantic_target": semantic_target,
            "semantic_target_label": self.metadata["labels"]["entry_semantic"][semantic_target],
            "semantic_match": semantic_action == semantic_target,
            "quality_score": quality_score,
            "entry_outcome_target": outcome_target,
            "entry_outcome_target_label": ENTRY_OUTCOME_LABELS[outcome_target],
            "envelope_regime": str(envelope_regime),
            "entry_source": entry_source,
            "discovery": str(envelope_regime) == "session_short_discovery",
            "entry_atr_points": float(slot.entry_atr_points),
            "stop_points": float(stop_points),
            "target_points": float(target_points),
            "target_enabled": bool(slot.target_enabled),
            "max_hold_bars": int(slot.max_hold_bars),
            "is_hedge": is_hedge,
            "hedge_helpful": hedge_helpful,
            "cooldown_before_entry": slot.cooldown_remaining,
            "teacher_setup": slot.teacher_setup or None,
            "teacher_tier": slot.teacher_tier or None,
            "teacher_signal_index": (
                int(slot.teacher_signal_index) if slot.teacher_signal_index >= 0 else None
            ),
            "teacher_tier_a_signal_index": (
                int(slot.teacher_tier_a_signal_index)
                if slot.teacher_tier_a_signal_index >= 0
                else None
            ),
            "teacher_tier_a_exit_index": (
                int(slot.teacher_tier_a_exit_index)
                if slot.teacher_tier_a_exit_index >= 0
                else None
            ),
            "teacher_pullback_index": (
                int(slot.teacher_pullback_index)
                if slot.teacher_pullback_index >= 0
                else None
            ),
            "teacher_signal_time": int(slot.teacher_signal_time) if slot.teacher_signal_time else None,
            "opening_range_low": (
                float(slot.teacher_opening_range_low) if slot.teacher_setup else None
            ),
            "opening_range_high": (
                float(slot.teacher_opening_range_high) if slot.teacher_setup else None
            ),
            "teacher_h4_delta": float(slot.teacher_h4_delta) if slot.teacher_setup else None,
            "teacher_d1_delta": float(slot.teacher_d1_delta) if slot.teacher_setup else None,
            "teacher_sma_fast": float(slot.teacher_sma_fast) if slot.teacher_setup else None,
            "teacher_sma_slow": float(slot.teacher_sma_slow) if slot.teacher_setup else None,
            "teacher_exit_index": (
                int(slot.teacher_exit_index) if slot.teacher_exit_index >= 0 else None
            ),
            "teacher_exit_reason": slot.teacher_exit_reason or None,
        }

    def _close_slot(
        self,
        slot: PositionSlot,
        price: float,
        bar_index: int,
        *,
        reason: str,
        semantic_action: int,
        semantic_target: int,
        was_auto_exit: bool,
        apply_simulated_cost: bool = True,
    ) -> dict[str, Any]:
        raw_exit_price = float(price)
        execution_cost_points = 0.0
        if apply_simulated_cost:
            if self._management_only_enabled and str(slot.envelope_regime) == "h4_teacher":
                execution_cost_points = (
                    float(self._active_management_only_episode.get("cost_points", self.config.slippage_points))
                    if self._active_management_only_episode is not None
                    else float(self.config.slippage_points)
                )
            else:
                execution_cost_points = float(self.config.slippage_points)
        execution_cost_points = max(float(execution_cost_points), 0.0)
        execution_cost_usd = (
            execution_cost_points
            * self._point_value_usd()
            * (slot.lot_size / self.config.base_lot_size)
        )
        reward_entry_cost_was_advanced = bool(slot.reward_entry_cost_charged)
        gross_pnl_points = ((raw_exit_price - slot.entry_price) / self.config.point_size) * slot.side
        if gross_pnl_points == 0.0:
            gross_pnl_points = 0.0
        pnl_points = gross_pnl_points - execution_cost_points
        pnl_usd = pnl_points * self._point_value_usd() * (slot.lot_size / self.config.base_lot_size)
        hold_bars = max(int(slot.hold_bars), 0)
        trade_id = int(slot.trade_id)
        entry_index = int(slot.entry_index)
        mfe_peak_index = int(slot.mfe_peak_index)
        stop_points = self._slot_stop_points(slot)
        target_points = self._slot_target_points(slot)
        envelope_regime = str(slot.envelope_regime or "default")
        entry_source = str(slot.entry_source or "default")
        entry_atr_points = float(slot.entry_atr_points)
        target_enabled = bool(slot.target_enabled)
        max_hold_bars = self._slot_max_hold_bars(slot)
        teacher_setup = str(slot.teacher_setup)
        teacher_tier = str(slot.teacher_tier)
        teacher_signal_index = int(slot.teacher_signal_index)
        teacher_tier_a_signal_index = int(slot.teacher_tier_a_signal_index)
        teacher_tier_a_exit_index = int(slot.teacher_tier_a_exit_index)
        teacher_pullback_index = int(slot.teacher_pullback_index)
        teacher_signal_time = int(slot.teacher_signal_time)
        teacher_opening_range_low = float(slot.teacher_opening_range_low)
        teacher_opening_range_high = float(slot.teacher_opening_range_high)
        teacher_h4_delta = float(slot.teacher_h4_delta)
        teacher_d1_delta = float(slot.teacher_d1_delta)
        teacher_sma_fast = float(slot.teacher_sma_fast)
        teacher_sma_slow = float(slot.teacher_sma_slow)
        teacher_exit_index = int(slot.teacher_exit_index)
        teacher_exit_price = float(slot.teacher_exit_price)
        teacher_exit_reason = str(slot.teacher_exit_reason)
        teacher_net_points = float(slot.teacher_net_points)
        bars_after_mfe_peak = (
            max(int(bar_index) - mfe_peak_index, 0)
            if mfe_peak_index >= 0
            else None
        )
        self._record_close(pnl_usd=pnl_usd, reason=reason, was_auto_exit=was_auto_exit)

        if pnl_usd > 0.0:
            slot.consecutive_wins = min(slot.consecutive_wins + 1, 3)
            slot.consecutive_losses = 0
        elif pnl_usd < 0.0:
            slot.consecutive_losses = min(slot.consecutive_losses + 1, 3)
            slot.consecutive_wins = 0
        else:
            slot.consecutive_wins = 0
            slot.consecutive_losses = 0

        slot.last_realized_pnl_usd = pnl_usd
        slot.last_exit_reason = reason
        streak_cooldown = self._cooldown_from_streak(slot.consecutive_wins, slot.consecutive_losses)
        fixed_cooldown = max(int(self.config.fixed_post_close_cooldown_bars), 0)
        slot.cooldown_remaining = max(streak_cooldown, fixed_cooldown)
        management_subtype = slot.pending_management_subtype
        target_label = self.metadata["labels"]["management_semantic"][semantic_target]
        # Subtype only carries when the target actually fired the gate. If the
        # heuristic stopped suggesting regime_flip on this bar, the subtype is
        subtype_target_labels = {
            "giveback_close": "regime_flip",
            "sft_late_giveback_cut": "take_profit",
            "win_guard_take_profit": "take_profit",
            "long_activity_take_profit": "take_profit",
        }
        # If the heuristic stopped suggesting the subtype-compatible semantic
        # target on this bar, the subtype is stale and must not be logged.
        if (
            management_subtype is not None
            and subtype_target_labels.get(str(management_subtype), target_label) != target_label
        ):
            management_subtype = None
        event = {
            "slot_id": slot.slot_id,
            "trade_id": trade_id,
            "side": slot.side,
            "side_label": slot.side_label(),
            "entry_price": slot.entry_price,
            "exit_price": raw_exit_price,
            "raw_exit_price": raw_exit_price,
            "entry_bar_index": entry_index,
            "bar_index": bar_index,
            "time_real": int(self.bundle["time_real"][bar_index]),
            "pnl_points": pnl_points,
            "gross_pnl_points": gross_pnl_points,
            "execution_cost_points": execution_cost_points,
            "execution_cost_usd": execution_cost_usd,
            "reward_entry_cost_was_advanced": reward_entry_cost_was_advanced,
            "pnl_usd": pnl_usd,
            "hold_bars": hold_bars,
            "reason": reason,
            "was_auto_exit": was_auto_exit,
            "semantic_action": semantic_action,
            "semantic_action_label": self.metadata["labels"]["management_semantic"][semantic_action],
            "semantic_target": semantic_target,
            "semantic_target_label": target_label,
            "semantic_match": semantic_action == semantic_target,
            "semantic_mismatch": semantic_action != semantic_target,
            "close_signal_expected": bool(self.config.free_management_closes)
            or semantic_target != len(self.metadata["labels"]["management_semantic"]) - 1,
            "mfe_points": slot.mfe_points,
            "mae_points": slot.mae_points,
            "mfe_peak_bar_index": mfe_peak_index if mfe_peak_index >= 0 else None,
            "bars_after_mfe_peak": bars_after_mfe_peak,
            "target_points": target_points,
            "stop_points": stop_points,
            "target_enabled": target_enabled,
            "max_hold_bars": int(max_hold_bars),
            "max_hold_grace_bars_used": max(hold_bars - int(max_hold_bars), 0),
            "envelope_regime": envelope_regime,
            "entry_source": entry_source,
            "entry_atr_points": entry_atr_points,
            "tp_capture_ratio": (pnl_points / target_points) if pnl_points > 0.0 else 0.0,
            "sl_usage_ratio": (abs(pnl_points) / stop_points) if pnl_points < 0.0 else 0.0,
            "mfe_capture_ratio": (
                pnl_points / max(slot.mfe_points, 1e-6)
                if pnl_points > 0.0 and slot.mfe_points > 0.0
                else 0.0
            ),
            "pnl_to_mfe_ratio": (
                pnl_points / max(slot.mfe_points, 1e-6)
                if slot.mfe_points > 0.0
                else 0.0
            ),
            "cooldown_after_close": slot.cooldown_remaining,
        }
        if self._deferred_manual_close_active(slot):
            event["manual_close_deferral"] = {
                "request_index": int(slot.deferred_manual_close_request_index),
                "request_hold_bars": int(slot.deferred_manual_close_request_hold_bars),
                "target_hold_bars": int(slot.deferred_manual_close_target_hold_bars),
                "realized_extra_hold_bars": max(
                    int(hold_bars) - int(slot.deferred_manual_close_request_hold_bars),
                    0,
                ),
                "requested_semantic_action": int(slot.deferred_manual_close_semantic_action),
                "requested_semantic_target": int(slot.deferred_manual_close_semantic_target),
            }
        if teacher_setup:
            event.update(
                {
                    "teacher_setup": teacher_setup,
                    "teacher_tier": teacher_tier,
                    "teacher_signal_index": teacher_signal_index,
                    "teacher_tier_a_signal_index": teacher_tier_a_signal_index,
                    "teacher_tier_a_exit_index": teacher_tier_a_exit_index,
                    "teacher_pullback_index": teacher_pullback_index,
                    "teacher_signal_time": teacher_signal_time,
                    "opening_range_low": teacher_opening_range_low,
                    "opening_range_high": teacher_opening_range_high,
                    "teacher_h4_delta": teacher_h4_delta,
                    "teacher_d1_delta": teacher_d1_delta,
                    "teacher_sma_fast": teacher_sma_fast,
                    "teacher_sma_slow": teacher_sma_slow,
                    "teacher_entry_changed": False,
                    "teacher_counterfactual_available": teacher_exit_index >= 0,
                }
            )
            if teacher_exit_index >= 0:
                event.update(
                    {
                        "teacher_exit_index": teacher_exit_index,
                        "teacher_exit_price": teacher_exit_price,
                        "teacher_exit_reason": teacher_exit_reason,
                        "teacher_net_points": teacher_net_points,
                        "delta_model_minus_teacher_points": float(
                            pnl_points - teacher_net_points
                        ),
                        "teacher_exit_changed": bool(
                            int(bar_index) != teacher_exit_index
                            or str(reason)
                            != (
                                "auto_stop"
                                if teacher_exit_reason == "stop"
                                else "max_hold"
                            )
                        ),
                    }
                )
        delta_payload = self._management_teacher_delta_payload(
            slot_entry_index=entry_index,
            slot_side=int(slot.side),
            envelope_regime=envelope_regime,
            pnl_points=float(pnl_points),
            stop_points=float(stop_points),
        )
        if delta_payload:
            event["management_teacher_delta"] = delta_payload
        forward_after_close = self._forward_after_close_counterfactual(
            side=int(slot.side),
            entry_price=float(slot.entry_price),
            exit_price=raw_exit_price,
            stop_price=float(slot.stop_price),
            target_price=float(slot.target_price),
            close_bar_index=int(bar_index),
        )
        if forward_after_close:
            event["forward_after_close"] = forward_after_close
        if management_subtype is not None:
            event["management_subtype"] = management_subtype
        if slot.giveback_would_fire_count > 0:
            # Run19 diagnostic: how many times the giveback gate would have
            # fired during the trade, plus first/last bar offsets relative to
            # entry. Useful for measuring the gate's precision once we have a
            # cohort of closes labelled with their actual outcome.
            event["giveback_would_fire_count"] = int(slot.giveback_would_fire_count)
            event["giveback_first_fire_bar_after_entry"] = (
                int(slot.giveback_first_fire_bar - slot.entry_index)
                if slot.giveback_first_fire_bar >= 0 and slot.entry_index >= 0
                else None
            )
            event["giveback_last_fire_bar_after_entry"] = (
                int(slot.giveback_last_fire_bar - slot.entry_index)
                if slot.giveback_last_fire_bar >= 0 and slot.entry_index >= 0
                else None
            )
        if slot.tp_extension_defer_count > 0:
            event["tp_extension_defer_count"] = int(slot.tp_extension_defer_count)
            event["tp_extension_first_defer_bar_after_entry"] = (
                int(slot.tp_extension_first_defer_bar - slot.entry_index)
                if slot.tp_extension_first_defer_bar >= 0 and slot.entry_index >= 0
                else None
            )
            event["tp_extension_last_defer_bar_after_entry"] = (
                int(slot.tp_extension_last_defer_bar - slot.entry_index)
                if slot.tp_extension_last_defer_bar >= 0 and slot.entry_index >= 0
                else None
            )
            event["tp_extension_extra_hold_bars"] = (
                int(bar_index - slot.tp_extension_first_defer_bar)
                if slot.tp_extension_first_defer_bar >= 0
                else None
            )
            event["tp_extension_first_subtype"] = slot.tp_extension_first_subtype or None
            event["tp_extension_last_subtype"] = slot.tp_extension_last_subtype or None
            event["tp_extension_first_pnl_points"] = float(slot.tp_extension_first_pnl_points)
            event["tp_extension_first_mfe_points"] = float(slot.tp_extension_first_mfe_points)
            event["tp_extension_max_pnl_points"] = float(slot.tp_extension_max_pnl_points)
            event["tp_extension_max_mfe_points"] = float(slot.tp_extension_max_mfe_points)
        if slot.sft_late_giveback_score_count > 0:
            event["sft_late_giveback_score_count"] = int(slot.sft_late_giveback_score_count)
            event["sft_late_giveback_would_cut_count"] = int(slot.sft_late_giveback_would_cut_count)
            event["sft_late_giveback_score_threshold"] = (
                float(self.sft_late_giveback_runtime.score_threshold)
                if self.sft_late_giveback_runtime is not None
                else None
            )
            event["sft_late_giveback_first_bar_after_entry"] = (
                int(slot.sft_late_giveback_first_bar - slot.entry_index)
                if slot.sft_late_giveback_first_bar >= 0 and slot.entry_index >= 0
                else None
            )
            event["sft_late_giveback_last_bar_after_entry"] = (
                int(slot.sft_late_giveback_last_bar - slot.entry_index)
                if slot.sft_late_giveback_last_bar >= 0 and slot.entry_index >= 0
                else None
            )
            event["sft_late_giveback_max_score_bar_after_entry"] = (
                int(slot.sft_late_giveback_max_score_bar - slot.entry_index)
                if slot.sft_late_giveback_max_score_bar >= 0 and slot.entry_index >= 0
                else None
            )
            event["sft_late_giveback_first_score"] = float(slot.sft_late_giveback_first_score)
            event["sft_late_giveback_last_score"] = float(slot.sft_late_giveback_last_score)
            event["sft_late_giveback_max_score"] = float(slot.sft_late_giveback_max_score)
            event["sft_late_giveback_max_score_pnl_points"] = float(
                slot.sft_late_giveback_max_score_pnl_points
            )
            event["sft_late_giveback_max_score_mfe_points"] = float(
                slot.sft_late_giveback_max_score_mfe_points
            )
            event["sft_late_giveback_max_score_retrace_fraction"] = float(
                slot.sft_late_giveback_max_score_retrace_fraction
            )
            event["sft_late_giveback_first_threshold_bar_after_entry"] = (
                int(slot.sft_late_giveback_first_threshold_bar - slot.entry_index)
                if slot.sft_late_giveback_first_threshold_bar >= 0 and slot.entry_index >= 0
                else None
            )
            event["sft_late_giveback_first_threshold_score"] = (
                float(slot.sft_late_giveback_first_threshold_score)
                if slot.sft_late_giveback_first_threshold_bar >= 0
                else None
            )
            event["sft_late_giveback_first_threshold_pnl_points"] = (
                float(slot.sft_late_giveback_first_threshold_pnl_points)
                if slot.sft_late_giveback_first_threshold_bar >= 0
                else None
            )
            event["sft_late_giveback_first_threshold_mfe_points"] = (
                float(slot.sft_late_giveback_first_threshold_mfe_points)
                if slot.sft_late_giveback_first_threshold_bar >= 0
                else None
            )
            event["sft_late_giveback_first_threshold_retrace_fraction"] = (
                float(slot.sft_late_giveback_first_threshold_retrace_fraction)
                if slot.sft_late_giveback_first_threshold_bar >= 0
                else None
            )
        if teacher_setup:
            self._register_session_breakdown_teacher_close(
                setup=teacher_setup,
                trade_id=int(trade_id),
                exit_index=int(bar_index),
            )
        slot.is_open = False
        slot.trade_id = 0
        slot.side = 0
        slot.entry_price = 0.0
        slot.entry_index = -1
        slot.entry_time_real = 0
        slot.reward_entry_cost_charged = False
        slot.stop_price = 0.0
        slot.target_price = 0.0
        slot.stop_points = 0.0
        slot.target_points = 0.0
        slot.target_enabled = True
        slot.max_hold_bars = 0
        slot.force_close_on_max_hold_bar = False
        slot.envelope_regime = "default"
        slot.entry_atr_points = 0.0
        slot.teacher_setup = ""
        slot.teacher_tier = ""
        slot.entry_source = "default"
        slot.teacher_signal_index = -1
        slot.teacher_tier_a_signal_index = -1
        slot.teacher_tier_a_exit_index = -1
        slot.teacher_pullback_index = -1
        slot.teacher_signal_time = 0
        slot.teacher_opening_range_low = 0.0
        slot.teacher_opening_range_high = 0.0
        slot.teacher_h4_delta = 0.0
        slot.teacher_d1_delta = 0.0
        slot.teacher_sma_fast = 0.0
        slot.teacher_sma_slow = 0.0
        slot.teacher_exit_index = -1
        slot.teacher_exit_price = 0.0
        slot.teacher_exit_reason = ""
        slot.teacher_net_points = 0.0
        slot.hold_bars = 0
        slot.mfe_points = 0.0
        slot.mae_points = 0.0
        slot.mfe_peak_index = -1
        slot.sticky_close_semantic_target = -1
        slot.sticky_close_until_index = -1
        slot.sticky_close_subtype = None
        slot.pending_management_subtype = None
        slot.deferred_manual_close_request_index = -1
        slot.deferred_manual_close_request_hold_bars = -1
        slot.deferred_manual_close_target_hold_bars = -1
        slot.deferred_manual_close_semantic_action = -1
        slot.deferred_manual_close_semantic_target = -1
        slot.entry_quality_score = 0.0
        slot.entry_semantic_target_label = ""
        slot.entry_oracle_directional_label = "neutral"
        slot.giveback_would_fire_count = 0
        slot.giveback_first_fire_bar = -1
        slot.giveback_last_fire_bar = -1
        slot.sft_late_giveback_score_count = 0
        slot.sft_late_giveback_would_cut_count = 0
        slot.sft_late_giveback_last_scored_bar = -1
        slot.sft_late_giveback_first_bar = -1
        slot.sft_late_giveback_last_bar = -1
        slot.sft_late_giveback_first_score = 0.0
        slot.sft_late_giveback_last_score = 0.0
        slot.sft_late_giveback_max_score = -1.0
        slot.sft_late_giveback_max_score_bar = -1
        slot.sft_late_giveback_max_score_pnl_points = 0.0
        slot.sft_late_giveback_max_score_mfe_points = 0.0
        slot.sft_late_giveback_max_score_retrace_fraction = 0.0
        slot.sft_late_giveback_first_threshold_bar = -1
        slot.sft_late_giveback_first_threshold_score = 0.0
        slot.sft_late_giveback_first_threshold_pnl_points = 0.0
        slot.sft_late_giveback_first_threshold_mfe_points = 0.0
        slot.sft_late_giveback_first_threshold_retrace_fraction = 0.0
        slot.tp_extension_defer_count = 0
        slot.tp_extension_first_defer_bar = -1
        slot.tp_extension_last_defer_bar = -1
        slot.tp_extension_first_subtype = ""
        slot.tp_extension_last_subtype = ""
        slot.tp_extension_first_pnl_points = 0.0
        slot.tp_extension_first_mfe_points = 0.0
        slot.tp_extension_max_pnl_points = 0.0
        slot.tp_extension_max_mfe_points = 0.0
        return event

    def _management_teacher_delta_payload(
        self,
        *,
        slot_entry_index: int,
        slot_side: int,
        envelope_regime: str,
        pnl_points: float,
        stop_points: float,
    ) -> dict[str, float | int | str | bool]:
        if not bool(self.config.management_teacher_delta_reward_enabled):
            return {}
        if not self._management_only_enabled or str(envelope_regime) != "h4_teacher":
            return {}
        episode = self._active_management_only_episode
        if episode is None:
            return {}
        if int(episode.get("m15_entry_index", -1)) != int(slot_entry_index):
            return {}
        if int(episode.get("side", 0)) != int(slot_side):
            return {}
        baseline_points = float(episode.get("m15_net_points", 0.0))
        risk_points = max(abs(float(episode.get("stop_dist", stop_points))), 1e-6)
        delta_points = float(pnl_points) - baseline_points
        delta_r = delta_points / risk_points
        raw_reward = delta_r * float(self.config.management_teacher_delta_reward_scale)
        clip = max(float(self.config.management_teacher_delta_reward_clip), 0.0)
        reward = float(np.clip(raw_reward, -clip, clip)) if clip > 0.0 else float(raw_reward)
        return {
            "enabled": True,
            "baseline_net_points": baseline_points,
            "model_net_points": float(pnl_points),
            "delta_points": float(delta_points),
            "risk_points": float(risk_points),
            "delta_r": float(delta_r),
            "raw_reward": float(raw_reward),
            "reward": reward,
            "baseline_reason": str(episode.get("m15_reason", "")),
            "baseline_exit_index": int(episode.get("m15_exit_index", -1)),
        }

    def _forward_after_close_counterfactual(
        self,
        *,
        side: int,
        entry_price: float,
        exit_price: float,
        stop_price: float,
        target_price: float,
        close_bar_index: int,
    ) -> dict[str, Any]:
        """Diagnostic look-ahead for closed trades.

        The env is a historical simulator, so this can cheaply answer whether
        a manual close was a winner-to-be or a loser correctly cut. The payload
        is intentionally isolated to trade_close logs; using it in training
        would leak future information.
        """
        if not bool(self.config.log_forward_close_counterfactuals):
            return {}
        if side == 0:
            return {}
        horizons = tuple(
            int(horizon)
            for horizon in self.config.forward_close_counterfactual_horizons
            if int(horizon) > 0
        )
        if not horizons:
            return {}

        start = int(close_bar_index) + 1
        n = int(len(self.bundle["close"]))
        if start >= n:
            return {
                "available": False,
                "start_bar_index": start,
                "horizons": list(horizons),
            }

        point_size = max(float(self.config.point_size), 1e-12)
        high_arr = self.bundle["high"]
        low_arr = self.bundle["low"]
        close_arr = self.bundle["close"]
        payload: dict[str, Any] = {
            "available": True,
            "start_bar_index": start,
            "horizons": list(horizons),
        }

        for horizon in horizons:
            end_exclusive = min(start + horizon, n)
            available_bars = max(end_exclusive - start, 0)
            key = f"h{horizon}"
            if available_bars <= 0:
                payload[key] = {
                    "available_bars": 0,
                    "mfe_from_exit_points": None,
                    "mae_from_exit_points": None,
                    "best_pnl_from_entry_points": None,
                    "worst_pnl_from_entry_points": None,
                    "end_pnl_from_entry_points": None,
                    "would_hit_original_target": False,
                    "would_hit_original_stop": False,
                    "first_original_hit": "none",
                    "first_original_hit_bars_after_close": None,
                }
                continue

            highs = high_arr[start:end_exclusive]
            lows = low_arr[start:end_exclusive]
            closes = close_arr[start:end_exclusive]
            if side > 0:
                best_price = float(np.max(highs))
                worst_price = float(np.min(lows))
                target_hits = np.asarray(highs >= target_price)
                stop_hits = np.asarray(lows <= stop_price)
            else:
                best_price = float(np.min(lows))
                worst_price = float(np.max(highs))
                target_hits = np.asarray(lows <= target_price)
                stop_hits = np.asarray(highs >= stop_price)

            best_from_entry = ((best_price - entry_price) / point_size) * side
            worst_from_entry = ((worst_price - entry_price) / point_size) * side
            end_from_entry = ((float(closes[-1]) - entry_price) / point_size) * side
            mfe_from_exit = max(((best_price - exit_price) / point_size) * side, 0.0)
            mae_from_exit = max(-(((worst_price - exit_price) / point_size) * side), 0.0)

            target_offsets = np.flatnonzero(target_hits)
            stop_offsets = np.flatnonzero(stop_hits)
            first_target = int(target_offsets[0]) + 1 if target_offsets.size else None
            first_stop = int(stop_offsets[0]) + 1 if stop_offsets.size else None
            if first_target is None and first_stop is None:
                first_hit = "none"
                first_hit_offset = None
            elif first_target is None:
                first_hit = "stop"
                first_hit_offset = first_stop
            elif first_stop is None:
                first_hit = "target"
                first_hit_offset = first_target
            elif first_target < first_stop:
                first_hit = "target"
                first_hit_offset = first_target
            else:
                # Same-bar ambiguity follows the conservative auto-barrier
                # convention used by _apply_bar_to_open_positions.
                first_hit = "stop"
                first_hit_offset = first_stop

            payload[key] = {
                "available_bars": int(available_bars),
                "mfe_from_exit_points": float(mfe_from_exit),
                "mae_from_exit_points": float(mae_from_exit),
                "best_pnl_from_entry_points": float(best_from_entry),
                "worst_pnl_from_entry_points": float(worst_from_entry),
                "end_pnl_from_entry_points": float(end_from_entry),
                "would_hit_original_target": bool(target_offsets.size > 0),
                "would_hit_original_stop": bool(stop_offsets.size > 0),
                "first_original_hit": first_hit,
                "first_original_hit_bars_after_close": first_hit_offset,
            }

        return payload

    def _management_only_episode_resolved(self, next_idx: int) -> bool:
        if not self._management_only_enabled:
            return False
        episode = self._active_management_only_episode
        if episode is None:
            return False
        if bool(self.config.management_only_end_on_close) and not any(slot.is_open for slot in self.positions):
            return True
        return int(next_idx) >= int(episode.get("m15_exit_index", next_idx))

    def _management_only_manual_close_locked(self, slot: PositionSlot) -> bool:
        if not self._management_only_enabled or not slot.is_open:
            return False
        min_hold = max(int(self.config.management_only_min_manual_close_bars), 0)
        return min_hold > 0 and int(slot.hold_bars) < min_hold

    def _effective_min_manual_close_bars(self) -> int:
        min_hold = max(int(getattr(self.config, "min_manual_close_bars", 0)), 0)
        if self._management_only_enabled:
            min_hold = max(min_hold, max(int(self.config.management_only_min_manual_close_bars), 0))
        return min_hold

    def _manual_close_locked(self, slot: PositionSlot) -> bool:
        if not slot.is_open:
            return False
        min_hold = self._effective_min_manual_close_bars()
        return min_hold > 0 and int(slot.hold_bars) < min_hold

    def _manual_close_deferral_bars(self) -> int:
        return max(int(getattr(self.config, "management_manual_close_deferral_bars", 0)), 0)

    @staticmethod
    def _deferred_manual_close_active(slot: PositionSlot) -> bool:
        return bool(slot.is_open) and int(slot.deferred_manual_close_target_hold_bars) >= 0

    def _arm_deferred_manual_close(
        self,
        slot: PositionSlot,
        *,
        request_index: int,
        semantic_action: int,
        semantic_target: int,
    ) -> dict[str, Any]:
        if not slot.is_open:
            raise RuntimeError(f"Cannot defer a close for flat slot {slot.slot_id}.")
        if self._deferred_manual_close_active(slot):
            raise RuntimeError(f"Slot {slot.slot_id} already has a deferred close.")
        bars = self._manual_close_deferral_bars()
        if bars <= 0:
            raise RuntimeError("Manual-close deferral must be positive before it can be armed.")

        request_hold = max(int(slot.hold_bars), 0)
        target_hold = request_hold + bars
        max_hold_capped = False
        if bool(self.config.enforce_max_hold_exit) or bool(slot.force_close_on_max_hold_bar):
            max_hold = self._slot_max_hold_bars(slot)
            if target_hold > max_hold:
                target_hold = max_hold
                max_hold_capped = True

        slot.deferred_manual_close_request_index = int(request_index)
        slot.deferred_manual_close_request_hold_bars = request_hold
        slot.deferred_manual_close_target_hold_bars = int(target_hold)
        slot.deferred_manual_close_semantic_action = int(semantic_action)
        slot.deferred_manual_close_semantic_target = int(semantic_target)
        return {
            "slot_id": int(slot.slot_id),
            "trade_id": int(slot.trade_id),
            "side": int(slot.side),
            "side_label": slot.side_label(),
            "request_index": int(request_index),
            "request_time_real": int(self.bundle["time_real"][request_index]),
            "request_hold_bars": request_hold,
            "target_hold_bars": int(target_hold),
            "requested_extra_bars": bars,
            "max_hold_capped": bool(max_hold_capped),
            "semantic_action": int(semantic_action),
            "semantic_target": int(semantic_target),
        }

    def _close_due_deferred_manual_closes(
        self,
        *,
        next_idx: int,
        execution_price: float,
    ) -> list[dict[str, Any]]:
        closes: list[dict[str, Any]] = []
        time_decay = self._management_semantic_index("time_decay")
        for slot in self.positions:
            if not self._deferred_manual_close_active(slot):
                continue
            if int(slot.hold_bars) < int(slot.deferred_manual_close_target_hold_bars):
                continue
            max_hold_due = (
                self._forced_max_hold_due(
                    slot,
                    max(int(next_idx) - 1, 0),
                    enforce=(
                        bool(self.config.enforce_max_hold_exit)
                        or bool(slot.force_close_on_max_hold_bar)
                    ),
                )
            )
            closes.append(
                self._close_slot(
                    slot,
                    execution_price,
                    int(next_idx),
                    reason="max_hold" if max_hold_due else "deferred_manual_close",
                    semantic_action=(
                        time_decay
                        if max_hold_due
                        else int(slot.deferred_manual_close_semantic_action)
                    ),
                    semantic_target=(
                        time_decay
                        if max_hold_due
                        else int(slot.deferred_manual_close_semantic_target)
                    ),
                    was_auto_exit=bool(max_hold_due),
                )
            )
        return closes

    def _management_only_horizon_closes(self, next_idx: int) -> list[dict[str, Any]]:
        if not self._management_only_enabled:
            return []
        episode = self._active_management_only_episode
        if episode is None or int(next_idx) < int(episode.get("m15_exit_index", next_idx)):
            return []
        no_exit = len(self.metadata["labels"]["management_semantic"]) - 1
        time_decay = self._management_semantic_index("time_decay")
        price = float(self.bundle["close"][next_idx])
        closes: list[dict[str, Any]] = []
        for slot in self.positions:
            if slot.is_open:
                closes.append(
                    self._close_slot(
                        slot,
                        price,
                        int(next_idx),
                        reason="teacher_horizon",
                        semantic_action=time_decay,
                        semantic_target=time_decay if time_decay != no_exit else no_exit,
                        was_auto_exit=False,
                    )
                )
        return closes

    def _record_entry(self, *, is_hedge: bool) -> None:
        for tracker in (self.performance, self.global_performance):
            tracker.entry_count += 1
            tracker.time_since_last_entry = 0
            if is_hedge:
                tracker.hedge_entry_count += 1
        self._invalidate_performance_cache()

    def _record_close(self, *, pnl_usd: float, reason: str, was_auto_exit: bool) -> None:
        for tracker in (self.performance, self.global_performance):
            tracker.realized_pnl_usd += pnl_usd
            tracker.trade_count += 1
            tracker.time_since_last_close = 0
            if was_auto_exit:
                if reason == "auto_target":
                    tracker.auto_tp_count += 1
                elif reason == "auto_stop":
                    tracker.auto_stop_count += 1
            else:
                tracker.manual_close_count += 1

            if pnl_usd > 0.0:
                tracker.win_count += 1
                tracker.gross_profit_usd += pnl_usd
            elif pnl_usd < 0.0:
                tracker.loss_count += 1
                tracker.gross_loss_usd += abs(pnl_usd)
            else:
                tracker.breakeven_count += 1
        self._invalidate_performance_cache()

    def _apply_bar_to_open_positions(self, next_idx: int) -> list[dict[str, Any]]:
        high_price = float(self.bundle["high"][next_idx])
        low_price = float(self.bundle["low"][next_idx])
        close_price = float(self.bundle["close"][next_idx])
        auto_closes: list[dict[str, Any]] = []
        stop_semantic = self.metadata["labels"]["management_semantic"].index("stop_out")
        target_semantic = self.metadata["labels"]["management_semantic"].index("take_profit")
        horizon_semantic = self.metadata["labels"]["management_semantic"].index("time_decay")
        for slot in self.positions:
            if not slot.is_open:
                continue
            slot.hold_bars += 1
            favorable_points = self._favorable_points(slot, high_price, low_price)
            adverse_points = self._adverse_points(slot, high_price, low_price)
            if favorable_points > slot.mfe_points:
                slot.mfe_points = favorable_points
                slot.mfe_peak_index = int(next_idx)
            slot.mae_points = max(slot.mae_points, adverse_points)

            if slot.hold_bars <= self.config.barrier_grace_bars:
                slot.last_realized_pnl_usd = self._pnl_usd(slot, close_price)
                continue

            stop_hit, target_hit = self._barrier_hits(slot, high_price, low_price)
            if stop_hit and target_hit:
                target_hit = False

            if stop_hit:
                auto_closes.append(
                    self._close_slot(
                        slot,
                        slot.stop_price,
                        next_idx,
                        reason="auto_stop",
                        semantic_action=stop_semantic,
                        semantic_target=stop_semantic,
                        was_auto_exit=True,
                    )
                )
            elif target_hit:
                auto_closes.append(
                    self._close_slot(
                        slot,
                        slot.target_price,
                        next_idx,
                        reason="auto_target",
                        semantic_action=target_semantic,
                        semantic_target=target_semantic,
                        was_auto_exit=True,
                    )
                )
            elif (
                self._forced_max_hold_due(
                    slot,
                    next_idx,
                    enforce=bool(slot.force_close_on_max_hold_bar),
                )
            ):
                auto_closes.append(
                    self._close_slot(
                        slot,
                        close_price,
                        next_idx,
                        reason="max_hold",
                        semantic_action=horizon_semantic,
                        semantic_target=horizon_semantic,
                        was_auto_exit=True,
                    )
                )
            else:
                slot.last_realized_pnl_usd = self._pnl_usd(slot, close_price)
        return auto_closes

    def _barrier_hits(self, slot: PositionSlot, high_price: float, low_price: float) -> tuple[bool, bool]:
        if slot.side > 0:
            return low_price <= slot.stop_price, bool(slot.target_enabled) and high_price >= slot.target_price
        return high_price >= slot.stop_price, bool(slot.target_enabled) and low_price <= slot.target_price

    def _favorable_points(self, slot: PositionSlot, high_price: float, low_price: float) -> float:
        if slot.side > 0:
            return max((high_price - slot.entry_price) / self.config.point_size, 0.0)
        return max((slot.entry_price - low_price) / self.config.point_size, 0.0)

    def _adverse_points(self, slot: PositionSlot, high_price: float, low_price: float) -> float:
        if slot.side > 0:
            return max((slot.entry_price - low_price) / self.config.point_size, 0.0)
        return max((high_price - slot.entry_price) / self.config.point_size, 0.0)

    def _pnl_usd(self, slot: PositionSlot, price: float) -> float:
        pnl_points = ((price - slot.entry_price) / self.config.point_size) * slot.side
        return pnl_points * self._point_value_usd() * (slot.lot_size / self.config.base_lot_size)

    def _total_unrealized_pnl(self, price: float) -> float:
        total = 0.0
        for slot in self.positions:
            if slot.is_open:
                total += self._pnl_usd(slot, price)
        return total

    @staticmethod
    def _cooldown_from_streak(win_streak: int, loss_streak: int) -> int:
        if loss_streak > 0:
            return {1: 10, 2: 17}.get(loss_streak, 25)
        if win_streak > 0:
            return {1: 5, 2: 10}.get(win_streak, 15)
        return 5

    def _step_context(self, index: int) -> dict[str, Any]:
        current_price = float(self.bundle["close"][index])
        episode_perf, global_perf = self._performance_snapshots()
        long_signal = self._entry_signal_for_side(1, index)
        short_signal = self._entry_signal_for_side(-1, index)
        return {
            "index": index,
            "time": int(self.bundle["time"][index]),
            "time_real": int(self.bundle["time_real"][index]),
            "segment_id": int(self.bundle["segment_id"][index]),
            "close": current_price,
            "oracle_target_fast": int(self.bundle["oracle_target_fast"][index]),
            "oracle_target_mid": int(self.bundle["oracle_target_mid"][index]),
            "oracle_target_slow": int(self.bundle["oracle_target_slow"][index]),
            "entry_long_score": float(long_signal["quality_score"]),
            "entry_short_score": float(short_signal["quality_score"]),
            "entry_target_long": int(long_signal["semantic_target"]),
            "entry_target_short": int(short_signal["semantic_target"]),
            "future_long_quality": float(self.bundle["long_quality"][index]),
            "future_short_quality": float(self.bundle["short_quality"][index]),
            "positions": [
                slot.to_dict(current_price, self._point_value_usd(), self.config.point_size) for slot in self.positions
            ],
            "performance": episode_perf,
            "global_performance": global_perf,
        }

    def _build_info(
        self,
        observation: dict[str, Any] | None,
        *,
        episode_start: bool,
        metric_events: list[dict[str, Any]] | None = None,
        minimal: bool = False,
    ) -> dict[str, Any]:
        self.prev_episode_start = False
        base_info = {
            "episode_start": episode_start,
            "split": self.config.split,
            "index": self.current_index,
            "time_real": int(self.bundle["time_real"][self.current_index]),
            "metric_events": metric_events or [],
        }
        if minimal:
            return base_info
        episode_perf, global_perf = self._performance_snapshots()
        return {
            **base_info,
            "action_masks": None if observation is None else observation["action_masks"],
            "performance": episode_perf,
            "global_performance": global_perf,
            "progress": self.progress_snapshot(),
        }

    def _log_step(
        self,
        *,
        current_idx: int,
        next_idx: int,
        observation: dict[str, Any],
        action: Mapping[str, int],
        policy_trace: Mapping[str, Any] | None,
        invalid_reasons: list[str],
        entries: list[dict[str, Any]],
        closes: list[dict[str, Any]],
        close_deferrals: list[dict[str, Any]],
        reward_breakdown: RewardBreakdown,
        step_before: dict[str, Any] | None,
        step_after: dict[str, Any] | None,
        done: bool,
        terminated: bool,
        truncated: bool,
        entry_attempt_events: list[dict[str, Any]] | None = None,
    ) -> None:
        if self.config.log_trade_events:
            for event in entries:
                self.logger.log("trade_open", {"episode_id": self.episode_id, "step": self.episode_steps, **event})
            for event in closes:
                self.logger.log("trade_close", {"episode_id": self.episode_id, "step": self.episode_steps, **event})
            for event in close_deferrals:
                self.logger.log(
                    "management_close_deferred",
                    {"episode_id": self.episode_id, "step": self.episode_steps, **event},
                )
            for event in entry_attempt_events or ():
                self.logger.log(
                    "entry_attempt_blocked",
                    {"episode_id": self.episode_id, "step": self.episode_steps, **event},
                )

        should_log_step = self.config.log_step_summary and (
            done or self.episode_steps % max(self.config.log_step_summary_every, 1) == 0
        )
        if not should_log_step:
            return

        payload = {
            "episode_id": self.episode_id,
            "step": self.episode_steps,
            "current_index": current_idx,
            "next_index": next_idx,
            "done": done,
            "terminated": terminated,
            "truncated": truncated,
            "observation": observation if self.config.log_observation_vectors else None,
            "action_masks": observation["action_masks"] if self.config.log_action_masks else None,
            "action": {
                "entry_operational": int(action.get("entry_operational", 1)),
                "entry_operational_label": ENTRY_OPERATIONAL_LABELS[int(action.get("entry_operational", 1))],
                "entry_semantic": int(action.get("entry_semantic", len(self.metadata["labels"]["entry_semantic"]) - 1)),
                "entry_semantic_label": self.metadata["labels"]["entry_semantic"][
                    int(action.get("entry_semantic", len(self.metadata["labels"]["entry_semantic"]) - 1))
                ],
                "management_operational": int(action.get("management_operational", 0)),
                "management_operational_label": MANAGEMENT_OPERATIONAL_LABELS[
                    int(action.get("management_operational", 0))
                ],
                "management_semantic": int(
                    action.get("management_semantic", len(self.metadata["labels"]["management_semantic"]) - 1)
                ),
                "management_semantic_label": self.metadata["labels"]["management_semantic"][
                    int(action.get("management_semantic", len(self.metadata["labels"]["management_semantic"]) - 1))
                ],
            },
            "policy_trace": policy_trace if self.config.log_policy_trace else None,
            "invalid_reasons": invalid_reasons,
            "entries": entries,
            "closes": closes,
            "reward": reward_breakdown.to_dict() if self.config.log_reward_breakdown else {"total": reward_breakdown.total},
            "before": step_before or {},
            "after": step_after or {},
        }
        self.logger.log("step", payload)


def to_serializable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if is_dataclass(value):
        return to_serializable(asdict(value))
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        try:
            return value.detach().cpu().tolist()
        except Exception:
            return str(value)
    if isinstance(value, Mapping):
        return {str(key): to_serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_serializable(item) for item in value]
    return str(value)
