#!/usr/bin/env python
"""Single-env RecurrentPPO trainer for Revival."""

from __future__ import annotations

import argparse
import copy
import math
import os
import json
import random
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, MutableMapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils import clip_grad_norm_

from gold_rl.enhanced_vecnormalize import EnhancedVecNormalize, EnhancedVecNormalizeConfig
from gold_rl.transformer import build_future_excursions

from gold_rl.policy_v1 import (
    HALF_INVALID_LOGIT,
    ORACLE_HORIZON_NAMES,
    PolicyState,
    PolicyV1,
    PolicyV1Config,
    oracle_side_probs_from_logits,
)
from gold_rl.revival import (
    LEGACY_POSITION_SLOTS,
    RevivalConfig,
    RevivalEnv,
    management_operational_labels,
)


TRADING_DAY_BARS = 1_379
EPISODE_TRADING_DAYS = 10
DEFAULT_EPISODE_MAX_STEPS = TRADING_DAY_BARS * EPISODE_TRADING_DAYS
ENTRY_ACTION_LABELS = ("short", "hold", "buy")
ENTRY_OUTCOME_LABELS = ("bad", "neutral", "good")
# Legacy 2-slot default. The trainer derives the live tuple from the env so a
# widened position-slot config produces [hold, close_pos1 .. close_posN].
MANAGEMENT_ACTION_LABELS = ("hold", "close_pos1", "close_pos2")
ACTION_NAME_ORDER = (
    "entry_operational",
    "entry_semantic",
    "management_operational",
    "management_semantic",
)
OPERATIONAL_ACTION_NAME_ORDER = (
    "entry_operational",
    "management_operational",
)


def load_policy_init_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load a policy-only warm-start checkpoint without requiring optimizer state."""
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Policy-init checkpoint does not exist: {checkpoint_path}"
        )
    payload = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(payload, Mapping):
        raise TypeError(
            f"Policy-init checkpoint must contain a mapping, got {type(payload).__name__}."
        )
    required = ("policy_state_dict", "policy_config", "obs_normalizer_state")
    missing = [name for name in required if name not in payload]
    if missing:
        raise KeyError(
            "Policy-init checkpoint is missing required fields: "
            + ", ".join(missing)
        )
    if not isinstance(payload["policy_config"], Mapping):
        raise TypeError("Policy-init policy_config must be a mapping.")
    if not isinstance(payload["obs_normalizer_state"], Mapping):
        raise TypeError("Policy-init obs_normalizer_state must be a mapping.")
    return dict(payload)


def policy_init_config(payload: Mapping[str, Any]) -> PolicyV1Config:
    """Materialize checkpoint policy config, including compact-observation metadata."""
    config_payload = payload.get("policy_config")
    if not isinstance(config_payload, Mapping):
        raise TypeError("Policy-init policy_config must be a mapping.")
    return PolicyV1Config(**dict(config_payload))


def validate_policy_init_config(
    expected: PolicyV1Config,
    payload: Mapping[str, Any],
) -> PolicyV1Config:
    """Reject architectural drift instead of partially loading a warm start."""
    source = policy_init_config(payload)
    expected_payload = asdict(expected)
    source_payload = asdict(source)
    differences = {
        name: {
            "expected": expected_payload.get(name),
            "checkpoint": source_payload.get(name),
        }
        for name in sorted(set(expected_payload) | set(source_payload))
        if expected_payload.get(name) != source_payload.get(name)
    }
    if differences:
        preview = "; ".join(
            f"{name}: expected={values['expected']!r}, checkpoint={values['checkpoint']!r}"
            for name, values in list(differences.items())[:12]
        )
        remainder = len(differences) - 12
        if remainder > 0:
            preview += f"; ... and {remainder} more"
        raise ValueError(f"Policy-init architecture/config mismatch: {preview}")
    return source


@dataclass(frozen=True)
class RecurrentPPOConfig:
    experiment_tag: str = "RevivalRun81"
    artifact_root: str = "training_artifacts"
    bundle_path: str = "data/processed_gold_v1_s7_t16/dataset_bundle.npz"
    metadata_path: str = "data/processed_gold_v1_s7_t16/metadata.json"
    policy_init_checkpoint: str = ""
    policy_init_load_normalizer: bool = True
    total_timesteps: int = 20_000_000
    num_envs: int = 1
    n_steps: int = 8_192
    minibatch_size: int = 4_096
    sequence_length: int = 256
    actor_sequence_core: str = "hybrid_retnet_gru_mambagate"
    actor_stem_dim: int = 320
    actor_lstm_hidden_dim: int = 192
    actor_gru_hidden_dim: int = 192
    actor_fusion_dim: int = 224
    critic_stem_dim: int = 192
    critic_gru_hidden_dim: int = 128
    critic_uses_oracle_feature: bool = True
    head_hidden_dim: int = 160
    purpose_action_heads_enabled: bool = False
    semantic_action_heads_enabled: bool = True
    ppo_operational_actions_only: bool = False
    ppo_active_decision_normalization_enabled: bool = True
    entry_initial_short_bias: float = -0.85
    entry_initial_hold_bias: float = 1.35
    entry_initial_buy_bias: float = -0.85
    management_initial_hold_bias: float = 0.65
    management_initial_close1_bias: float = -0.25
    management_initial_close2_bias: float = -0.25
    actor_retnet_decay: float = 0.95
    actor_mamba_decay: float = 0.95
    actor_mamba_d_state: int = 16
    actor_mamba_expand: int = 2
    actor_mamba_conv_kernel: int = 4
    actor_mamba_dt_min: float = 0.001
    actor_mamba_dt_max: float = 0.1
    actor_mamba_dt_init_floor: float = 1e-4
    actor_xlstm_layers: int = 2
    actor_xlstm_expansion: int = 2
    hybrid_branch_hidden_dim: int = 128
    hybrid_fusion_hidden_dim: int = 192
    hybrid_mamba_d_state: int = 8
    hybrid_mamba_expand: int = 1
    hybrid_mamba_conv_kernel: int = 4
    hybrid_retnet_decay: float = 0.95
    hybrid_gate_hidden_dim: int = 128
    hybrid_gate_state_dim: int = 128
    hybrid_gate_dt_min: float = 0.001
    hybrid_gate_dt_max: float = 0.1
    hybrid_gate_residual_scale: float = 0.25
    hybrid_gate_min_branch_weight: float = 0.20
    hybrid_gate_temperature: float = 1.75
    long_context_drop_gru_prob: float = 0.0
    long_context_drop_long_prob: float = 0.0
    sequence_gate_balance_coef: float = 0.08
    sequence_gate_balance_coef_final: float = 0.08
    sequence_gate_balance_decay_start_steps: int = 0
    sequence_gate_balance_decay_end_steps: int = 20_000_000
    sequence_gate_min_entropy: float = 0.62
    sequence_gate_min_retnet_weight: float = 0.35
    entry_uses_position_embedding: bool = False
    decision_fusion_enabled: bool = False
    decision_fusion_hidden_dim: int = 224
    oracle_entry_residual_enabled: bool = False
    oracle_entry_residual_hidden_dim: int = 32
    oracle_entry_residual_cap: float = 0.25
    update_epochs: int = 6
    learning_rate: float = 2.4e-4
    critic_learning_rate: float = 2.4e-4
    target_kl: float = 0.030
    kl_early_stop_enabled: bool = True
    kl_early_stop_multiplier: float = 2.0
    adaptive_lr_enabled: bool = True
    adaptive_lr_min: float = 1e-5
    adaptive_lr_max: float = 9.6e-4
    adaptive_lr_up_factor: float = 1.08
    adaptive_lr_down_factor: float = 0.70
    adaptive_lr_low_kl_fraction: float = 0.35
    adaptive_lr_high_kl_fraction: float = 1.00
    adaptive_lr_low_clip_fraction: float = 0.06
    adaptive_lr_high_clip_fraction: float = 0.25
    adaptive_lr_early_stop_min_active_decisions: int = 128
    gamma: float = 0.997
    gae_lambda: float = 0.95
    clip_range: float = 0.20
    value_coef: float = 0.5
    entropy_coef: float = 0.009
    entry_choice_entropy_coef: float = 0.0
    oracle_coef: float = 0.09
    oracle_class_weight_power: float = 1.00
    oracle_class_weight_min: float = 0.75
    oracle_class_weight_max: float = 3.00
    oracle_no_edge_loss_weight: float = 0.18
    oracle_pseudo_label_threshold: float = 0.50
    oracle_aux_batch_sequences: int = 8
    oracle_aux_loss_mix: float = 0.25
    oracle_aux_balance_classes: bool = True
    oracle_horizon_weight_fast: float = 0.15
    oracle_horizon_weight_mid: float = 0.35
    oracle_horizon_weight_slow: float = 0.50
    oracle_warmup_steps: int = 50_000
    oracle_aux_balance_horizon: str = "rotate"
    oracle_usage_coef: float = 0.14
    oracle_agreement_coef: float = 0.06
    oracle_usage_target_gain: float = 2.75
    oracle_usage_target_floor: float = 0.03
    oracle_usage_margin_mix_mid: float = 0.35
    oracle_usage_margin_mix_slow: float = 0.65
    oracle_usage_agreement_floor: float = 0.10
    oracle_disagree_veto_enabled: bool = True
    oracle_disagree_veto_threshold: float = 0.05
    # Run77: Run76 showed the quality-band filters whack-a-mole into adjacent
    # buckets. Use the absolute oracle score instead: shorts in (-0.20,-0.15]
    # were weak, while (-0.25,-0.20] stayed viable.
    oracle_disagree_veto_threshold_short: float = -0.20
    oracle_disagree_veto_threshold_long: float = -0.03
    oracle_short_confirmation_required: bool = False
    oracle_short_confirmation_max_score: float = -0.05
    oracle_short_confirmation_min_prob: float = 0.0
    oracle_long_confirmation_required: bool = False
    oracle_long_confirmation_min_score: float = 0.03
    oracle_long_confirmation_min_prob: float = 0.0
    entry_outcome_enabled: bool = False
    entry_outcome_coef: float = 0.0
    entry_outcome_warmup_steps: int = 100_000
    entry_outcome_class_weight_power: float = 0.75
    entry_outcome_class_weight_min: float = 0.70
    entry_outcome_class_weight_max: float = 4.00
    entry_outcome_prior_strength: float = 0.35
    entry_outcome_hold_strength: float = 0.20
    entry_outcome_veto_enabled: bool = False
    entry_outcome_veto_bad_prob: float = 0.68
    entry_outcome_veto_good_prob: float = 0.18
    entry_outcome_veto_bad_prob_long: float = -1.0
    entry_outcome_veto_good_prob_long: float = -1.0
    entry_outcome_veto_bad_prob_short: float = -1.0
    entry_outcome_veto_good_prob_short: float = -1.0
    entry_outcome_veto_min_scale: float = 0.95
    oracle_heads_enabled: bool = True
    oracle_prior_strength: float = 2.00
    oracle_prior_activation_threshold: float = 0.0
    oracle_prior_fast_weight: float = 0.10
    oracle_prior_mid_weight: float = 0.35
    oracle_prior_slow_weight: float = 0.55
    oracle_prior_signal_gain: float = 6.0
    oracle_prior_min_strength: float = 0.40
    oracle_prior_min_activeness: float = 0.35
    oracle_prior_hold_strength: float = 2.25
    oracle_prior_opposite_penalty: float = 0.60
    oracle_weak_long_penalty_enabled: bool = False
    oracle_weak_long_penalty_floor_score: float = 0.03
    oracle_weak_long_penalty_target_score: float = 0.05
    oracle_weak_long_buy_penalty: float = 0.45
    oracle_weak_long_hold_bonus: float = 0.25
    oracle_mid_long_penalty_enabled: bool = True
    oracle_mid_long_penalty_min_score: float = 0.05
    oracle_mid_long_penalty_max_score: float = 0.11
    oracle_mid_long_buy_penalty: float = 0.75
    oracle_mid_long_hold_bonus: float = 0.45
    decision_oracle_feature_scale: float = 0.00
    entry_operational_coef: float = 0.35
    entry_operational_coef_final: float = 0.14
    entry_operational_hold_weight: float = 0.30
    entry_operational_candidate_hold_weight: float = 0.80
    entry_operational_action_weight: float = 2.50
    entry_operational_focal_gamma: float = 0.85
    entry_operational_label_smoothing: float = 0.02
    entry_split_supervision_enabled: bool = True
    entry_split_use_raw_logits: bool = True
    entry_gate_action_weight: float = 10.00
    entry_gate_candidate_hold_weight: float = 0.85
    entry_gate_dead_hold_weight: float = 0.005
    entry_gate_dead_hold_mass_cap: float = 0.03
    entry_gate_outcome_signal_enabled: bool = True
    entry_gate_outcome_weight: float = 2.50
    entry_side_action_weight: float = 4.00
    entry_side_single_candidate_weight: float = 0.40
    entry_side_outcome_weight: float = 0.75
    entry_side_dense_outcome_enabled: bool = True
    entry_side_dense_outcome_weight: float = 0.35
    entry_side_loss_weight: float = 0.80
    entry_side_label_smoothing: float = 0.02
    entry_semantic_coef: float = 0.08
    entry_semantic_coef_final: float = 0.04
    entry_semantic_label_smoothing: float = 0.05
    management_operational_coef: float = 0.55
    management_operational_coef_final: float = 0.35
    management_operational_label_smoothing: float = 0.02
    management_semantic_coef: float = 0.20
    management_semantic_coef_final: float = 0.06
    management_semantic_label_smoothing: float = 0.02
    entry_outcome_coef_final: float = 0.0
    aux_loss_schedule_enabled: bool = True
    entry_supervision_decay_start_steps: int = 1_000_000
    entry_supervision_decay_mid_steps: int = -1
    entry_operational_coef_mid: float = -1.0
    entry_supervision_decay_end_steps: int = 2_000_000
    entry_supervision_competence_gate_enabled: bool = False
    entry_supervision_competence_ema_decay: float = 0.90
    entry_supervision_min_candidate_action_rate: float = 0.02
    entry_supervision_min_advantage_margin: float = 0.0
    entry_supervision_rescue_coef_ratio: float = 0.025
    entry_supervision_rescue_max_coef_ratio: float = -1.0
    entry_supervision_max_zero_rollouts: int = 3
    entry_supervision_release_patience_updates: int = 0
    entry_supervision_rescue_end_steps: int = -1
    management_supervision_decay_start_steps: int = 1_000_000
    management_supervision_decay_mid_steps: int = -1
    management_operational_coef_mid: float = -1.0
    management_supervision_decay_end_steps: int = 3_000_000
    entry_outcome_growth_start_steps: int = 0
    entry_outcome_growth_end_steps: int = 2_000_000
    entry_supervision_apply_advisory_veto_to_targets: bool = True
    event_weighted_supervision_enabled: bool = True
    entry_realized_supervision_enabled: bool = False
    entry_realized_loser_weight_floor: float = 0.20
    entry_operational_passive_hold_mass_cap: float = 0.20
    semantic_class_balance_power: float = 0.85
    semantic_class_weight_min: float = 0.35
    semantic_class_weight_max: float = 4.00
    management_operational_no_position_hold_weight: float = 0.02
    management_operational_in_position_hold_weight: float = 0.35
    management_operational_close_weight: float = 3.00
    management_operational_passive_hold_mass_cap: float = 0.20
    management_semantic_no_exit_weight: float = 0.08
    management_semantic_no_exit_mass_cap: float = 0.25
    entry_outcome_full_sequence_loss_enabled: bool = True
    entry_outcome_non_candidate_weight: float = 0.02
    entry_outcome_non_candidate_mass_cap: float = 0.15
    entry_outcome_ranking_coef: float = 0.05
    entry_outcome_ranking_margin: float = 0.75
    late_continuation_aux_enabled: bool = False
    late_continuation_coef: float = 0.0
    late_continuation_coef_final: float = 0.0
    late_continuation_growth_start_steps: int = 0
    late_continuation_growth_end_steps: int = 1_000_000
    late_continuation_horizon_bars: int = 180
    late_continuation_unresolved_is_negative: bool = False
    late_continuation_pos_weight_min: float = 0.50
    late_continuation_pos_weight_max: float = 5.00
    supervised_confidence_penalty_coef: float = 0.010
    supervised_confidence_penalty_threshold: float = 0.985
    entry_confidence_penalty_coef: float = 0.025
    entry_confidence_penalty_threshold: float = 0.880
    max_grad_norm: float = 0.5
    critic_max_grad_norm: float = 0.5
    checkpoint_every_steps: int = 25_000
    device: str = "auto"
    seed: int = 7
    resume: bool = True
    log_full_policy_trace: bool = False
    log_forward_close_counterfactuals: bool = True
    forward_close_counterfactual_horizons: tuple[int, ...] = (64, 180, 480, 960)
    env_split: str = "train"
    env_episode_max_steps: int = DEFAULT_EPISODE_MAX_STEPS
    # Concurrent position slots. 2 is the legacy value; >2 appends slots after
    # the observation globals and widens the management action space.
    position_slots: int = 2
    trading_day_bars: int = TRADING_DAY_BARS
    stop_points: float = 7.0
    target_points: float = 16.0
    slippage_points: float = 0.0
    raw_account_zero_spread: bool = False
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
    session_breakdown_source_slot_routing_enabled: bool = False
    regime_envelope_enabled: bool = False
    regime_envelope_low_atr_threshold_points: float = 0.5071127414703369
    regime_envelope_high_atr_threshold_points: float = 0.861054003238678
    regime_envelope_low_stop_points: float = 7.0
    regime_envelope_low_target_points: float = 16.0
    regime_envelope_mid_stop_points: float = 7.0
    regime_envelope_mid_target_points: float = 16.0
    regime_envelope_high_stop_points: float = 11.0
    regime_envelope_high_target_points: float = 18.0
    barrier_grace_bars: int = 0
    enforce_max_hold_exit: bool = False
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
    management_target_slot_only_mask_enabled: bool = False
    min_manual_close_bars: int = 0
    management_manual_close_deferral_bars: int = 0
    ignore_semantic_reward_signals: bool = False
    management_risk_cut_min_hold_bars: int = 0
    management_risk_cut_max_pnl_to_stop: float = 1.0e9
    management_risk_cut_min_atr_to_stop: float = 1.50
    management_take_profit_min_hold_bars: int = 34
    management_take_profit_hard_pnl_to_target: float = 0.92
    management_take_profit_soft_pnl_to_target: float = 0.66
    management_take_profit_soft_mfe_to_target: float = 0.82
    management_take_profit_retrace_fraction: float = 0.64
    management_regime_flip_min_hold_bars: int = 34
    management_regime_flip_min_pnl_to_target: float = 0.50
    management_regime_flip_min_mfe_to_target: float = 0.62
    management_giveback_min_hold_bars: int = 180
    management_giveback_min_mfe_to_target: float = 0.30
    management_giveback_max_pnl_to_mfe: float = 0.30
    management_giveback_dry_run: bool = True
    sft_late_giveback_enabled: bool = True
    sft_late_giveback_checkpoint: str = "training_artifacts/SFTLateGivebackProbe1/sft_late_giveback.pt"
    sft_late_giveback_device: str = "cpu"
    sft_late_giveback_score_threshold: float = 0.9974
    sft_late_giveback_operational: bool = False
    management_win_guard_enabled: bool = True
    management_win_guard_min_hold_bars: int = 180
    management_win_guard_min_mfe_to_target: float = 0.58
    management_win_guard_min_pnl_to_target: float = 0.34
    management_win_guard_max_pnl_to_mfe: float = 0.45
    management_win_guard_adverse_pressure: float = 0.10
    management_time_decay_min_bars: int = 240
    management_time_decay_max_abs_pnl_to_stop: float = 0.12
    management_time_decay_max_mfe_to_target: float = 0.22
    management_long_activity_exit_enabled: bool = True
    management_long_activity_exit_min_hold_bars: int = 420
    management_long_activity_exit_min_mfe_to_target: float = 0.34
    management_long_activity_exit_min_pnl_to_target: float = 0.16
    management_long_activity_exit_max_pnl_to_mfe: float = 0.52
    management_long_activity_exit_adverse_pressure: float = 0.08
    management_long_activity_oracle_agree_min_hold_bars: int = 540
    management_long_activity_oracle_agree_min_mfe_to_target: float = 0.42
    management_long_activity_oracle_agree_min_pnl_to_target: float = 0.22
    management_long_activity_oracle_agree_max_pnl_to_mfe: float = 0.40
    management_long_activity_oracle_agree_adverse_pressure: float = 0.11
    management_tp_extension_enabled: bool = False
    management_tp_extension_min_hold_bars: int = 180
    management_tp_extension_min_mfe_to_target: float = 0.50
    management_tp_extension_min_pnl_to_target: float = 0.25
    management_tp_extension_min_retained_mfe: float = 0.60
    management_tp_extension_max_hold_bars: int = 960
    entry_quality_floor: float = 0.12
    entry_long_quality_floor: float = 0.16
    entry_long_trend_pullback_quality_floor: float = 0.50
    entry_long_disabled_semantics: tuple[str, ...] = ("trend_pullback", "continuation_momentum")
    entry_short_disabled_semantics: tuple[str, ...] = ()
    entry_side_filter: str = "both"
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
    entry_quality_margin: float = 0.03
    entry_short_quality_margin: float = 0.08
    oracle_independent_side_targets_enabled: bool = True
    entry_long_regime_bonus_scale: float = 0.08
    entry_short_regime_penalty_scale: float = 0.12
    entry_short_early_session_penalty: float = 0.12
    entry_outcome_target_mode: str = "resolution_matched_path_ev"
    entry_outcome_horizon_bars: int = 960
    entry_outcome_neutral_ev_band_points: float = 0.25
    entry_outcome_good_mfe_to_target: float = 0.55
    entry_outcome_good_max_mae_to_stop: float = 0.75
    entry_outcome_bad_max_mfe_to_target: float = 0.35
    entry_outcome_bad_min_mae_to_stop: float = 0.55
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
    reward_low_target_capture_penalty_scale: float = 0.32
    reward_low_target_capture_threshold: float = 0.82
    reward_low_mfe_capture_penalty_scale: float = 0.25
    reward_low_mfe_capture_threshold: float = 0.88
    reward_premature_winner_retrace_penalty_scale: float = 0.22
    reward_premature_winner_min_mfe_points: float = 6.0
    reward_premature_winner_retrace_threshold: float = 0.84
    reward_short_winner_capture_scale: float = 0.35
    reward_high_sl_usage_penalty_scale: float = 0.055
    reward_high_sl_usage_threshold: float = 0.62
    reward_loser_giveback_penalty_scale: float = 0.060
    reward_loser_giveback_min_mfe_to_target: float = 0.30
    reward_loser_giveback_min_sl_usage: float = 0.35
    reward_capture_penalty_clip: float = 0.075
    management_operational_focal_gamma: float = 1.5
    management_operational_class_weight_power: float = 1.0
    management_operational_class_weight_min: float = 0.50
    management_operational_class_weight_max: float = 6.00
    management_operational_hold_weight_cap: float = 0.75
    management_operational_close_weight_floor: float = 1.50
    obs_norm_ema_decay: float = 0.999
    obs_norm_epsilon: float = 1e-5
    obs_norm_clip_market: float = 8.0
    obs_norm_clip_position: float = 6.0
    obs_norm_clip_bypass: float = 6.0
    obs_norm_clip_oracle_context: float = 6.0
    obs_norm_oracle_contexts: bool = True
    mixed_precision: bool = False
    terminal_update_interval_seconds: float = 0.5
    terminal_log_every_steps: int = 100
    process_priority: str = "normal"
    cpu_affinity_mask: int | None = None
    enable_cudnn_benchmark: bool = False
    enable_tf32: bool = False
    profile_collect: bool = False
    zero_debug_enabled: bool = False
    zero_debug_feature_epsilon: float = 1e-8
    zero_debug_grad_epsilon: float = 1e-12


@dataclass
class TrainerState:
    global_step: int = 0
    update: int = 0
    episode_count: int = 0
    next_checkpoint_step: int = 25_000
    entry_candidate_action_rate_ema: float = 0.0
    entry_advantage_margin_ema: float = 0.0
    entry_competence_ema_initialized: bool = False
    entry_zero_rollout_streak: int = 0
    entry_supervision_competent_streak: int = 0
    entry_supervision_rescue_released: bool = False
    entry_supervision_rescue_release_step: int = -1
    entry_supervision_rescue_release_reason: str = ""


@dataclass
class RolloutBatch:
    initial_state: PolicyState
    chunk_initial_state: PolicyState
    chunk_starts: Tensor
    chunk_lengths: Tensor
    market_features: Tensor
    position_features: Tensor
    bypass_features: Tensor
    oracle_context_fast: Tensor
    oracle_context_mid: Tensor
    oracle_context_slow: Tensor
    episode_starts: Tensor
    action_masks: dict[str, Tensor]
    actions: dict[str, Tensor]
    old_log_probs: Tensor
    old_values: Tensor
    rewards: Tensor
    dones: Tensor
    advantages: Tensor
    returns: Tensor
    oracle_targets_fast: Tensor
    oracle_targets_mid: Tensor
    oracle_targets_slow: Tensor
    oracle_side_targets_fast: Tensor
    oracle_side_targets_mid: Tensor
    oracle_side_targets_slow: Tensor
    entry_operational_targets: Tensor
    entry_teacher_sample_weights: Tensor
    entry_semantic_targets: Tensor
    entry_outcome_long_targets: Tensor
    entry_outcome_short_targets: Tensor
    late_continuation_long_targets: Tensor
    late_continuation_short_targets: Tensor
    entry_realized_supervision_weights: Tensor
    entry_selected_quality: Tensor
    management_operational_targets: Tensor
    management_semantic_targets: Tensor
    diagnostics: dict[str, Any]


class JsonlLogger:
    def __init__(self, path: Path, *, flush_every_n_events: int = 8) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.handle = path.open("a", encoding="utf-8")
        self.flush_every_n_events = max(int(flush_every_n_events), 1)
        self._pending_events = 0

    def log(self, event: str, payload: Mapping[str, Any]) -> None:
        record = {
            "event": event,
            "logged_at": datetime.now(UTC).isoformat(),
            **to_serializable(payload),
        }
        self.handle.write(json.dumps(record, ensure_ascii=True) + "\n")
        self._pending_events += 1
        if self._pending_events >= self.flush_every_n_events:
            self.handle.flush()
            self._pending_events = 0

    def close(self) -> None:
        if not self.handle.closed:
            self.handle.flush()
            self._pending_events = 0
            self.handle.close()


class ArtifactLayout:
    def __init__(self, root: str, experiment_tag: str) -> None:
        self.root = Path(root) / experiment_tag
        self.models = self.root / "models"
        self.checkpoints = self.models / "checkpoints"
        self.normalization = self.root / "normalization"
        self.resume = self.root / "resume"
        self.logs = self.root / "logs"
        self.heads = self.logs / "heads"
        self.env_logs = self.logs / "env"
        self.trainer_log = self.logs / "trainer.jsonl"
        self.entry_operational_log = self.heads / "entry_operational.jsonl"
        self.entry_semantic_log = self.heads / "entry_semantic.jsonl"
        self.management_operational_log = self.heads / "management_operational.jsonl"
        self.management_semantic_log = self.heads / "management_semantic.jsonl"
        self.oracle_log = self.heads / "oracle.jsonl"
        self.entry_outcome_log = self.heads / "entry_outcome.jsonl"
        self.config_path = self.root / "training_config.json"
        self.obs_normalizer_json = self.normalization / "obs_normalizer_state.json"
        self.last_checkpoint_txt = self.resume / "last_checkpoint.txt"
        self.dataset_pointer_txt = self.resume / "dataset_pointer.txt"
        self.resume_state_json = self.resume / "resume_state.json"
        for path in [self.root, self.models, self.checkpoints, self.normalization, self.resume, self.logs, self.heads, self.env_logs]:
            path.mkdir(parents=True, exist_ok=True)


class RecurrentPPOTrainer:
    _CRITIC_PARAMETER_PREFIXES = (
        "critic_stem.",
        "critic_gru.",
        "value_head.",
    )

    @classmethod
    def _partition_optimizer_parameters(
        cls,
        policy: nn.Module,
    ) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Split critic-exclusive parameters from actor/shared parameters."""
        actor_parameters: list[nn.Parameter] = []
        critic_parameters: list[nn.Parameter] = []
        for name, parameter in policy.named_parameters():
            if any(name.startswith(prefix) for prefix in cls._CRITIC_PARAMETER_PREFIXES):
                critic_parameters.append(parameter)
            else:
                actor_parameters.append(parameter)
        if not actor_parameters or not critic_parameters:
            raise RuntimeError(
                "Optimizer partition requires non-empty actor/shared and critic-exclusive groups."
            )
        if len(actor_parameters) + len(critic_parameters) != sum(
            1 for _ in policy.parameters()
        ):
            raise RuntimeError("Optimizer parameter partition did not cover the full policy.")
        return actor_parameters, critic_parameters

    @property
    def management_action_labels(self) -> tuple[str, ...]:
        """`[hold, close_pos1 .. close_posN]` for the env's slot count.

        Derived instead of stored so partially built trainers (tests, probes)
        still resolve it, falling back to the legacy 2-slot tuple.
        """
        env = getattr(self, "env", None)
        positions = getattr(env, "positions", None)
        if not positions:
            return MANAGEMENT_ACTION_LABELS
        return tuple(management_operational_labels(len(positions)))

    def __init__(self, config: RecurrentPPOConfig) -> None:
        self.config = config
        self._policy_init_path: Path | None = None
        self._policy_init_payload: dict[str, Any] | None = None
        self._policy_init_checkpoint_config: PolicyV1Config | None = None
        self._policy_init_summary: dict[str, Any] | None = None
        if str(config.policy_init_checkpoint).strip():
            self._policy_init_path = Path(config.policy_init_checkpoint).resolve()
            self._policy_init_payload = load_policy_init_checkpoint(
                self._policy_init_path
            )
            self._policy_init_checkpoint_config = policy_init_config(
                self._policy_init_payload
            )
        self.ppo_action_names = (
            OPERATIONAL_ACTION_NAME_ORDER
            if bool(config.ppo_operational_actions_only)
            else ACTION_NAME_ORDER
        )
        if not bool(config.semantic_action_heads_enabled):
            semantic_aux = (
                float(config.entry_semantic_coef),
                float(config.entry_semantic_coef_final),
                float(config.management_semantic_coef),
                float(config.management_semantic_coef_final),
            )
            if any(value != 0.0 for value in semantic_aux):
                raise ValueError(
                    "semantic_action_heads_enabled=False requires all semantic auxiliary coefficients to be zero."
                )
        if not bool(config.oracle_heads_enabled):
            oracle_aux = (
                float(config.oracle_coef),
                float(config.oracle_usage_coef),
                float(config.oracle_agreement_coef),
            )
            if any(value != 0.0 for value in oracle_aux):
                raise ValueError(
                    "oracle_heads_enabled=False requires oracle/usage/agreement coefficients to be zero."
                )
        self.artifacts = ArtifactLayout(config.artifact_root, config.experiment_tag)
        # Keep the trainer log immediately inspectable while a long run is active.
        # Head/env logs can stay buffered, but update diagnostics are operator-facing.
        self.logger = JsonlLogger(self.artifacts.trainer_log, flush_every_n_events=1)
        self.process_tuning_status = self._configure_process_tuning(config)
        if self.process_tuning_status:
            self.logger.log("process_tuning", self.process_tuning_status)
        self.head_loggers = {
            "entry_operational": JsonlLogger(self.artifacts.entry_operational_log, flush_every_n_events=8),
            "entry_semantic": JsonlLogger(self.artifacts.entry_semantic_log, flush_every_n_events=8),
            "management_operational": JsonlLogger(self.artifacts.management_operational_log, flush_every_n_events=8),
            "management_semantic": JsonlLogger(self.artifacts.management_semantic_log, flush_every_n_events=8),
            "oracle": JsonlLogger(self.artifacts.oracle_log, flush_every_n_events=8),
            "entry_outcome": JsonlLogger(self.artifacts.entry_outcome_log, flush_every_n_events=8),
        }
        self.device = resolve_device(config.device)
        self.cuda_backend_status = self._configure_cuda_backends(config)
        self.logger.log("cuda_backend_config", self.cuda_backend_status)
        # Optional collect-path profiling (opt-in). When disabled, accumulators
        # stay ``None`` so the hot path's ``is not None`` guards short-circuit
        # at ~5ns each.
        self._profile_collect = bool(config.profile_collect)
        self._profile_accum: dict[str, int] | None = {} if self._profile_collect else None
        self._set_seed(config.seed)

        env_config = RevivalConfig(
            bundle_path=config.bundle_path,
            metadata_path=config.metadata_path,
            position_slots=config.position_slots,
            split=config.env_split,
            episode_max_steps=config.env_episode_max_steps,
            random_reset=False,
            seed=config.seed,
            stop_points=config.stop_points,
            target_points=config.target_points,
            slippage_points=config.slippage_points,
            raw_account_zero_spread=config.raw_account_zero_spread,
            session_breakdown_setup_enabled=config.session_breakdown_setup_enabled,
            session_breakdown_timezone=config.session_breakdown_timezone,
            session_breakdown_start_minute=config.session_breakdown_start_minute,
            session_breakdown_range_minutes=config.session_breakdown_range_minutes,
            session_breakdown_trade_minutes=config.session_breakdown_trade_minutes,
            session_breakdown_stop_atr_multiple=config.session_breakdown_stop_atr_multiple,
            session_breakdown_min_stop_points=config.session_breakdown_min_stop_points,
            session_breakdown_target_enabled=config.session_breakdown_target_enabled,
            session_breakdown_target_reference_r=config.session_breakdown_target_reference_r,
            session_breakdown_max_hold_bars=config.session_breakdown_max_hold_bars,
            session_breakdown_force_close_on_horizon=(
                config.session_breakdown_force_close_on_horizon
            ),
            session_breakdown_teacher_management_targets=(
                config.session_breakdown_teacher_management_targets
            ),
            session_breakdown_reentry_enabled=(
                config.session_breakdown_reentry_enabled
            ),
            session_breakdown_reentry_depth_atr=(
                config.session_breakdown_reentry_depth_atr
            ),
            session_breakdown_reentry_end_minutes=(
                config.session_breakdown_reentry_end_minutes
            ),
            session_breakdown_reentry_wait_bars_after_exit=(
                config.session_breakdown_reentry_wait_bars_after_exit
            ),
            session_breakdown_max_entries_per_day=(
                config.session_breakdown_max_entries_per_day
            ),
            session_breakdown_reentry_supervision_weight=(
                config.session_breakdown_reentry_supervision_weight
            ),
            session_breakdown_discovery_enabled=(
                config.session_breakdown_discovery_enabled
            ),
            session_breakdown_discovery_start_minute=(
                config.session_breakdown_discovery_start_minute
            ),
            session_breakdown_discovery_end_minute=(
                config.session_breakdown_discovery_end_minute
            ),
            session_breakdown_discovery_impulse_bars=(
                config.session_breakdown_discovery_impulse_bars
            ),
            session_breakdown_discovery_impulse_atr_multiple=(
                config.session_breakdown_discovery_impulse_atr_multiple
            ),
            session_breakdown_discovery_breakout_lookback_bars=(
                config.session_breakdown_discovery_breakout_lookback_bars
            ),
            session_breakdown_discovery_armed_bars=(
                config.session_breakdown_discovery_armed_bars
            ),
            session_breakdown_discovery_max_close_location=(
                config.session_breakdown_discovery_max_close_location
            ),
            session_breakdown_discovery_stop_atr_multiple=(
                config.session_breakdown_discovery_stop_atr_multiple
            ),
            session_breakdown_discovery_max_hold_bars=(
                config.session_breakdown_discovery_max_hold_bars
            ),
            session_breakdown_discovery_max_entries_per_day=(
                config.session_breakdown_discovery_max_entries_per_day
            ),
            session_breakdown_discovery_min_entry_gap_bars=(
                config.session_breakdown_discovery_min_entry_gap_bars
            ),
            session_breakdown_max_concurrent_positions=(
                config.session_breakdown_max_concurrent_positions
            ),
            session_breakdown_source_slot_routing_enabled=(
                config.session_breakdown_source_slot_routing_enabled
            ),
            regime_envelope_enabled=config.regime_envelope_enabled,
            regime_envelope_low_atr_threshold_points=config.regime_envelope_low_atr_threshold_points,
            regime_envelope_high_atr_threshold_points=config.regime_envelope_high_atr_threshold_points,
            regime_envelope_low_stop_points=config.regime_envelope_low_stop_points,
            regime_envelope_low_target_points=config.regime_envelope_low_target_points,
            regime_envelope_mid_stop_points=config.regime_envelope_mid_stop_points,
            regime_envelope_mid_target_points=config.regime_envelope_mid_target_points,
            regime_envelope_high_stop_points=config.regime_envelope_high_stop_points,
            regime_envelope_high_target_points=config.regime_envelope_high_target_points,
            barrier_grace_bars=getattr(config, "barrier_grace_bars", 0),
            enforce_max_hold_exit=config.enforce_max_hold_exit,
            management_long_max_hold_grace_enabled=(
                config.management_long_max_hold_grace_enabled
            ),
            management_long_max_hold_grace_bars=(
                config.management_long_max_hold_grace_bars
            ),
            management_long_max_hold_grace_min_pnl_to_target=(
                config.management_long_max_hold_grace_min_pnl_to_target
            ),
            management_long_max_hold_grace_min_mfe_to_target=(
                config.management_long_max_hold_grace_min_mfe_to_target
            ),
            management_long_max_hold_grace_min_retained_mfe=(
                config.management_long_max_hold_grace_min_retained_mfe
            ),
            defer_episode_truncation_until_flat=config.defer_episode_truncation_until_flat,
            fixed_post_close_cooldown_bars=getattr(config, "fixed_post_close_cooldown_bars", 0),
            management_only_episodes_path=config.management_only_episodes_path,
            management_only_cost_points=config.management_only_cost_points,
            management_only_end_on_close=config.management_only_end_on_close,
            management_only_min_manual_close_bars=config.management_only_min_manual_close_bars,
            management_only_side_filter=config.management_only_side_filter,
            management_teacher_labels_path=config.management_teacher_labels_path,
            management_teacher_delta_reward_enabled=config.management_teacher_delta_reward_enabled,
            management_teacher_delta_reward_scale=config.management_teacher_delta_reward_scale,
            management_teacher_delta_reward_clip=config.management_teacher_delta_reward_clip,
            management_signal_persistence_bars=config.management_signal_persistence_bars,
            free_management_closes=config.free_management_closes,
            management_target_slot_only_mask_enabled=(
                config.management_target_slot_only_mask_enabled
            ),
            min_manual_close_bars=config.min_manual_close_bars,
            management_manual_close_deferral_bars=(
                config.management_manual_close_deferral_bars
            ),
            ignore_semantic_reward_signals=config.ignore_semantic_reward_signals,
            management_risk_cut_min_hold_bars=config.management_risk_cut_min_hold_bars,
            management_risk_cut_max_pnl_to_stop=config.management_risk_cut_max_pnl_to_stop,
            management_risk_cut_min_atr_to_stop=config.management_risk_cut_min_atr_to_stop,
            management_take_profit_min_hold_bars=config.management_take_profit_min_hold_bars,
            management_take_profit_hard_pnl_to_target=config.management_take_profit_hard_pnl_to_target,
            management_take_profit_soft_pnl_to_target=config.management_take_profit_soft_pnl_to_target,
            management_take_profit_soft_mfe_to_target=config.management_take_profit_soft_mfe_to_target,
            management_take_profit_retrace_fraction=config.management_take_profit_retrace_fraction,
            management_regime_flip_min_hold_bars=config.management_regime_flip_min_hold_bars,
            management_regime_flip_min_pnl_to_target=config.management_regime_flip_min_pnl_to_target,
            management_regime_flip_min_mfe_to_target=config.management_regime_flip_min_mfe_to_target,
            management_giveback_min_hold_bars=config.management_giveback_min_hold_bars,
            management_giveback_min_mfe_to_target=config.management_giveback_min_mfe_to_target,
            management_giveback_max_pnl_to_mfe=config.management_giveback_max_pnl_to_mfe,
            management_giveback_dry_run=config.management_giveback_dry_run,
            sft_late_giveback_enabled=config.sft_late_giveback_enabled,
            sft_late_giveback_checkpoint=config.sft_late_giveback_checkpoint,
            sft_late_giveback_device=config.sft_late_giveback_device,
            sft_late_giveback_score_threshold=config.sft_late_giveback_score_threshold,
            sft_late_giveback_operational=config.sft_late_giveback_operational,
            management_win_guard_enabled=config.management_win_guard_enabled,
            management_win_guard_min_hold_bars=config.management_win_guard_min_hold_bars,
            management_win_guard_min_mfe_to_target=config.management_win_guard_min_mfe_to_target,
            management_win_guard_min_pnl_to_target=config.management_win_guard_min_pnl_to_target,
            management_win_guard_max_pnl_to_mfe=config.management_win_guard_max_pnl_to_mfe,
            management_win_guard_adverse_pressure=config.management_win_guard_adverse_pressure,
            management_time_decay_min_bars=config.management_time_decay_min_bars,
            management_time_decay_max_abs_pnl_to_stop=config.management_time_decay_max_abs_pnl_to_stop,
            management_time_decay_max_mfe_to_target=config.management_time_decay_max_mfe_to_target,
            management_long_activity_exit_enabled=config.management_long_activity_exit_enabled,
            management_long_activity_exit_min_hold_bars=config.management_long_activity_exit_min_hold_bars,
            management_long_activity_exit_min_mfe_to_target=config.management_long_activity_exit_min_mfe_to_target,
            management_long_activity_exit_min_pnl_to_target=config.management_long_activity_exit_min_pnl_to_target,
            management_long_activity_exit_max_pnl_to_mfe=config.management_long_activity_exit_max_pnl_to_mfe,
            management_long_activity_exit_adverse_pressure=config.management_long_activity_exit_adverse_pressure,
            management_long_activity_oracle_agree_min_hold_bars=config.management_long_activity_oracle_agree_min_hold_bars,
            management_long_activity_oracle_agree_min_mfe_to_target=config.management_long_activity_oracle_agree_min_mfe_to_target,
            management_long_activity_oracle_agree_min_pnl_to_target=config.management_long_activity_oracle_agree_min_pnl_to_target,
            management_long_activity_oracle_agree_max_pnl_to_mfe=config.management_long_activity_oracle_agree_max_pnl_to_mfe,
            management_long_activity_oracle_agree_adverse_pressure=config.management_long_activity_oracle_agree_adverse_pressure,
            management_tp_extension_enabled=config.management_tp_extension_enabled,
            management_tp_extension_min_hold_bars=config.management_tp_extension_min_hold_bars,
            management_tp_extension_min_mfe_to_target=config.management_tp_extension_min_mfe_to_target,
            management_tp_extension_min_pnl_to_target=config.management_tp_extension_min_pnl_to_target,
            management_tp_extension_min_retained_mfe=config.management_tp_extension_min_retained_mfe,
            management_tp_extension_max_hold_bars=config.management_tp_extension_max_hold_bars,
            entry_quality_floor=config.entry_quality_floor,
            entry_long_quality_floor=config.entry_long_quality_floor,
            entry_long_trend_pullback_quality_floor=config.entry_long_trend_pullback_quality_floor,
            entry_long_disabled_semantics=tuple(config.entry_long_disabled_semantics),
            entry_short_disabled_semantics=tuple(config.entry_short_disabled_semantics),
            entry_side_filter=config.entry_side_filter,
            entry_short_breakout_quality_band_filter_enabled=config.entry_short_breakout_quality_band_filter_enabled,
            entry_short_breakout_quality_reject_low_min=config.entry_short_breakout_quality_reject_low_min,
            entry_short_breakout_quality_reject_low_max=config.entry_short_breakout_quality_reject_low_max,
            entry_short_breakout_quality_reject_mid_min=config.entry_short_breakout_quality_reject_mid_min,
            entry_short_breakout_quality_reject_mid_max=config.entry_short_breakout_quality_reject_mid_max,
            entry_short_breakout_quality_reject_high_min=config.entry_short_breakout_quality_reject_high_min,
            entry_short_breakout_quality_reject_high_max=config.entry_short_breakout_quality_reject_high_max,
            entry_short_breakout_quality_reject_top_min=config.entry_short_breakout_quality_reject_top_min,
            entry_short_breakout_quality_reject_top_max=config.entry_short_breakout_quality_reject_top_max,
            entry_long_breakout_quality_band_filter_enabled=config.entry_long_breakout_quality_band_filter_enabled,
            entry_long_breakout_quality_reject_low_min=config.entry_long_breakout_quality_reject_low_min,
            entry_long_breakout_quality_reject_low_max=config.entry_long_breakout_quality_reject_low_max,
            entry_long_breakout_quality_reject_mid_min=config.entry_long_breakout_quality_reject_mid_min,
            entry_long_breakout_quality_reject_mid_max=config.entry_long_breakout_quality_reject_mid_max,
            entry_long_breakout_quality_reject_high_min=config.entry_long_breakout_quality_reject_high_min,
            entry_long_breakout_quality_reject_high_max=config.entry_long_breakout_quality_reject_high_max,
            entry_long_breakout_quality_reject_top_min=config.entry_long_breakout_quality_reject_top_min,
            entry_long_breakout_quality_reject_top_max=config.entry_long_breakout_quality_reject_top_max,
            entry_long_breakout_htf_trend_filter_enabled=config.entry_long_breakout_htf_trend_filter_enabled,
            entry_long_breakout_htf_h4_delta_min_points=config.entry_long_breakout_htf_h4_delta_min_points,
            entry_long_breakout_htf_d1_delta_min_points=config.entry_long_breakout_htf_d1_delta_min_points,
            entry_long_breakout_htf_sma_gap_min_points=config.entry_long_breakout_htf_sma_gap_min_points,
            entry_long_breakout_htf_sma_slope_min_points=config.entry_long_breakout_htf_sma_slope_min_points,
            entry_long_breakout_htf_breakout240_min=config.entry_long_breakout_htf_breakout240_min,
            entry_long_range_quality_band_filter_enabled=config.entry_long_range_quality_band_filter_enabled,
            entry_long_range_quality_reject_low_min=config.entry_long_range_quality_reject_low_min,
            entry_long_range_quality_reject_low_max=config.entry_long_range_quality_reject_low_max,
            entry_long_range_quality_reject_mid_min=config.entry_long_range_quality_reject_mid_min,
            entry_long_range_quality_reject_mid_max=config.entry_long_range_quality_reject_mid_max,
            entry_short_quality_floor=config.entry_short_quality_floor,
            entry_quality_margin=config.entry_quality_margin,
            entry_short_quality_margin=config.entry_short_quality_margin,
            entry_long_regime_bonus_scale=config.entry_long_regime_bonus_scale,
            entry_short_regime_penalty_scale=config.entry_short_regime_penalty_scale,
            entry_short_early_session_penalty=config.entry_short_early_session_penalty,
            entry_outcome_target_mode=config.entry_outcome_target_mode,
            entry_outcome_horizon_bars=config.entry_outcome_horizon_bars,
            entry_outcome_neutral_ev_band_points=config.entry_outcome_neutral_ev_band_points,
            entry_outcome_good_mfe_to_target=config.entry_outcome_good_mfe_to_target,
            entry_outcome_good_max_mae_to_stop=config.entry_outcome_good_max_mae_to_stop,
            entry_outcome_bad_max_mfe_to_target=config.entry_outcome_bad_max_mfe_to_target,
            entry_outcome_bad_min_mae_to_stop=config.entry_outcome_bad_min_mae_to_stop,
            build_entry_outcome_targets=not bool(config.regime_envelope_enabled),
            hard_mask_inactive_entries=config.hard_mask_inactive_entries,
            reward_no_edge_entry_penalty=config.reward_no_edge_entry_penalty,
            reward_negative_quality_penalty_scale=config.reward_negative_quality_penalty_scale,
            reward_negative_quality_fixed_penalty=config.reward_negative_quality_fixed_penalty,
            reward_negative_quality_penalty_clip=config.reward_negative_quality_penalty_clip,
            reward_realized_pnl_scale=config.reward_realized_pnl_scale,
            reward_unrealized_delta_scale=config.reward_unrealized_delta_scale,
            reward_use_equity_delta=config.reward_use_equity_delta,
            reward_shift_execution_cost_to_entry=config.reward_shift_execution_cost_to_entry,
            reward_equity_delta_scale=config.reward_equity_delta_scale,
            reward_equity_delta_clip=config.reward_equity_delta_clip,
            reward_drawdown_scale=config.reward_drawdown_scale,
            reward_false_manual_close_penalty=config.reward_false_manual_close_penalty,
            reward_churn_penalty_per_event=config.reward_churn_penalty_per_event,
            reward_auto_target_penalty=config.reward_auto_target_penalty,
            reward_auto_stop_penalty=config.reward_auto_stop_penalty,
            reward_hedge_quality_bonus=config.reward_hedge_quality_bonus,
            reward_hedge_quality_penalty=config.reward_hedge_quality_penalty,
            reward_valid_entry_bonus=config.reward_valid_entry_bonus,
            reward_missed_entry_opportunity_penalty=config.reward_missed_entry_opportunity_penalty,
            reward_positive_quality_bonus_scale=config.reward_positive_quality_bonus_scale,
            reward_quick_close_penalty=config.reward_quick_close_penalty,
            reward_quick_close_min_hold_bars=config.reward_quick_close_min_hold_bars,
            reward_winner_target_capture_bonus_scale=config.reward_winner_target_capture_bonus_scale,
            reward_winner_target_capture_bonus_clip=config.reward_winner_target_capture_bonus_clip,
            reward_low_target_capture_penalty_scale=config.reward_low_target_capture_penalty_scale,
            reward_low_target_capture_threshold=config.reward_low_target_capture_threshold,
            reward_low_mfe_capture_penalty_scale=config.reward_low_mfe_capture_penalty_scale,
            reward_low_mfe_capture_threshold=config.reward_low_mfe_capture_threshold,
            reward_premature_winner_retrace_penalty_scale=config.reward_premature_winner_retrace_penalty_scale,
            reward_premature_winner_min_mfe_points=config.reward_premature_winner_min_mfe_points,
            reward_premature_winner_retrace_threshold=config.reward_premature_winner_retrace_threshold,
            reward_short_winner_capture_scale=config.reward_short_winner_capture_scale,
            reward_high_sl_usage_penalty_scale=config.reward_high_sl_usage_penalty_scale,
            reward_high_sl_usage_threshold=config.reward_high_sl_usage_threshold,
            reward_loser_giveback_penalty_scale=config.reward_loser_giveback_penalty_scale,
            reward_loser_giveback_min_mfe_to_target=config.reward_loser_giveback_min_mfe_to_target,
            reward_loser_giveback_min_sl_usage=config.reward_loser_giveback_min_sl_usage,
            reward_capture_penalty_clip=config.reward_capture_penalty_clip,
            trading_day_bars=config.trading_day_bars,
            log_forward_close_counterfactuals=config.log_forward_close_counterfactuals,
            forward_close_counterfactual_horizons=tuple(config.forward_close_counterfactual_horizons),
            log_dir=str(self.artifacts.env_logs),
            run_name=config.experiment_tag,
        )
        self.env_config = env_config
        self.env = RevivalEnv(env_config)
        if self._profile_collect:
            # Env-side accumulator is a plain dict shared with the env.
            # When ``profile_collect`` is OFF this stays ``None`` so the env's
            # hot path guards short-circuit.
            self.env._profile_accum = self._profile_accum
        self.policy = PolicyV1(
            PolicyV1Config(
                market_features_dim=self.env.market_features_dim,
                position_features_dim=self.env.position_features_dim,
                position_legacy_dim=(
                    self.env.position_legacy_features_dim
                    if len(self.env.positions) > LEGACY_POSITION_SLOTS
                    else 0
                ),
                management_slot_count=len(self.env.positions),
                management_operational_dim=len(self.management_action_labels),
                bypass_features_dim=self.env.bypass_features_dim,
                actor_sequence_core=config.actor_sequence_core,
                actor_stem_dim=config.actor_stem_dim,
                actor_lstm_hidden_dim=config.actor_lstm_hidden_dim,
                actor_gru_hidden_dim=config.actor_gru_hidden_dim,
                actor_fusion_dim=config.actor_fusion_dim,
                critic_stem_dim=config.critic_stem_dim,
                critic_gru_hidden_dim=config.critic_gru_hidden_dim,
                critic_uses_oracle_feature=config.critic_uses_oracle_feature,
                head_hidden_dim=config.head_hidden_dim,
                purpose_action_heads_enabled=config.purpose_action_heads_enabled,
                semantic_action_heads_enabled=config.semantic_action_heads_enabled,
                entry_initial_short_bias=config.entry_initial_short_bias,
                entry_initial_hold_bias=config.entry_initial_hold_bias,
                entry_initial_buy_bias=config.entry_initial_buy_bias,
                management_initial_hold_bias=config.management_initial_hold_bias,
                management_initial_close1_bias=config.management_initial_close1_bias,
                management_initial_close2_bias=config.management_initial_close2_bias,
                actor_retnet_decay=config.actor_retnet_decay,
                actor_mamba_decay=config.actor_mamba_decay,
                actor_mamba_d_state=config.actor_mamba_d_state,
                actor_mamba_expand=config.actor_mamba_expand,
                actor_mamba_conv_kernel=config.actor_mamba_conv_kernel,
                actor_mamba_dt_min=config.actor_mamba_dt_min,
                actor_mamba_dt_max=config.actor_mamba_dt_max,
                actor_mamba_dt_init_floor=config.actor_mamba_dt_init_floor,
                actor_xlstm_layers=config.actor_xlstm_layers,
                actor_xlstm_expansion=config.actor_xlstm_expansion,
                hybrid_branch_hidden_dim=config.hybrid_branch_hidden_dim,
                hybrid_fusion_hidden_dim=config.hybrid_fusion_hidden_dim,
                hybrid_mamba_d_state=config.hybrid_mamba_d_state,
                hybrid_mamba_expand=config.hybrid_mamba_expand,
                hybrid_mamba_conv_kernel=config.hybrid_mamba_conv_kernel,
                hybrid_retnet_decay=config.hybrid_retnet_decay,
                hybrid_gate_hidden_dim=config.hybrid_gate_hidden_dim,
                hybrid_gate_state_dim=config.hybrid_gate_state_dim,
                hybrid_gate_dt_min=config.hybrid_gate_dt_min,
                hybrid_gate_dt_max=config.hybrid_gate_dt_max,
                hybrid_gate_residual_scale=config.hybrid_gate_residual_scale,
                hybrid_gate_min_branch_weight=config.hybrid_gate_min_branch_weight,
                hybrid_gate_temperature=config.hybrid_gate_temperature,
                long_context_drop_gru_prob=config.long_context_drop_gru_prob,
                long_context_drop_long_prob=config.long_context_drop_long_prob,
                entry_uses_position_embedding=config.entry_uses_position_embedding,
                decision_fusion_enabled=config.decision_fusion_enabled,
                decision_fusion_hidden_dim=config.decision_fusion_hidden_dim,
                oracle_entry_residual_enabled=config.oracle_entry_residual_enabled,
                oracle_entry_residual_hidden_dim=config.oracle_entry_residual_hidden_dim,
                oracle_entry_residual_cap=config.oracle_entry_residual_cap,
                oracle_fast_context_dim=self.env.oracle_fast_context_dim,
                oracle_mid_context_dim=self.env.oracle_mid_context_dim,
                oracle_slow_context_dim=self.env.oracle_slow_context_dim,
                oracle_heads_enabled=config.oracle_heads_enabled,
                oracle_prior_strength=config.oracle_prior_strength,
                oracle_prior_activation_threshold=config.oracle_prior_activation_threshold,
                oracle_prior_fast_weight=config.oracle_prior_fast_weight,
                oracle_prior_mid_weight=config.oracle_prior_mid_weight,
                oracle_prior_slow_weight=config.oracle_prior_slow_weight,
                oracle_prior_signal_gain=config.oracle_prior_signal_gain,
                oracle_prior_min_strength=config.oracle_prior_min_strength,
                oracle_prior_min_activeness=config.oracle_prior_min_activeness,
                oracle_prior_hold_strength=config.oracle_prior_hold_strength,
                oracle_prior_opposite_penalty=config.oracle_prior_opposite_penalty,
                oracle_weak_long_penalty_enabled=config.oracle_weak_long_penalty_enabled,
                oracle_weak_long_penalty_floor_score=config.oracle_weak_long_penalty_floor_score,
                oracle_weak_long_penalty_target_score=config.oracle_weak_long_penalty_target_score,
                oracle_weak_long_buy_penalty=config.oracle_weak_long_buy_penalty,
                oracle_weak_long_hold_bonus=config.oracle_weak_long_hold_bonus,
                oracle_mid_long_penalty_enabled=config.oracle_mid_long_penalty_enabled,
                oracle_mid_long_penalty_min_score=config.oracle_mid_long_penalty_min_score,
                oracle_mid_long_penalty_max_score=config.oracle_mid_long_penalty_max_score,
                oracle_mid_long_buy_penalty=config.oracle_mid_long_buy_penalty,
                oracle_mid_long_hold_bonus=config.oracle_mid_long_hold_bonus,
                decision_oracle_feature_scale=config.decision_oracle_feature_scale,
                oracle_disagree_veto_enabled=config.oracle_disagree_veto_enabled,
                oracle_disagree_veto_threshold=config.oracle_disagree_veto_threshold,
                oracle_disagree_veto_threshold_short=config.oracle_disagree_veto_threshold_short,
                oracle_disagree_veto_threshold_long=config.oracle_disagree_veto_threshold_long,
                oracle_short_confirmation_required=config.oracle_short_confirmation_required,
                oracle_short_confirmation_max_score=config.oracle_short_confirmation_max_score,
                oracle_short_confirmation_min_prob=config.oracle_short_confirmation_min_prob,
                oracle_long_confirmation_required=config.oracle_long_confirmation_required,
                oracle_long_confirmation_min_score=config.oracle_long_confirmation_min_score,
                oracle_long_confirmation_min_prob=config.oracle_long_confirmation_min_prob,
                entry_outcome_enabled=config.entry_outcome_enabled,
                entry_outcome_prior_strength=config.entry_outcome_prior_strength,
                entry_outcome_hold_strength=config.entry_outcome_hold_strength,
                entry_outcome_veto_enabled=config.entry_outcome_veto_enabled,
                entry_outcome_veto_bad_prob=config.entry_outcome_veto_bad_prob,
                entry_outcome_veto_good_prob=config.entry_outcome_veto_good_prob,
                entry_outcome_veto_bad_prob_long=config.entry_outcome_veto_bad_prob_long,
                entry_outcome_veto_good_prob_long=config.entry_outcome_veto_good_prob_long,
                entry_outcome_veto_bad_prob_short=config.entry_outcome_veto_bad_prob_short,
                entry_outcome_veto_good_prob_short=config.entry_outcome_veto_good_prob_short,
                entry_outcome_veto_min_scale=config.entry_outcome_veto_min_scale,
                market_implicit_zero_reference_dim=(
                    int(
                        self._policy_init_checkpoint_config.market_implicit_zero_reference_dim
                    )
                    if self._policy_init_checkpoint_config is not None
                    else 0
                ),
                market_implicit_zero_keep_indices=(
                    tuple(
                        self._policy_init_checkpoint_config.market_implicit_zero_keep_indices
                    )
                    if self._policy_init_checkpoint_config is not None
                    else ()
                ),
            )
        ).to(self.device)
        self.oracle_side_targets_by_horizon = self._build_oracle_side_targets_by_horizon()
        self.oracle_class_weights = self._compute_oracle_class_weights()
        self.entry_outcome_class_weights = self._compute_entry_outcome_class_weights()
        self.late_continuation_targets = self._build_late_continuation_targets()
        self.late_continuation_pos_weight = self._compute_late_continuation_pos_weight()
        self.oracle_aux_start_indices, self.oracle_aux_start_indices_by_horizon = self._build_oracle_aux_start_indices()
        self.obs_normalizer = EnhancedVecNormalize.from_metadata(
            self.env.metadata,
            market_features_dim=self.env.market_features_dim,
            position_features_dim=self.env.position_features_dim,
            bypass_features_dim=self.env.bypass_features_dim,
            oracle_fast_context_dim=self.env.oracle_fast_context_dim,
            oracle_mid_context_dim=self.env.oracle_mid_context_dim,
            oracle_slow_context_dim=self.env.oracle_slow_context_dim,
            micro_window=self.env.micro_window,
            config=EnhancedVecNormalizeConfig(
                ema_decay=config.obs_norm_ema_decay,
                epsilon=config.obs_norm_epsilon,
                market_clip_obs=config.obs_norm_clip_market,
                position_clip_obs=config.obs_norm_clip_position,
                bypass_clip_obs=config.obs_norm_clip_bypass,
                oracle_context_clip_obs=config.obs_norm_clip_oracle_context,
                normalize_oracle_contexts=config.obs_norm_oracle_contexts,
            ),
            training=config.env_split == "train",
        )
        if bool(config.raw_account_zero_spread):
            self.obs_normalizer.force_constant_features(
                "market_features",
                self.env.raw_spread_market_feature_indices(),
                value=0.0,
            )
        if self._policy_init_payload is not None:
            validate_policy_init_config(
                self.policy.config,
                self._policy_init_payload,
            )
            self.policy.load_state_dict(
                self._policy_init_payload["policy_state_dict"],
                strict=True,
            )
            if bool(config.policy_init_load_normalizer):
                self.obs_normalizer.load_state_dict(
                    self._policy_init_payload["obs_normalizer_state"]
                )
            if bool(config.raw_account_zero_spread):
                self.obs_normalizer.force_constant_features(
                    "market_features",
                    self.env.raw_spread_market_feature_indices(),
                    value=0.0,
                )
            source_trainer_state = self._policy_init_payload.get(
                "trainer_state", {}
            )
            source_global_step = (
                int(source_trainer_state.get("global_step", 0))
                if isinstance(source_trainer_state, Mapping)
                else 0
            )
            self._policy_init_summary = {
                "checkpoint_path": str(self._policy_init_path),
                "source_global_step": source_global_step,
                "source_market_features_dim": int(
                    self._policy_init_checkpoint_config.market_features_dim
                ),
                "source_optimizer_loaded": False,
                "source_trainer_state_loaded": False,
                "source_recurrent_state_loaded": False,
                "normalizer_loaded": bool(config.policy_init_load_normalizer),
                "normalizer_source": (
                    "checkpoint"
                    if bool(config.policy_init_load_normalizer)
                    else "current_metadata"
                ),
            }
            self._policy_init_payload = None
        (
            self.actor_optimizer_parameters,
            self.critic_optimizer_parameters,
        ) = self._partition_optimizer_parameters(self.policy)
        self.optimizer = torch.optim.Adam(
            [
                {
                    "params": self.actor_optimizer_parameters,
                    "lr": float(config.learning_rate),
                    "optimizer_role": "actor_shared",
                    "adaptive_lr": True,
                },
                {
                    "params": self.critic_optimizer_parameters,
                    "lr": float(config.critic_learning_rate),
                    "optimizer_role": "critic",
                    "adaptive_lr": False,
                },
            ]
        )
        self.use_mixed_precision = config.mixed_precision and self.device.type == "cuda"
        self.grad_scaler = torch.amp.GradScaler("cuda", enabled=self.use_mixed_precision)

        self.state = TrainerState(next_checkpoint_step=config.checkpoint_every_steps)
        self.current_obs: dict[str, Any] | None = None
        self.current_policy_state = self.policy.initial_state(1, device=self.device)
        self._train_started_at = time.monotonic()
        self._last_terminal_render = 0.0
        self._next_terminal_log_step = config.terminal_log_every_steps if config.terminal_log_every_steps > 0 else None
        self._last_progress_line_length = 0
        self._progress_poll_stride = 32
        self._next_progress_poll_step = 0
        self._last_progress_step = 0
        self._last_progress_time = self._train_started_at
        self._display_step_rate = 0.0
        self._startup_mode = "unknown"
        self._startup_checkpoint: str | None = None
        self._startup_summary: dict[str, Any] = {}
        step_feature_dims = {
            "market_features": self.env.market_features_dim,
            "position_features": self.env.position_features_dim,
            "bypass_features": self.env.bypass_features_dim,
            "oracle_context_fast": self.env.oracle_fast_context_dim,
            "oracle_context_mid": self.env.oracle_mid_context_dim,
            "oracle_context_slow": self.env.oracle_slow_context_dim,
        }
        self._step_feature_cpu_slices: dict[str, np.ndarray] = {}
        step_feature_offsets: dict[str, tuple[int, int]] = {}
        feature_cursor = 0
        for name, dim in step_feature_dims.items():
            step_feature_offsets[name] = (feature_cursor, feature_cursor + int(dim))
            feature_cursor += int(dim)
        if self.device.type == "cuda":
            self._step_feature_cpu_tensor = torch.empty(
                feature_cursor, dtype=torch.float32, pin_memory=True
            )
            self._step_feature_cpu_buffer = self._step_feature_cpu_tensor.numpy()
        else:
            self._step_feature_cpu_buffer = np.empty(feature_cursor, dtype=np.float32)
            self._step_feature_cpu_tensor = torch.from_numpy(self._step_feature_cpu_buffer)
        self._step_feature_buffer = torch.empty((1, feature_cursor), dtype=torch.float32, device=self.device)
        for name, (start, end) in step_feature_offsets.items():
            self._step_feature_cpu_slices[name] = self._step_feature_cpu_buffer[start:end]
        self._step_market_buffer = self._step_feature_buffer[:, step_feature_offsets["market_features"][0] : step_feature_offsets["market_features"][1]]
        self._step_position_buffer = self._step_feature_buffer[:, step_feature_offsets["position_features"][0] : step_feature_offsets["position_features"][1]]
        self._step_bypass_buffer = self._step_feature_buffer[:, step_feature_offsets["bypass_features"][0] : step_feature_offsets["bypass_features"][1]]
        self._step_oracle_fast_buffer = self._step_feature_buffer[:, step_feature_offsets["oracle_context_fast"][0] : step_feature_offsets["oracle_context_fast"][1]]
        self._step_oracle_mid_buffer = self._step_feature_buffer[:, step_feature_offsets["oracle_context_mid"][0] : step_feature_offsets["oracle_context_mid"][1]]
        self._step_oracle_slow_buffer = self._step_feature_buffer[:, step_feature_offsets["oracle_context_slow"][0] : step_feature_offsets["oracle_context_slow"][1]]
        self._step_oracle_context_buffers = {
            "fast": self._step_oracle_fast_buffer,
            "mid": self._step_oracle_mid_buffer,
            "slow": self._step_oracle_slow_buffer,
        }
        self._step_episode_start_buffer = torch.empty((1,), dtype=torch.bool, device=self.device)
        step_mask_dims = {
            "entry_operational": len(ENTRY_ACTION_LABELS),
            "entry_semantic": len(self.env.metadata["labels"]["entry_semantic"]),
            "management_operational": len(self.management_action_labels),
            "management_semantic": len(self.env.metadata["labels"]["management_semantic"]),
        }
        self._step_mask_cpu_slices: dict[str, np.ndarray] = {}
        step_mask_offsets: dict[str, tuple[int, int]] = {}
        mask_cursor = 0
        for name, dim in step_mask_dims.items():
            step_mask_offsets[name] = (mask_cursor, mask_cursor + int(dim))
            mask_cursor += int(dim)
        if self.device.type == "cuda":
            self._step_mask_cpu_tensor = torch.empty(
                mask_cursor, dtype=torch.bool, pin_memory=True
            )
            self._step_mask_cpu_buffer = self._step_mask_cpu_tensor.numpy()
        else:
            self._step_mask_cpu_buffer = np.empty(mask_cursor, dtype=np.bool_)
            self._step_mask_cpu_tensor = torch.from_numpy(self._step_mask_cpu_buffer)
        self._step_mask_flat_buffer = torch.empty((1, mask_cursor), dtype=torch.bool, device=self.device)
        self._step_mask_buffers = {}
        for name, (start, end) in step_mask_offsets.items():
            self._step_mask_cpu_slices[name] = self._step_mask_cpu_buffer[start:end]
            self._step_mask_buffers[name] = self._step_mask_flat_buffer[:, start:end]

        self.artifacts.config_path.write_text(
            json.dumps(
                {
                    "training_config": asdict(config),
                    "policy_config": asdict(self.policy.config),
                    "env_config": asdict(env_config),
                    "obs_normalizer_config": asdict(self.obs_normalizer.config),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        self.logger.log(
            "run_start",
            {
                "device": str(self.device),
                "artifact_root": str(self.artifacts.root),
                "experiment_tag": config.experiment_tag,
                "training_config": asdict(config),
                "policy_config": asdict(self.policy.config),
                "env_config": asdict(env_config),
                "obs_normalizer_config": asdict(self.obs_normalizer.config),
                "obs_normalizer_path": str(self.artifacts.obs_normalizer_json),
            },
        )
        for head_name, logger in self.head_loggers.items():
            logger.log(
                "run_start",
                {
                    "head": head_name,
                    "device": str(self.device),
                    "experiment_tag": config.experiment_tag,
                    "training_config": asdict(config),
                    "policy_config": asdict(self.policy.config),
                    "env_config": asdict(env_config),
                    "obs_normalizer_config": asdict(self.obs_normalizer.config),
                },
            )
        self._print_console_banner()
        self._initialize_runtime()
        self.logger.log("startup_summary", self._startup_summary)
        self._print_startup_summary()
        self.obs_normalizer.save(self.artifacts.obs_normalizer_json)

    def _configure_cuda_backends(self, config: RecurrentPPOConfig) -> dict[str, Any]:
        cudnn_benchmark = bool(getattr(config, "enable_cudnn_benchmark", False))
        tf32 = bool(getattr(config, "enable_tf32", False))
        is_cuda = self.device.type == "cuda"
        applied = {"cudnn_benchmark": False, "tf32": False}
        if is_cuda:
            if cudnn_benchmark:
                torch.backends.cudnn.benchmark = True
                applied["cudnn_benchmark"] = True
            if tf32:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                applied["tf32"] = True
        return {
            "device_type": self.device.type,
            "requested_cudnn_benchmark": cudnn_benchmark,
            "requested_tf32": tf32,
            "applied_cudnn_benchmark": applied["cudnn_benchmark"],
            "applied_tf32": applied["tf32"],
        }

    def _configure_process_tuning(self, config: RecurrentPPOConfig) -> dict[str, Any]:
        priority = str(config.process_priority or "normal").lower()
        affinity_mask = config.cpu_affinity_mask
        if sys.platform.startswith("win"):
            return self._configure_windows_process_tuning(priority, affinity_mask)

        status: dict[str, Any] = {}
        if affinity_mask is not None:
            mask = int(affinity_mask)
            status["requested_cpu_affinity_mask"] = mask
            try:
                if hasattr(os, "sched_setaffinity"):
                    cpus = {idx for idx in range(mask.bit_length()) if mask & (1 << idx)}
                    os.sched_setaffinity(0, cpus)
                status["cpu_affinity_applied"] = True
            except Exception as exc:
                status["cpu_affinity_applied"] = False
                status["cpu_affinity_error"] = str(exc)
        if priority != "normal":
            status["requested_process_priority"] = priority
            try:
                if sys.platform.startswith("win"):
                    import ctypes

                    priority_classes = {
                        "above_normal": 0x00008000,
                        "high": 0x00000080,
                    }
                    priority_class = priority_classes.get(priority)
                    if priority_class is None:
                        raise ValueError(f"unsupported Windows process priority: {priority}")
                    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                    ok = kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), priority_class)
                    if not ok:
                        raise OSError(ctypes.get_last_error(), "SetPriorityClass failed")
                elif priority in {"above_normal", "high"}:
                    os.nice(-5 if priority == "above_normal" else -10)
                else:
                    raise ValueError(f"unsupported process priority: {priority}")
                status["process_priority_applied"] = True
            except Exception as exc:
                status["process_priority_applied"] = False
                status["process_priority_error"] = str(exc)
        return status

    @staticmethod
    def _configure_windows_process_tuning(priority: str, affinity_mask: int | None) -> dict[str, Any]:
        status: dict[str, Any] = {}
        if priority == "normal" and affinity_mask is None:
            return status

        import ctypes
        from ctypes import wintypes

        priority_classes = {
            "above_normal": 0x00008000,
            "high": 0x00000080,
        }
        priority_names = {
            0x00000040: "idle",
            0x00004000: "below_normal",
            0x00000020: "normal",
            0x00008000: "above_normal",
            0x00000080: "high",
            0x00000100: "realtime",
        }

        dword_ptr = ctypes.c_size_t
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, dword_ptr]
        kernel32.SetProcessAffinityMask.restype = wintypes.BOOL
        kernel32.GetProcessAffinityMask.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(dword_ptr),
            ctypes.POINTER(dword_ptr),
        ]
        kernel32.GetProcessAffinityMask.restype = wintypes.BOOL
        kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.SetPriorityClass.restype = wintypes.BOOL
        kernel32.GetPriorityClass.argtypes = [wintypes.HANDLE]
        kernel32.GetPriorityClass.restype = wintypes.DWORD

        process_handle = kernel32.GetCurrentProcess()

        def record_effective_state() -> None:
            process_mask = dword_ptr()
            system_mask = dword_ptr()
            if kernel32.GetProcessAffinityMask(
                process_handle,
                ctypes.byref(process_mask),
                ctypes.byref(system_mask),
            ):
                status["effective_cpu_affinity_mask"] = int(process_mask.value)
                status["system_cpu_affinity_mask"] = int(system_mask.value)
            else:
                status["effective_cpu_affinity_error"] = str(
                    OSError(ctypes.get_last_error(), "GetProcessAffinityMask failed")
                )

            current_priority = int(kernel32.GetPriorityClass(process_handle))
            if current_priority:
                status["effective_process_priority_class"] = current_priority
                status["effective_process_priority"] = priority_names.get(
                    current_priority,
                    f"unknown_0x{current_priority:x}",
                )
            else:
                status["effective_process_priority_error"] = str(
                    OSError(ctypes.get_last_error(), "GetPriorityClass failed")
                )

        if affinity_mask is not None:
            mask = int(affinity_mask)
            status["requested_cpu_affinity_mask"] = mask
            try:
                ok = kernel32.SetProcessAffinityMask(process_handle, mask)
                if not ok:
                    raise OSError(ctypes.get_last_error(), "SetProcessAffinityMask failed")
                status["cpu_affinity_applied"] = True
            except Exception as exc:
                status["cpu_affinity_applied"] = False
                status["cpu_affinity_error"] = str(exc)

        if priority != "normal":
            status["requested_process_priority"] = priority
            try:
                priority_class = priority_classes.get(priority)
                if priority_class is None:
                    raise ValueError(f"unsupported Windows process priority: {priority}")
                ok = kernel32.SetPriorityClass(process_handle, priority_class)
                if not ok:
                    raise OSError(ctypes.get_last_error(), "SetPriorityClass failed")
                status["process_priority_applied"] = True
            except Exception as exc:
                status["process_priority_applied"] = False
                status["process_priority_error"] = str(exc)

        record_effective_state()
        return status

    def close(self) -> None:
        self.env.close()
        for logger in self.head_loggers.values():
            logger.close()
        self.logger.close()

    def train(self) -> None:
        if getattr(self.config, "experiment_tag", "") in (
            "RevivalRun131_M5xLSTMPPO_RAW_FreshBaseline",
            "RevivalRun132_M5xLSTMPPO_RAW_FullHistoryRiskContext",
        ):
            if self.config.experiment_tag == "RevivalRun132_M5xLSTMPPO_RAW_FullHistoryRiskContext":
                from run132_version_guard import require_start_receipt
            else:
                from run_version_guard import require_start_receipt
            require_start_receipt(self)
        try:
            self._render_progress(phase="boot", force=True)
            while self.state.global_step < self.config.total_timesteps:
                collect_started_at = time.perf_counter()
                rollout = self.collect_rollout()
                collect_finished_at = time.perf_counter()
                metrics = self.update_policy(rollout)
                update_finished_at = time.perf_counter()
                self.state.update += 1
                metrics["collect_seconds"] = collect_finished_at - collect_started_at
                metrics["update_seconds"] = update_finished_at - collect_finished_at
                metrics["iteration_seconds"] = update_finished_at - collect_started_at
                metrics["rollout_steps"] = int(rollout.rewards.numel())
                metrics["time_elapsed_seconds"] = time.perf_counter() - self._train_started_at
                self.logger.log("update", metrics)
                self._print_update_summary(metrics)
                self._render_progress(metrics, phase="rollout complete", force=True)
                self._maybe_save_checkpoint()
            self._save_checkpoint(force=True)
            self._render_progress(phase="complete", force=True, force_newline=True)
            self.logger.log(
                "training_complete",
                {
                    "global_step": self.state.global_step,
                    "update": self.state.update,
                    "dataset_index": self._current_dataset_index(),
                },
            )
        except KeyboardInterrupt:
            self._render_progress(phase="interrupted", force=True, force_newline=True)
            self.logger.log(
                "training_interrupted",
                {
                    "global_step": self.state.global_step,
                    "update": self.state.update,
                    "dataset_index": self._current_dataset_index(),
                },
            )
            if self.current_obs is not None:
                self._save_checkpoint(force=True)
        finally:
            self.close()

    def _profile_tic(self) -> int:
        """Return ``perf_counter_ns()`` when collect profiling is on, else 0.

        Callers pass the returned value to :meth:`_profile_add`; a returned 0
        short-circuits the add path so the OFF case stays nearly free.
        """
        return time.perf_counter_ns() if self._profile_accum is not None else 0

    def _profile_add(self, category: str, t0: int) -> None:
        if t0 and self._profile_accum is not None:
            self._profile_accum[category] = (
                self._profile_accum.get(category, 0) + (time.perf_counter_ns() - t0)
            )

    def _profile_log_update(self, *, rollout_steps: int, collect_wall_ns: int) -> None:
        """Emit a per-update profile summary; called from training loop."""
        if self._profile_accum is None:
            return
        top_level_ns = {
            k: int(v)
            for k, v in self._profile_accum.items()
            if not k.startswith("env.")
        }
        env_internal_ns = {
            k: int(v)
            for k, v in self._profile_accum.items()
            if k.startswith("env.")
        }
        env_phase_keys = {
            "env.apply_bar",
            "env.reward",
            "env.next_obs",
            "env.build_info",
            "env.log_step",
        }
        env_phase_ns = {k: int(v) for k, v in env_internal_ns.items() if k in env_phase_keys}
        obs_internal_ns = {
            k: int(v)
            for k, v in env_internal_ns.items()
            if k not in env_phase_keys
        }
        top_level_accounted_ns = sum(top_level_ns.values())
        env_phase_accounted_ns = sum(env_phase_ns.values())
        obs_internal_accounted_ns = sum(obs_internal_ns.values())
        env_step_ns = int(self._profile_accum.get("env_step", 0))
        env_next_obs_ns = int(self._profile_accum.get("env.next_obs", 0))
        payload: dict[str, Any] = {
            "rollout_steps": int(rollout_steps),
            "collect_wall_ns": int(collect_wall_ns),
            "collect_wall_s": collect_wall_ns / 1e9,
            "categories_ns": {k: int(v) for k, v in self._profile_accum.items()},
            "categories_us_per_step": {
                k: float(v) / max(int(rollout_steps), 1) / 1000.0
                for k, v in self._profile_accum.items()
            },
            "top_level_categories_ns": top_level_ns,
            "top_level_categories_us_per_step": {
                k: float(v) / max(int(rollout_steps), 1) / 1000.0
                for k, v in top_level_ns.items()
            },
            "env_internal_categories_ns": env_internal_ns,
            "env_internal_categories_us_per_step": {
                k: float(v) / max(int(rollout_steps), 1) / 1000.0
                for k, v in env_internal_ns.items()
            },
            "env_phase_categories_ns": env_phase_ns,
            "env_phase_categories_us_per_step": {
                k: float(v) / max(int(rollout_steps), 1) / 1000.0
                for k, v in env_phase_ns.items()
            },
            "obs_internal_categories_ns": obs_internal_ns,
            "obs_internal_categories_us_per_step": {
                k: float(v) / max(int(rollout_steps), 1) / 1000.0
                for k, v in obs_internal_ns.items()
            },
        }
        payload["top_level_accounted_ns"] = int(top_level_accounted_ns)
        payload["top_level_accounted_fraction"] = (
            float(top_level_accounted_ns) / float(collect_wall_ns) if collect_wall_ns > 0 else 0.0
        )
        payload["env_phase_accounted_ns"] = int(env_phase_accounted_ns)
        payload["env_phase_fraction_of_env_step"] = (
            float(env_phase_accounted_ns) / float(env_step_ns) if env_step_ns > 0 else 0.0
        )
        payload["obs_internal_accounted_ns"] = int(obs_internal_accounted_ns)
        payload["obs_internal_fraction_of_next_obs"] = (
            float(obs_internal_accounted_ns) / float(env_next_obs_ns) if env_next_obs_ns > 0 else 0.0
        )
        self.logger.log("collect_profile", payload)
        # Reset for next update.
        self._profile_accum.clear()

    def collect_rollout(self) -> RolloutBatch:
        if self.current_obs is None:
            raise RuntimeError("Trainer must be initialized before collecting rollouts.")
        self._sync_aux_feature_scales()

        rollout_initial_state = clone_policy_state(self.current_policy_state)
        rollout_start_snapshot = self.env.progress_snapshot()
        remaining_steps = max(self.config.total_timesteps - self.state.global_step, 0)
        rollout_limit = min(self.config.n_steps, remaining_steps)
        if rollout_limit <= 0:
            raise RuntimeError("No timesteps remaining for rollout collection.")

        chunk_starts_list = list(range(0, rollout_limit, self.config.sequence_length))
        chunk_lengths_list = [
            min(self.config.sequence_length, rollout_limit - start)
            for start in chunk_starts_list
        ]
        chunk_lookup = {start: idx for idx, start in enumerate(chunk_starts_list)}
        num_chunks = len(chunk_starts_list)

        markets = np.empty((rollout_limit, self.env.market_features_dim), dtype=np.float32)
        positions = np.empty((rollout_limit, self.env.position_features_dim), dtype=np.float32)
        bypasses = np.empty((rollout_limit, self.env.bypass_features_dim), dtype=np.float32)
        oracle_context_fast = np.empty((rollout_limit, self.env.oracle_fast_context_dim), dtype=np.float32)
        oracle_context_mid = np.empty((rollout_limit, self.env.oracle_mid_context_dim), dtype=np.float32)
        oracle_context_slow = np.empty((rollout_limit, self.env.oracle_slow_context_dim), dtype=np.float32)
        oracle_directional_scores = np.empty(rollout_limit, dtype=np.float32)
        episode_starts = np.empty(rollout_limit, dtype=np.bool_)
        rewards = np.empty(rollout_limit, dtype=np.float32)
        dones = np.empty(rollout_limit, dtype=np.float32)
        oracle_targets_fast = np.empty(rollout_limit, dtype=np.int64)
        oracle_targets_mid = np.empty(rollout_limit, dtype=np.int64)
        oracle_targets_slow = np.empty(rollout_limit, dtype=np.int64)
        oracle_side_targets_fast = np.empty((rollout_limit, 2), dtype=np.float32)
        oracle_side_targets_mid = np.empty((rollout_limit, 2), dtype=np.float32)
        oracle_side_targets_slow = np.empty((rollout_limit, 2), dtype=np.float32)
        entry_operational_targets = np.empty(rollout_limit, dtype=np.int64)
        entry_teacher_sample_weights = np.ones(rollout_limit, dtype=np.float32)
        entry_semantic_targets = np.empty(rollout_limit, dtype=np.int64)
        entry_outcome_long_targets = np.empty(rollout_limit, dtype=np.int64)
        entry_outcome_short_targets = np.empty(rollout_limit, dtype=np.int64)
        late_continuation_long_targets = np.empty(rollout_limit, dtype=np.int64)
        late_continuation_short_targets = np.empty(rollout_limit, dtype=np.int64)
        entry_realized_supervision_weights = np.ones(rollout_limit, dtype=np.float32)
        entry_selected_quality = np.zeros(rollout_limit, dtype=np.float32)
        management_operational_targets = np.empty(rollout_limit, dtype=np.int64)
        management_semantic_targets = np.empty(rollout_limit, dtype=np.int64)
        actor_lstm_h_chunks = np.empty((num_chunks, self.policy.config.actor_lstm_hidden_dim), dtype=np.float32)
        actor_lstm_c_chunks = np.empty((num_chunks, self.policy.config.actor_lstm_hidden_dim), dtype=np.float32)
        actor_gru_h_chunks = np.empty(
            (num_chunks, self.policy.actor_recurrent_state_dim), dtype=np.float32
        )
        critic_gru_h_chunks = np.empty((num_chunks, self.policy.config.critic_gru_hidden_dim), dtype=np.float32)
        actions: dict[str, np.ndarray] = {
            name: np.empty(rollout_limit, dtype=np.int64)
            for name in ACTION_NAME_ORDER
        }
        action_masks: dict[str, np.ndarray] = {
            "entry_operational": np.empty((rollout_limit, len(ENTRY_ACTION_LABELS)), dtype=np.bool_),
            "entry_opportunity": np.empty((rollout_limit, len(ENTRY_ACTION_LABELS)), dtype=np.bool_),
            "entry_operational_final": np.empty((rollout_limit, len(ENTRY_ACTION_LABELS)), dtype=np.bool_),
            "entry_semantic": np.empty((rollout_limit, len(self.env.metadata["labels"]["entry_semantic"])), dtype=np.bool_),
            "management_operational": np.empty(
                (rollout_limit, len(self.management_action_labels)), dtype=np.bool_
            ),
            "management_semantic": np.empty(
                (rollout_limit, len(self.env.metadata["labels"]["management_semantic"])),
                dtype=np.bool_,
            ),
        }
        old_values = torch.empty(rollout_limit, dtype=torch.float32, device=self.device)
        old_log_probs = torch.empty(rollout_limit, dtype=torch.float32, device=self.device)
        last_transition_done = False
        entry_credit_refs: list[dict[str, Any]] = []
        rollout_entry_open_step_by_trade_id: dict[int, int] = {}
        realized_supervision_stats = self._new_entry_realized_supervision_stats()
        needs_policy_trace = self.config.log_full_policy_trace or self.env_config.log_policy_trace

        collect_wall_start_ns = time.perf_counter_ns() if self._profile_accum is not None else 0
        for step_idx in range(rollout_limit):
            raw_obs = self.current_obs
            if raw_obs is None:
                raise RuntimeError("Environment observation unexpectedly missing.")
            t0 = self._profile_tic()
            obs = self._normalized_observation(raw_obs, update=True)
            self._profile_add("normalize_obs", t0)

            t0 = self._profile_tic()
            chunk_index = chunk_lookup.get(step_idx)
            if chunk_index is not None:
                actor_lstm_h_chunks[chunk_index] = (
                    self.current_policy_state.actor_lstm_h[0, 0].detach().cpu().to(dtype=torch.float32).numpy()
                )
                actor_lstm_c_chunks[chunk_index] = (
                    self.current_policy_state.actor_lstm_c[0, 0].detach().cpu().to(dtype=torch.float32).numpy()
                )
                actor_gru_h_chunks[chunk_index] = (
                    self.current_policy_state.actor_gru_h[0, 0].detach().cpu().to(dtype=torch.float32).numpy()
                )
                critic_gru_h_chunks[chunk_index] = (
                    self.current_policy_state.critic_gru_h[0, 0].detach().cpu().to(dtype=torch.float32).numpy()
                )
            self._profile_add("state_chunk_copy", t0)

            t0 = self._profile_tic()
            supervision = self.env.supervision_targets(raw_obs["index"])
            self._profile_add("supervision_targets", t0)

            t0 = self._profile_tic()
            (
                market_tensor,
                position_tensor,
                bypass_tensor,
                oracle_context_tensors,
                episode_start_tensor,
                mask_tensors,
            ) = self._load_step_inputs(obs)
            self._profile_add("load_step_inputs", t0)

            with torch.inference_mode():
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.use_mixed_precision):
                    t0 = self._profile_tic()
                    output = self.policy(
                        market_tensor,
                        position_tensor,
                        bypass_tensor,
                        oracle_context_fast=oracle_context_tensors["fast"],
                        oracle_context_mid=oracle_context_tensors["mid"],
                        oracle_context_slow=oracle_context_tensors["slow"],
                        state=self.current_policy_state,
                        episode_starts=episode_start_tensor,
                        action_masks=mask_tensors,
                    )
                    self._profile_add("policy_forward", t0)
                    t0 = self._profile_tic()
                    sampled_actions, log_prob_dict, entropy_dict = self.policy.sample_actions(
                        output,
                        compute_entropy=needs_policy_trace,
                    )
                    self._profile_add("action_sample_logprob", t0)

            t0 = self._profile_tic()
            action_values = (
                torch.stack([sampled_actions[name].reshape(()) for name in ACTION_NAME_ORDER], dim=0)
                .to(device="cpu", dtype=torch.int64)
                .tolist()
            )
            action_dict = {name: int(action_values[idx]) for idx, name in enumerate(ACTION_NAME_ORDER)}
            self._profile_add("action_convert", t0)

            t0 = self._profile_tic()
            policy_trace = None
            if needs_policy_trace:
                policy_trace = self._policy_trace(output, sampled_actions, log_prob_dict, entropy_dict)
            decision_context = (
                self._build_decision_context(output)
                if action_dict["entry_operational"] in (0, 2)
                else None
            )
            self._profile_add("decision_context", t0)

            t0 = self._profile_tic()
            next_obs, reward, terminated, truncated, info = self.env.step(
                action_dict,
                policy_trace=policy_trace,
                observation=raw_obs,
                minimal_info=True,
                decision_context=decision_context,
            )
            timeout_bootstrap_value = 0.0
            if truncated and not terminated:
                timeout_observation = self.env._build_observation()
                timeout_bootstrap_value = self._bootstrap_value_for_observation(
                    timeout_observation,
                    output.state.detach(),
                )
            step_events = getattr(self.env, "last_step_events", {}) or {}
            for entry_event in step_events.get("entries", []) or []:
                trade_id = int(entry_event.get("trade_id", 0) or 0)
                if trade_id > 0:
                    rollout_entry_open_step_by_trade_id[trade_id] = int(step_idx)
                entry_credit_refs.append(
                    {
                        "step_idx": int(step_idx),
                        "global_step": int(self.state.global_step),
                        "update": int(self.state.update),
                        "run_id": getattr(getattr(self.env, "logger", None), "run_id", None),
                        "episode_id": int(self.env.episode_id),
                        "episode_step": int(self.env.episode_steps),
                        "slot_id": int(entry_event.get("slot_id", 0) or 0),
                        "trade_id": trade_id,
                        "bar_index": int(entry_event.get("bar_index", 0) or 0),
                        "side": int(entry_event.get("side", 0) or 0),
                        "side_label": str(entry_event.get("side_label", "")),
                        "quality_score": float(entry_event.get("quality_score", 0.0) or 0.0),
                        "semantic_target_label": str(entry_event.get("semantic_target_label", "")),
                        "entry_outcome_target_label": str(
                            entry_event.get("entry_outcome_target_label", "")
                        ),
                    }
                )
            self._apply_entry_realized_supervision_closes(
                step_events.get("closes", []) or [],
                open_step_by_trade_id=rollout_entry_open_step_by_trade_id,
                weights=entry_realized_supervision_weights,
                stats=realized_supervision_stats,
            )
            self._profile_add("env_step", t0)
            done = terminated or truncated
            reward_for_gae = self._gae_reward_for_transition(
                reward,
                terminated=terminated,
                truncated=truncated,
                timeout_bootstrap_value=timeout_bootstrap_value,
            )
            for event in info.get("metric_events", []):
                self.logger.log("metric_checkpoint", event)
                self._print_metric_checkpoint(event)

            t0 = self._profile_tic()
            markets[step_idx] = obs["market_features"]
            positions[step_idx] = obs["position_features"]
            bypasses[step_idx] = obs["bypass_features"]
            oracle_context_fast[step_idx] = obs["oracle_context_fast"]
            oracle_context_mid[step_idx] = obs["oracle_context_mid"]
            oracle_context_slow[step_idx] = obs["oracle_context_slow"]
            episode_starts[step_idx] = bool(obs["episode_start"])
            rewards[step_idx] = float(reward_for_gae)
            dones[step_idx] = float(done)
            old_values[step_idx].copy_(output.value.reshape(()).to(dtype=torch.float32))
            old_log_probs[step_idx].copy_(
                sum_log_probs(log_prob_dict, self.ppo_action_names).reshape(()).to(dtype=torch.float32)
            )
            oracle_directional_scores[step_idx] = float(
                output.oracle_directional_score.reshape(()).detach().to(device="cpu", dtype=torch.float32).item()
            )
            oracle_targets_fast[step_idx] = int(supervision["oracle_target_fast"])
            oracle_targets_mid[step_idx] = int(supervision["oracle_target_mid"])
            oracle_targets_slow[step_idx] = int(supervision["oracle_target_slow"])
            bar_index = int(raw_obs.get("index", 0)) if isinstance(raw_obs, Mapping) else 0
            oracle_side_targets_fast[step_idx] = self.oracle_side_targets_by_horizon["fast"][bar_index]
            oracle_side_targets_mid[step_idx] = self.oracle_side_targets_by_horizon["mid"][bar_index]
            oracle_side_targets_slow[step_idx] = self.oracle_side_targets_by_horizon["slow"][bar_index]
            entry_outcome_long_targets[step_idx] = int(supervision["entry_outcome_long"])
            entry_outcome_short_targets[step_idx] = int(supervision["entry_outcome_short"])
            late_continuation_long_targets[step_idx] = int(self.late_continuation_targets["long"][bar_index])
            late_continuation_short_targets[step_idx] = int(self.late_continuation_targets["short"][bar_index])
            raw_entry_target = int(
                supervision.get("entry_opportunity_target", supervision["entry_operational_target"])
            )
            adjusted_entry_target = self._apply_entry_veto_to_target(
                raw_entry_target,
                output,
                bar_index=bar_index,
                return_hold_on_veto=bool(self.config.entry_supervision_apply_advisory_veto_to_targets),
            )
            entry_operational_targets[step_idx] = adjusted_entry_target
            entry_teacher_sample_weights[step_idx] = float(
                supervision.get("entry_teacher_sample_weight", 1.0)
            )
            entry_semantic_targets[step_idx] = self._selected_entry_target_from_entry_target(
                adjusted_entry_target,
                supervision,
            )
            if adjusted_entry_target == 0:
                entry_selected_quality[step_idx] = float(supervision["entry_quality_short"])
            elif adjusted_entry_target == 2:
                entry_selected_quality[step_idx] = float(supervision["entry_quality_long"])
            management_operational_targets[step_idx] = int(supervision["management_operational_target"])
            management_semantic_targets[step_idx] = self._selected_management_target(supervision)
            for name in ACTION_NAME_ORDER:
                actions[name][step_idx] = action_dict[name]
                action_masks[name][step_idx] = obs["action_masks"][name]
            action_masks["entry_opportunity"][step_idx] = obs["action_masks"].get(
                "entry_opportunity",
                obs["action_masks"]["entry_operational"],
            )
            action_masks["entry_operational_final"][step_idx] = (
                output.effective_entry_operational_mask.reshape(-1)
                .detach()
                .to(device="cpu", dtype=torch.bool)
                .numpy()
            )

            self.current_policy_state = output.state.detach()
            self.state.global_step += 1
            last_transition_done = done
            self._profile_add("buffer_writes", t0)
            t0 = self._profile_tic()
            self._render_progress(phase="collect")
            self._maybe_print_terminal_snapshot()
            self._profile_add("progress_render", t0)

            t0 = self._profile_tic()
            if done:
                self.state.episode_count = self.env.episode_id
                resume_index = self._next_episode_start_index()
                if resume_index == self.env.decision_start and terminated:
                    self.logger.log(
                        "dataset_wrapped",
                        {
                            "global_step": self.state.global_step,
                            "previous_index": int(self.env.current_index),
                            "next_start_index": resume_index,
                        },
                    )
                    self._print_console_event(
                        "DATASET_WRAP",
                        {
                            "previous_index": int(self.env.current_index),
                            "next_start_index": resume_index,
                            "global_step": self.state.global_step,
                        },
                    )
                self.current_obs, _ = self.env.reset(start_index=resume_index)
                self.current_policy_state = self.policy.initial_state(1, device=self.device)
                self._print_console_event(
                    "EPISODE_START",
                    {
                        "episode_id": self.env.episode_id,
                        "dataset_index": int(self.current_obs["index"]),
                        "global_step": self.state.global_step,
                    },
                )
            else:
                self.current_obs = next_obs
            self._profile_add("done_handling", t0)

        if self._profile_accum is not None and collect_wall_start_ns:
            collect_wall_ns = time.perf_counter_ns() - collect_wall_start_ns
            self._profile_log_update(
                rollout_steps=rollout_limit,
                collect_wall_ns=collect_wall_ns,
            )

        last_value = 0.0 if last_transition_done else self._bootstrap_value()
        old_values_cpu = old_values.detach().cpu().numpy()
        advantages, returns = self._gae(
            rewards=rewards,
            values=old_values_cpu,
            dones=dones,
            last_value=last_value,
        )
        self._log_entry_credit_events(
            entry_credit_refs=entry_credit_refs,
            values=old_values_cpu,
            advantages=advantages,
            returns=returns,
            rewards=rewards,
            dones=dones,
            oracle_directional_scores=oracle_directional_scores,
        )
        rollout_end_snapshot = self.env.progress_snapshot()
        diagnostics = self._build_rollout_diagnostics(
            actions=actions,
            start_snapshot=rollout_start_snapshot,
            end_snapshot=rollout_end_snapshot,
            management_targets=management_operational_targets,
            values=old_values_cpu,
            advantages=advantages,
            returns=returns,
            rewards=rewards,
            oracle_directional_scores=oracle_directional_scores,
        )
        diagnostics.update(self._finalize_entry_realized_supervision_stats(realized_supervision_stats))

        return RolloutBatch(
            initial_state=rollout_initial_state,
            chunk_initial_state=PolicyState(
                actor_lstm_h=torch.from_numpy(actor_lstm_h_chunks).unsqueeze(0),
                actor_lstm_c=torch.from_numpy(actor_lstm_c_chunks).unsqueeze(0),
                actor_gru_h=torch.from_numpy(actor_gru_h_chunks).unsqueeze(0),
                critic_gru_h=torch.from_numpy(critic_gru_h_chunks).unsqueeze(0),
            ),
            chunk_starts=torch.tensor(chunk_starts_list, dtype=torch.int64),
            chunk_lengths=torch.tensor(chunk_lengths_list, dtype=torch.int64),
            market_features=torch.from_numpy(markets).unsqueeze(0),
            position_features=torch.from_numpy(positions).unsqueeze(0),
            bypass_features=torch.from_numpy(bypasses).unsqueeze(0),
            oracle_context_fast=torch.from_numpy(oracle_context_fast).unsqueeze(0),
            oracle_context_mid=torch.from_numpy(oracle_context_mid).unsqueeze(0),
            oracle_context_slow=torch.from_numpy(oracle_context_slow).unsqueeze(0),
            episode_starts=torch.from_numpy(episode_starts).unsqueeze(0),
            action_masks={
                name: torch.from_numpy(values_).unsqueeze(0)
                for name, values_ in action_masks.items()
            },
            actions={
                name: torch.from_numpy(values_).unsqueeze(0)
                for name, values_ in actions.items()
            },
            old_log_probs=old_log_probs.unsqueeze(0),
            old_values=old_values.unsqueeze(0),
            rewards=torch.from_numpy(rewards).unsqueeze(0),
            dones=torch.from_numpy(dones).unsqueeze(0),
            advantages=torch.from_numpy(advantages).unsqueeze(0),
            returns=torch.from_numpy(returns).unsqueeze(0),
            oracle_targets_fast=torch.from_numpy(oracle_targets_fast).unsqueeze(0),
            oracle_targets_mid=torch.from_numpy(oracle_targets_mid).unsqueeze(0),
            oracle_targets_slow=torch.from_numpy(oracle_targets_slow).unsqueeze(0),
            oracle_side_targets_fast=torch.from_numpy(oracle_side_targets_fast).unsqueeze(0),
            oracle_side_targets_mid=torch.from_numpy(oracle_side_targets_mid).unsqueeze(0),
            oracle_side_targets_slow=torch.from_numpy(oracle_side_targets_slow).unsqueeze(0),
            entry_operational_targets=torch.from_numpy(entry_operational_targets).unsqueeze(0),
            entry_teacher_sample_weights=torch.from_numpy(
                entry_teacher_sample_weights
            ).unsqueeze(0),
            entry_semantic_targets=torch.from_numpy(entry_semantic_targets).unsqueeze(0),
            entry_outcome_long_targets=torch.from_numpy(entry_outcome_long_targets).unsqueeze(0),
            entry_outcome_short_targets=torch.from_numpy(entry_outcome_short_targets).unsqueeze(0),
            late_continuation_long_targets=torch.from_numpy(late_continuation_long_targets).unsqueeze(0),
            late_continuation_short_targets=torch.from_numpy(late_continuation_short_targets).unsqueeze(0),
            entry_realized_supervision_weights=torch.from_numpy(entry_realized_supervision_weights).unsqueeze(0),
            entry_selected_quality=torch.from_numpy(entry_selected_quality).unsqueeze(0),
            management_operational_targets=torch.from_numpy(management_operational_targets).unsqueeze(0),
            management_semantic_targets=torch.from_numpy(management_semantic_targets).unsqueeze(0),
            diagnostics=diagnostics,
        )

    def update_policy(self, rollout: RolloutBatch) -> dict[str, Any]:
        metrics: list[dict[str, float]] = []

        market = rollout.market_features.to(self.device)
        position = rollout.position_features.to(self.device)
        bypass = rollout.bypass_features.to(self.device)
        oracle_context_fast = rollout.oracle_context_fast.to(self.device)
        oracle_context_mid = rollout.oracle_context_mid.to(self.device)
        oracle_context_slow = rollout.oracle_context_slow.to(self.device)
        episode_starts = rollout.episode_starts.to(self.device)
        action_masks = {name: tensor.to(self.device) for name, tensor in rollout.action_masks.items()}
        actions = {name: tensor.to(self.device) for name, tensor in rollout.actions.items()}
        old_log_probs = rollout.old_log_probs.to(self.device)
        returns = rollout.returns.to(self.device)
        advantages = rollout.advantages.to(self.device)
        oracle_targets_by_horizon = {
            "fast": rollout.oracle_targets_fast.to(self.device),
            "mid": rollout.oracle_targets_mid.to(self.device),
            "slow": rollout.oracle_targets_slow.to(self.device),
        }
        oracle_side_targets_by_horizon = {
            "fast": rollout.oracle_side_targets_fast.to(self.device),
            "mid": rollout.oracle_side_targets_mid.to(self.device),
            "slow": rollout.oracle_side_targets_slow.to(self.device),
        }
        entry_operational_targets = rollout.entry_operational_targets.to(self.device)
        entry_teacher_sample_weights = rollout.entry_teacher_sample_weights.to(self.device)
        entry_semantic_targets = rollout.entry_semantic_targets.to(self.device)
        entry_outcome_long_targets = rollout.entry_outcome_long_targets.to(self.device)
        entry_outcome_short_targets = rollout.entry_outcome_short_targets.to(self.device)
        late_continuation_long_targets = rollout.late_continuation_long_targets.to(self.device)
        late_continuation_short_targets = rollout.late_continuation_short_targets.to(self.device)
        entry_realized_supervision_weights = rollout.entry_realized_supervision_weights.to(self.device)
        management_operational_targets = rollout.management_operational_targets.to(self.device)
        management_semantic_targets = rollout.management_semantic_targets.to(self.device)

        rollout_decision_mask = self._ppo_decision_mask(action_masks, self.ppo_action_names)
        if bool(self.config.ppo_active_decision_normalization_enabled):
            advantages = self._normalize_policy_advantages(advantages, rollout_decision_mask)
        else:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        rollout_reward_mean = float(rollout.rewards.mean().item())

        warmup_ratio, entry_outcome_warmup_ratio = self._sync_aux_feature_scales()
        aux_coefficients = self._effective_auxiliary_coefficients()
        self._reset_sequence_core_diagnostics()

        kl_early_stop = False
        kl_early_stop_reason = ""
        epochs_completed = 0
        minibatches_processed = 0
        optimizer_steps = 0
        optimizer_steps_skipped = 0
        minibatches_planned = (
            self._recurrent_minibatches_per_epoch(rollout)
            * int(self.config.update_epochs)
        )
        kl_early_stop_active_decision_count = 0
        kl_early_stop_batch_step_count = 0

        for epoch_index in range(self.config.update_epochs):
            epoch_metrics: list[dict[str, float]] = []
            for batch in self._iter_recurrent_minibatches(
                rollout=rollout,
                market=market,
                position=position,
                bypass=bypass,
                oracle_context_fast=oracle_context_fast,
                oracle_context_mid=oracle_context_mid,
                oracle_context_slow=oracle_context_slow,
                episode_starts=episode_starts,
                action_masks=action_masks,
                actions=actions,
                old_log_probs=old_log_probs,
                returns=returns,
                advantages=advantages,
                oracle_targets_by_horizon=oracle_targets_by_horizon,
                oracle_side_targets_by_horizon=oracle_side_targets_by_horizon,
                entry_operational_targets=entry_operational_targets,
                entry_teacher_sample_weights=entry_teacher_sample_weights,
                entry_semantic_targets=entry_semantic_targets,
                entry_outcome_long_targets=entry_outcome_long_targets,
                entry_outcome_short_targets=entry_outcome_short_targets,
                late_continuation_long_targets=late_continuation_long_targets,
                late_continuation_short_targets=late_continuation_short_targets,
                entry_realized_supervision_weights=entry_realized_supervision_weights,
                management_operational_targets=management_operational_targets,
                management_semantic_targets=management_semantic_targets,
            ):
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.use_mixed_precision):
                    output = self.policy(
                        batch["market"],
                        batch["position"],
                        batch["bypass"],
                        oracle_context_fast=batch["oracle_context_fast"],
                        oracle_context_mid=batch["oracle_context_mid"],
                        oracle_context_slow=batch["oracle_context_slow"],
                        state=batch["initial_state"],
                        episode_starts=batch["episode_starts"],
                        action_masks=batch["action_masks"],
                    )
                    log_prob_dict, entropy_dict = self.policy.evaluate_actions(output, batch["actions"])
                    new_log_probs = sum_log_probs(log_prob_dict, self.ppo_action_names)
                    active_decision_mask = self._ppo_decision_mask(
                        batch["action_masks"],
                        self.ppo_action_names,
                    )
                    objective_mask = (
                        active_decision_mask
                        if bool(self.config.ppo_active_decision_normalization_enabled)
                        else torch.ones_like(active_decision_mask, dtype=torch.bool)
                    )
                    entropy_per_step = sum_entropies(entropy_dict, self.ppo_action_names)
                    entropy_all_steps = entropy_per_step.mean()
                    entropy = self._masked_mean(entropy_per_step, objective_mask)
                    entry_choice_entropy, entry_choice_rate = self._choice_conditioned_entropy(
                        entropy_dict["entry_operational"],
                        batch["action_masks"].get(
                            "entry_operational_final",
                            batch["action_masks"]["entry_operational"],
                        ),
                    )
                    management_choice_entropy, management_choice_rate = self._choice_conditioned_entropy(
                        entropy_dict["management_operational"],
                        batch["action_masks"]["management_operational"],
                    )
                    log_ratio = new_log_probs - batch["old_log_probs"]
                    ratio = torch.exp(log_ratio)
                    (
                        approx_kl,
                        clip_fraction,
                        approx_kl_all_steps,
                        clip_fraction_all_steps,
                    ) = self._ppo_distribution_shift_metrics(
                        log_ratio,
                        ratio,
                        objective_mask,
                        clip_range=self.config.clip_range,
                    )
                    approx_kl_value = float(approx_kl.item())
                    clip_fraction_value = float(clip_fraction.item())

                    surrogate_1 = ratio * batch["advantages"]
                    surrogate_2 = torch.clamp(
                        ratio,
                        1.0 - self.config.clip_range,
                        1.0 + self.config.clip_range,
                    ) * batch["advantages"]
                    surrogate_per_step = -torch.min(surrogate_1, surrogate_2)
                    policy_loss_all_steps = surrogate_per_step.mean()
                    policy_loss = self._masked_mean(surrogate_per_step, objective_mask)

                    predicted_values = output.value.squeeze(-1)
                    value_loss = F.mse_loss(predicted_values, batch["returns"])

                    oracle_coef_effective = float(self.config.oracle_coef) * float(warmup_ratio)
                    if bool(self.config.oracle_heads_enabled):
                        oracle_logits_by_horizon = output.oracle_logits_by_horizon()
                        oracle_rollout_losses = {
                            name: self._oracle_loss(
                                oracle_logits_by_horizon[name],
                                batch["oracle_targets_by_horizon"][name],
                                self.oracle_class_weights[name],
                                side_targets=batch["oracle_side_targets_by_horizon"][name],
                            )
                            for name in ORACLE_HORIZON_NAMES
                        }
                        oracle_aux_losses = self._oracle_auxiliary_loss()
                        oracle_mix = float(np.clip(self.config.oracle_aux_loss_mix, 0.0, 1.0))
                        oracle_per_horizon_loss = {
                            name: (1.0 - oracle_mix) * oracle_rollout_losses[name]
                            + oracle_mix * oracle_aux_losses[name]
                            for name in ORACLE_HORIZON_NAMES
                        }
                        horizon_weights = self._oracle_horizon_weight_vector()
                        oracle_loss = sum(
                            horizon_weights[name] * oracle_per_horizon_loss[name]
                            for name in ORACLE_HORIZON_NAMES
                        )
                    else:
                        oracle_loss = output.entry_operational_logits_raw.sum() * 0.0
                        oracle_rollout_losses = {
                            name: oracle_loss for name in ORACLE_HORIZON_NAMES
                        }
                        oracle_aux_losses = {
                            name: oracle_loss for name in ORACLE_HORIZON_NAMES
                        }
                        oracle_per_horizon_loss = {
                            name: oracle_loss for name in ORACLE_HORIZON_NAMES
                        }
                    entry_operational_loss_mask = batch["action_masks"].get(
                        "entry_opportunity",
                        batch["action_masks"].get(
                            "entry_operational_final",
                            batch["action_masks"]["entry_operational"],
                        ),
                    )
                    oracle_usage_coef_effective = float(self.config.oracle_usage_coef) * float(warmup_ratio)
                    oracle_agreement_coef_effective = float(self.config.oracle_agreement_coef) * float(warmup_ratio)
                    if bool(self.config.oracle_heads_enabled):
                        oracle_usage_loss = self._oracle_usage_loss(
                            output,
                            batch["entry_operational_targets"],
                            entry_operational_loss_mask,
                        )
                        oracle_agreement_loss = self._oracle_agreement_loss(
                            output,
                            batch["entry_operational_targets"],
                            entry_operational_loss_mask,
                        )
                    else:
                        oracle_usage_loss = oracle_loss
                        oracle_agreement_loss = oracle_loss
                    entry_operational_supervision_logits = (
                        output.entry_operational_logits_raw
                        if bool(self.config.entry_split_supervision_enabled)
                        and bool(self.config.entry_split_use_raw_logits)
                        else output.entry_operational_logits
                    )
                    entry_operational_loss_parts = self._entry_operational_loss_components(
                        entry_operational_supervision_logits,
                        batch["entry_operational_targets"],
                        entry_operational_loss_mask,
                        entry_outcome_long_targets=batch["entry_outcome_long_targets"],
                        entry_outcome_short_targets=batch["entry_outcome_short_targets"],
                        entry_realized_supervision_weights=batch["entry_realized_supervision_weights"],
                        entry_teacher_sample_weights=batch["entry_teacher_sample_weights"],
                    )
                    entry_operational_loss = entry_operational_loss_parts["total"]
                    management_operational_loss = self._management_operational_loss(
                        output.management_operational_logits_raw.reshape(
                            -1,
                            output.management_operational_logits_raw.shape[-1],
                        ),
                        batch["management_operational_targets"].reshape(-1),
                        batch["action_masks"]["management_operational"].reshape(
                            -1, batch["action_masks"]["management_operational"].shape[-1]
                        ),
                    )
                    if bool(self.config.semantic_action_heads_enabled):
                        entry_semantic_loss = self._semantic_head_loss(
                            output.entry_semantic_logits_raw,
                            batch["entry_semantic_targets"],
                            label_smoothing=float(self.config.entry_semantic_label_smoothing),
                        )
                        management_semantic_loss = self._semantic_head_loss(
                            output.management_semantic_logits_raw,
                            batch["management_semantic_targets"],
                            label_smoothing=float(self.config.management_semantic_label_smoothing),
                            no_signal_index=self._management_no_exit_index(),
                            no_signal_weight=float(self.config.management_semantic_no_exit_weight),
                            no_signal_mass_cap=float(self.config.management_semantic_no_exit_mass_cap),
                        )
                    else:
                        entry_semantic_loss = output.entry_operational_logits_raw.sum() * 0.0
                        management_semantic_loss = entry_semantic_loss
                    if bool(self.config.entry_outcome_enabled):
                        entry_outcome_long_loss = self._entry_outcome_loss(
                            output.entry_outcome_long_logits,
                            batch["entry_outcome_long_targets"],
                            self.entry_outcome_class_weights["long"],
                            candidate_mask=entry_operational_loss_mask[..., 2],
                        )
                        entry_outcome_short_loss = self._entry_outcome_loss(
                            output.entry_outcome_short_logits,
                            batch["entry_outcome_short_targets"],
                            self.entry_outcome_class_weights["short"],
                            candidate_mask=entry_operational_loss_mask[..., 0],
                        )
                        entry_outcome_pairwise_loss = self._entry_outcome_ranking_loss(
                            output.entry_outcome_long_logits,
                            output.entry_outcome_short_logits,
                            batch["entry_outcome_long_targets"],
                            batch["entry_outcome_short_targets"],
                            candidate_mask=entry_operational_loss_mask[..., 0]
                            | entry_operational_loss_mask[..., 2],
                        )
                        entry_outcome_loss = (
                            0.5 * (entry_outcome_long_loss + entry_outcome_short_loss)
                            + float(self.config.entry_outcome_ranking_coef) * entry_outcome_pairwise_loss
                        )
                    else:
                        entry_outcome_loss = output.entry_outcome_long_logits.sum() * 0.0
                        entry_outcome_long_loss = entry_outcome_loss
                        entry_outcome_short_loss = entry_outcome_loss
                        entry_outcome_pairwise_loss = entry_outcome_loss
                    late_continuation_loss, late_continuation_valid_rate, late_continuation_acc = (
                        self._late_continuation_loss(
                            output.late_continuation_logits,
                            batch["late_continuation_long_targets"],
                            batch["late_continuation_short_targets"],
                        )
                    )
                    confidence_penalty_heads = self._legal_confidence_penalty_heads(
                        output,
                        batch,
                    )
                    supervised_confidence_penalty = self._supervised_confidence_penalty(confidence_penalty_heads)
                    entry_confidence_heads = self._legal_confidence_penalty_heads(
                        output,
                        batch,
                        entry_only=True,
                    )
                    entry_confidence_penalty = self._supervised_confidence_penalty(
                        entry_confidence_heads,
                        coef=float(self.config.entry_confidence_penalty_coef),
                        threshold=float(self.config.entry_confidence_penalty_threshold),
                    )
                    sequence_gate_balance = self._sequence_gate_balance_loss(output)
                    sequence_gate_balance_coef_effective = self._sequence_gate_balance_coef()
                    supervised_confidence_penalty_coef = float(self.config.supervised_confidence_penalty_coef)
                    entry_confidence_penalty_coef = float(self.config.entry_confidence_penalty_coef)
                    entry_operational_coef_effective = float(aux_coefficients["entry_operational"])
                    entry_semantic_coef_effective = float(aux_coefficients["entry_semantic"])
                    management_operational_coef_effective = float(aux_coefficients["management_operational"])
                    management_semantic_coef_effective = float(aux_coefficients["management_semantic"])
                    entry_outcome_coef_effective = float(aux_coefficients["entry_outcome"])
                    late_continuation_coef_effective = float(aux_coefficients["late_continuation"])

                    total_loss = (
                        policy_loss
                        + self.config.value_coef * value_loss
                        - self.config.entropy_coef * entropy
                        - self.config.entry_choice_entropy_coef * entry_choice_entropy
                        + oracle_coef_effective * oracle_loss
                        + oracle_usage_coef_effective * oracle_usage_loss
                        + oracle_agreement_coef_effective * oracle_agreement_loss
                        + entry_operational_coef_effective * entry_operational_loss
                        + entry_semantic_coef_effective * entry_semantic_loss
                        + management_operational_coef_effective * management_operational_loss
                        + management_semantic_coef_effective * management_semantic_loss
                        + entry_outcome_coef_effective * entry_outcome_loss
                        + late_continuation_coef_effective * late_continuation_loss
                        + sequence_gate_balance_coef_effective * sequence_gate_balance["loss"]
                        + supervised_confidence_penalty_coef * supervised_confidence_penalty
                        + entry_confidence_penalty_coef * entry_confidence_penalty
                    )

                current_lr = self._current_learning_rate()
                current_critic_lr = self._current_critic_learning_rate()
                skip_optimizer_step = self._kl_early_stop_triggered(approx_kl_value)
                zero_feature_metrics = (
                    self._zero_debug_feature_metrics(batch)
                    if bool(self.config.zero_debug_enabled)
                    else {}
                )
                zero_grad_metrics: dict[str, float] = {}
                if skip_optimizer_step:
                    self.optimizer.zero_grad(set_to_none=True)
                    self.grad_scaler.scale(total_loss).backward()
                    self.grad_scaler.unscale_(self.optimizer)
                    for parameter in self.actor_optimizer_parameters:
                        parameter.grad = None
                    actor_grad_norm = 0.0
                    critic_grad_norm = float(
                        clip_grad_norm_(
                            self.critic_optimizer_parameters,
                            self.config.critic_max_grad_norm,
                        )
                    )
                    grad_norm = critic_grad_norm
                    if bool(self.config.zero_debug_enabled):
                        zero_grad_metrics = self._zero_debug_grad_metrics(skipped=True)
                    self.grad_scaler.step(self.optimizer)
                    self.grad_scaler.update()
                    optimizer_steps += 1
                    optimizer_steps_skipped += 1
                    kl_early_stop = True
                    kl_early_stop_active_decision_count = int(
                        active_decision_mask.sum().item()
                    )
                    kl_early_stop_batch_step_count = int(
                        active_decision_mask.numel()
                    )
                    kl_early_stop_reason = (
                        f"approx_kl {approx_kl_value:.6f} > "
                        f"{self._kl_early_stop_threshold():.6f}; "
                        f"active_decisions={kl_early_stop_active_decision_count}/"
                        f"{kl_early_stop_batch_step_count}"
                    )
                else:
                    self.optimizer.zero_grad(set_to_none=True)
                    self.grad_scaler.scale(total_loss).backward()
                    self.grad_scaler.unscale_(self.optimizer)
                    actor_grad_norm = float(
                        clip_grad_norm_(
                            self.actor_optimizer_parameters,
                            self.config.max_grad_norm,
                        )
                    )
                    critic_grad_norm = float(
                        clip_grad_norm_(
                            self.critic_optimizer_parameters,
                            self.config.critic_max_grad_norm,
                        )
                    )
                    grad_norm = float(math.hypot(actor_grad_norm, critic_grad_norm))
                    if bool(self.config.zero_debug_enabled):
                        zero_grad_metrics = self._zero_debug_grad_metrics(skipped=False)
                    self.grad_scaler.step(self.optimizer)
                    self.grad_scaler.update()
                    optimizer_steps += 1

                with torch.no_grad():
                    weighted_aux_loss = (
                        abs(float(oracle_coef_effective)) * oracle_loss.detach().abs()
                        + abs(float(oracle_usage_coef_effective)) * oracle_usage_loss.detach().abs()
                        + abs(float(oracle_agreement_coef_effective)) * oracle_agreement_loss.detach().abs()
                        + abs(float(entry_operational_coef_effective)) * entry_operational_loss.detach().abs()
                        + abs(float(entry_semantic_coef_effective)) * entry_semantic_loss.detach().abs()
                        + abs(float(management_operational_coef_effective))
                        * management_operational_loss.detach().abs()
                        + abs(float(management_semantic_coef_effective)) * management_semantic_loss.detach().abs()
                        + abs(float(entry_outcome_coef_effective)) * entry_outcome_loss.detach().abs()
                        + abs(float(late_continuation_coef_effective))
                        * late_continuation_loss.detach().abs()
                        + abs(float(sequence_gate_balance_coef_effective))
                        * sequence_gate_balance["loss"].detach().abs()
                        + abs(float(supervised_confidence_penalty_coef))
                        * supervised_confidence_penalty.detach().abs()
                        + abs(float(entry_confidence_penalty_coef))
                        * entry_confidence_penalty.detach().abs()
                    )
                    metric_row = {
                        "loss_total": float(total_loss.item()),
                        "loss_policy": float(policy_loss.item()),
                        "loss_policy_all_steps": float(policy_loss_all_steps.item()),
                        "loss_value": float(value_loss.item()),
                        "loss_oracle": float(oracle_loss.item()),
                        "loss_oracle_usage": float(oracle_usage_loss.item()),
                        "loss_oracle_agreement": float(oracle_agreement_loss.item()),
                        "loss_entry_operational": float(entry_operational_loss.item()),
                        "loss_entry_gate": float(entry_operational_loss_parts["gate"].item()),
                        "loss_entry_side": float(entry_operational_loss_parts["side"].item()),
                        "entry_split_action_target_rate": float(
                            entry_operational_loss_parts["action_target_rate"].item()
                        ),
                        "entry_split_candidate_rate": float(
                            entry_operational_loss_parts["candidate_rate"].item()
                        ),
                        "entry_split_side_supervision_rate": float(
                            entry_operational_loss_parts["side_supervision_rate"].item()
                        ),
                        "entry_split_dense_outcome_side_rate": float(
                            entry_operational_loss_parts["dense_outcome_side_rate"].item()
                        ),
                        "entry_split_outcome_gate_signal_rate": float(
                            entry_operational_loss_parts["outcome_gate_signal_rate"].item()
                        ),
                        "entry_realized_gate_weight_mean": float(
                            entry_operational_loss_parts["realized_gate_weight_mean"].item()
                        ),
                        "entry_realized_gate_reweighted_rate": float(
                            entry_operational_loss_parts["realized_gate_reweighted_rate"].item()
                        ),
                        "entry_teacher_sample_weight_mean": float(
                            entry_operational_loss_parts["teacher_sample_weight_mean"].item()
                        ),
                        "entry_teacher_reweighted_rate": float(
                            entry_operational_loss_parts["teacher_reweighted_rate"].item()
                        ),
                        "entry_split_use_raw_logits": float(
                            1.0
                            if bool(self.config.entry_split_supervision_enabled)
                            and bool(self.config.entry_split_use_raw_logits)
                            else 0.0
                        ),
                        "loss_entry_semantic": float(entry_semantic_loss.item()),
                        "loss_entry_outcome": float(entry_outcome_loss.item()),
                        "loss_entry_outcome_long": float(entry_outcome_long_loss.item()),
                        "loss_entry_outcome_short": float(entry_outcome_short_loss.item()),
                        "loss_entry_outcome_pairwise": float(entry_outcome_pairwise_loss.item()),
                        "loss_late_continuation": float(late_continuation_loss.item()),
                        "late_continuation_valid_rate": float(late_continuation_valid_rate.item()),
                        "late_continuation_acc": float(late_continuation_acc.item()),
                        "loss_management_operational": float(management_operational_loss.item()),
                        "loss_management_semantic": float(management_semantic_loss.item()),
                        "loss_sequence_gate_balance": float(sequence_gate_balance["loss"].item()),
                        "loss_sequence_gate_entropy": float(sequence_gate_balance["entropy_loss"].item()),
                        "loss_sequence_gate_retnet_floor": float(
                            sequence_gate_balance["retnet_floor_loss"].item()
                        ),
                        "sequence_gate_raw_weight_gru": float(sequence_gate_balance["raw_gru"].item()),
                        "sequence_gate_raw_weight_retnet": float(
                            sequence_gate_balance["raw_retnet"].item()
                        ),
                        "sequence_gate_raw_weight_entropy": float(
                            sequence_gate_balance["raw_entropy"].item()
                        ),
                        "sequence_gate_effective_weight_gru": float(
                            sequence_gate_balance["effective_gru"].item()
                        ),
                        "sequence_gate_effective_weight_retnet": float(
                            sequence_gate_balance["effective_retnet"].item()
                        ),
                        "loss_supervised_confidence_penalty": float(supervised_confidence_penalty.item()),
                        "loss_entry_confidence_penalty": float(entry_confidence_penalty.item()),
                        "entropy": float(entropy.item()),
                        "entropy_all_steps": float(entropy_all_steps.item()),
                        "entry_choice_entropy": float(entry_choice_entropy.item()),
                        "entry_choice_rate": float(entry_choice_rate.item()),
                        "management_choice_entropy": float(management_choice_entropy.item()),
                        "management_choice_rate": float(management_choice_rate.item()),
                        "entry_choice_entropy_coef": float(self.config.entry_choice_entropy_coef),
                        "approx_kl": approx_kl_value,
                        "approx_kl_all_steps": float(approx_kl_all_steps.item()),
                        "clip_fraction": clip_fraction_value,
                        "clip_fraction_all_steps": float(clip_fraction_all_steps.item()),
                        "ppo_active_decision_rate": float(
                            active_decision_mask.to(dtype=entropy_per_step.dtype).mean().item()
                        ),
                        "ppo_active_decision_count": float(active_decision_mask.sum().item()),
                        "ppo_batch_step_count": float(active_decision_mask.numel()),
                        "ppo_active_decision_normalization_enabled": float(
                            bool(self.config.ppo_active_decision_normalization_enabled)
                        ),
                        "entropy_bonus_weighted_abs": float(
                            abs(float(self.config.entropy_coef)) * entropy.detach().abs().item()
                            + abs(float(self.config.entry_choice_entropy_coef))
                            * entry_choice_entropy.detach().abs().item()
                        ),
                        "entropy_to_policy_loss_ratio": float(
                            (
                                abs(float(self.config.entropy_coef)) * entropy.detach().abs().item()
                                + abs(float(self.config.entry_choice_entropy_coef))
                                * entry_choice_entropy.detach().abs().item()
                            )
                            / (policy_loss.detach().abs().item() + 1e-8)
                        ),
                        "grad_norm": grad_norm,
                        "actor_grad_norm": actor_grad_norm,
                        "critic_grad_norm": critic_grad_norm,
                        "actor_grad_clip_scale": float(
                            min(
                                1.0,
                                float(self.config.max_grad_norm) / (actor_grad_norm + 1e-12),
                            )
                        ),
                        "critic_grad_clip_scale": float(
                            min(
                                1.0,
                                float(self.config.critic_max_grad_norm)
                                / (critic_grad_norm + 1e-12),
                            )
                        ),
                        "learning_rate": float(current_lr),
                        "critic_learning_rate": float(current_critic_lr),
                        "optimizer_step_skipped": float(skip_optimizer_step),
                        "actor_optimizer_step_skipped": float(skip_optimizer_step),
                        "critic_optimizer_step_applied": 1.0,
                        "explained_variance": self._explained_variance(
                            batch["returns"].reshape(-1),
                            predicted_values.reshape(-1),
                        ),
                        "oracle_warmup_ratio": float(warmup_ratio),
                        "oracle_coef_effective": float(oracle_coef_effective),
                        "oracle_usage_coef_effective": float(oracle_usage_coef_effective),
                        "oracle_agreement_coef_effective": float(oracle_agreement_coef_effective),
                        "entry_outcome_warmup_ratio": float(entry_outcome_warmup_ratio),
                        "entry_outcome_coef_effective": float(entry_outcome_coef_effective),
                        "entry_outcome_coef_base_effective": float(aux_coefficients["entry_outcome_base"]),
                        "late_continuation_coef_effective": float(late_continuation_coef_effective),
                        "late_continuation_coef_base_effective": float(
                            aux_coefficients["late_continuation_base"]
                        ),
                        "entry_operational_coef_effective": float(entry_operational_coef_effective),
                        "entry_operational_coef_scheduled": float(
                            aux_coefficients["entry_operational_scheduled"]
                        ),
                        "entry_supervision_competence_gate_active": float(
                            aux_coefficients["entry_supervision_competence_gate_active"]
                        ),
                        "entry_supervision_rescue_base_coef": float(
                            aux_coefficients["entry_supervision_rescue_base_coef"]
                        ),
                        "entry_supervision_rescue_max_coef": float(
                            aux_coefficients["entry_supervision_rescue_max_coef"]
                        ),
                        "entry_supervision_rescue_deficit_ratio": float(
                            aux_coefficients["entry_supervision_rescue_deficit_ratio"]
                        ),
                        "entry_supervision_rescue_applied_coef": float(
                            aux_coefficients["entry_supervision_rescue_applied_coef"]
                        ),
                        "entry_supervision_rescue_available": float(
                            aux_coefficients["entry_supervision_rescue_available"]
                        ),
                        "entry_supervision_rescue_released": float(
                            aux_coefficients["entry_supervision_rescue_released"]
                        ),
                        "entry_supervision_competent_streak": float(
                            aux_coefficients["entry_supervision_competent_streak"]
                        ),
                        "entry_semantic_coef_effective": float(entry_semantic_coef_effective),
                        "management_operational_coef_effective": float(management_operational_coef_effective),
                        "management_semantic_coef_effective": float(management_semantic_coef_effective),
                        "sequence_gate_balance_coef_effective": float(
                            sequence_gate_balance_coef_effective
                        ),
                        "supervised_confidence_penalty_coef": float(supervised_confidence_penalty_coef),
                        "entry_confidence_penalty_coef": float(entry_confidence_penalty_coef),
                        "entry_confidence_penalty_threshold": float(
                            self.config.entry_confidence_penalty_threshold
                        ),
                        "aux_loss_weighted_abs": float(weighted_aux_loss.item()),
                        "policy_to_aux_loss_ratio": float(
                            policy_loss.detach().abs().item() / (weighted_aux_loss.item() + 1e-8)
                        ),
                    }
                    if zero_feature_metrics:
                        metric_row.update(zero_feature_metrics)
                    if zero_grad_metrics:
                        metric_row.update(zero_grad_metrics)
                    for name in ORACLE_HORIZON_NAMES:
                        metric_row[f"loss_oracle_rollout_{name}"] = float(
                            oracle_rollout_losses[name].item()
                        )
                        metric_row[f"loss_oracle_aux_{name}"] = float(
                            oracle_aux_losses[name].item()
                        )
                        metric_row[f"loss_oracle_{name}"] = float(
                            oracle_per_horizon_loss[name].item()
                        )
                    epoch_metrics.append(metric_row)
                    minibatches_processed += 1
                if skip_optimizer_step:
                    break
            metrics.extend(epoch_metrics)
            if epoch_metrics:
                epochs_completed += 1
            self._render_progress(
                {"rollout_reward_mean": rollout_reward_mean},
                phase=f"update {epoch_index + 1}/{self.config.update_epochs}",
            )
            if kl_early_stop:
                break

        reduced = self._mean_metrics(metrics)
        lr_adapt = self._adapt_learning_rate(
            approx_kl=float(reduced.get("approx_kl", 0.0)),
            clip_fraction=float(reduced.get("clip_fraction", 0.0)),
            early_stopped=kl_early_stop,
            early_stop_active_decisions=kl_early_stop_active_decision_count,
        )
        actor_optimizer_steps_applied = max(
            int(optimizer_steps) - int(optimizer_steps_skipped),
            0,
        )
        actor_minibatches_not_executed = max(
            int(minibatches_planned) - int(minibatches_processed),
            0,
        )
        actor_minibatches_lost = (
            int(optimizer_steps_skipped) + actor_minibatches_not_executed
        )
        reduced.update(
            {
                "global_step": self.state.global_step,
                "update": self.state.update + 1,
                "rollout_reward_mean": rollout_reward_mean,
                "rollout_reward_sum": float(rollout.rewards.sum().item()),
                "rollout_value_mean": float(rollout.old_values.mean().item()),
                "dataset_index": self._current_dataset_index(),
                "time_real": int(self.current_obs["time_real"]) if self.current_obs is not None else None,
                "episodes_seen": self.env.episode_id,
                "ppo_epochs_completed": epochs_completed,
                "ppo_minibatches_planned": minibatches_planned,
                "ppo_minibatches_processed": minibatches_processed,
                "ppo_optimizer_steps": optimizer_steps,
                "ppo_optimizer_steps_skipped": optimizer_steps_skipped,
                "ppo_actor_optimizer_steps_applied": actor_optimizer_steps_applied,
                "ppo_actor_optimizer_steps_skipped_kl": optimizer_steps_skipped,
                "ppo_actor_minibatches_not_executed": actor_minibatches_not_executed,
                "ppo_actor_minibatches_lost": actor_minibatches_lost,
                "ppo_actor_minibatch_loss_rate": (
                    float(actor_minibatches_lost / minibatches_planned)
                    if minibatches_planned > 0
                    else 0.0
                ),
                "ppo_kl_early_stop": float(kl_early_stop),
                "ppo_kl_early_stop_reason": kl_early_stop_reason,
                "ppo_kl_early_stop_active_decision_count": (
                    kl_early_stop_active_decision_count
                ),
                "ppo_kl_early_stop_batch_step_count": (
                    kl_early_stop_batch_step_count
                ),
                "ppo_kl_early_stop_active_decision_rate": (
                    float(
                        kl_early_stop_active_decision_count
                        / kl_early_stop_batch_step_count
                    )
                    if kl_early_stop_batch_step_count > 0
                    else 0.0
                ),
            }
        )
        reduced.update(lr_adapt)
        reduced.update(self._collect_sequence_core_diagnostics())
        reduced.update(rollout.diagnostics)
        reduced.update(
            self._update_entry_supervision_competence(
                reduced,
                rollout_steps=int(rollout.rewards.numel()),
            )
        )
        self._log_head_metrics(rollout, reduced)
        return reduced

    def _current_learning_rate(self) -> float:
        if not self.optimizer.param_groups:
            return float(self.config.learning_rate)
        for group in self.optimizer.param_groups:
            if group.get("optimizer_role") == "actor_shared":
                return float(group.get("lr", self.config.learning_rate))
        return float(self.optimizer.param_groups[0].get("lr", self.config.learning_rate))

    def _current_critic_learning_rate(self) -> float:
        for group in self.optimizer.param_groups:
            if group.get("optimizer_role") == "critic":
                return float(group.get("lr", self.config.critic_learning_rate))
        return float(self.config.critic_learning_rate)

    def _set_learning_rate(self, learning_rate: float) -> None:
        value = float(learning_rate)
        adaptive_groups = [
            group
            for group in self.optimizer.param_groups
            if bool(group.get("adaptive_lr", False))
        ]
        if not adaptive_groups:
            adaptive_groups = list(self.optimizer.param_groups)
        for group in adaptive_groups:
            group["lr"] = value

    def _kl_early_stop_threshold(self) -> float:
        target = float(self.config.target_kl)
        multiplier = float(self.config.kl_early_stop_multiplier)
        return max(target * multiplier, 0.0)

    def _kl_early_stop_triggered(self, approx_kl: float) -> bool:
        if not bool(self.config.kl_early_stop_enabled):
            return False
        threshold = self._kl_early_stop_threshold()
        return threshold > 0.0 and float(approx_kl) > threshold

    def _adapt_learning_rate(
        self,
        *,
        approx_kl: float,
        clip_fraction: float,
        early_stopped: bool,
        early_stop_active_decisions: int = 0,
    ) -> dict[str, Any]:
        lr_before = self._current_learning_rate()
        min_early_stop_decisions = max(
            int(self.config.adaptive_lr_early_stop_min_active_decisions),
            0,
        )
        early_stop_active_decisions = max(int(early_stop_active_decisions), 0)
        early_stop_lr_eligible = bool(
            early_stopped
            and (
                min_early_stop_decisions <= 0
                or early_stop_active_decisions >= min_early_stop_decisions
            )
        )
        if not bool(self.config.adaptive_lr_enabled):
            return {
                "learning_rate_before_adapt": lr_before,
                "learning_rate_after_adapt": lr_before,
                "learning_rate_action": "disabled",
                "learning_rate_early_stop_active_decisions": (
                    early_stop_active_decisions
                ),
                "learning_rate_early_stop_min_active_decisions": (
                    min_early_stop_decisions
                ),
                "learning_rate_early_stop_eligible": float(
                    early_stop_lr_eligible
                ),
            }

        target_kl = max(float(self.config.target_kl), 0.0)
        low_kl = target_kl * max(float(self.config.adaptive_lr_low_kl_fraction), 0.0)
        high_kl = target_kl * max(float(self.config.adaptive_lr_high_kl_fraction), 0.0)
        low_clip = max(float(self.config.adaptive_lr_low_clip_fraction), 0.0)
        high_clip = max(float(self.config.adaptive_lr_high_clip_fraction), 0.0)
        lr_min = max(float(self.config.adaptive_lr_min), 0.0)
        lr_max = max(float(self.config.adaptive_lr_max), lr_min)

        action = "hold"
        lr_after = lr_before
        distribution_too_far = bool(
            (high_kl > 0.0 and approx_kl > high_kl)
            or clip_fraction > high_clip
        )
        if early_stop_lr_eligible or distribution_too_far:
            lr_after = max(lr_before * float(self.config.adaptive_lr_down_factor), lr_min)
            action = "down"
        elif early_stopped:
            action = "hold_low_sample_early_stop"
        elif target_kl > 0.0 and approx_kl < low_kl and clip_fraction < low_clip:
            lr_after = min(lr_before * float(self.config.adaptive_lr_up_factor), lr_max)
            action = "up"

        if lr_after != lr_before:
            self._set_learning_rate(lr_after)

        return {
            "learning_rate_before_adapt": float(lr_before),
            "learning_rate_after_adapt": float(lr_after),
            "learning_rate_action": action,
            "target_kl": float(target_kl),
            "target_clip_fraction_low": float(low_clip),
            "target_clip_fraction_high": float(high_clip),
            "learning_rate_distribution_too_far": float(distribution_too_far),
            "learning_rate_early_stop_active_decisions": (
                early_stop_active_decisions
            ),
            "learning_rate_early_stop_min_active_decisions": (
                min_early_stop_decisions
            ),
            "learning_rate_early_stop_eligible": float(
                early_stop_lr_eligible
            ),
        }

    def _reset_sequence_core_diagnostics(self) -> None:
        core = getattr(self.policy, "actor_hybrid", None) or getattr(self.policy, "actor_mambagate", None)
        if core is not None and hasattr(core, "reset_diagnostics"):
            core.reset_diagnostics(enabled=True)

    def _collect_sequence_core_diagnostics(self) -> dict[str, float]:
        diagnostics: dict[str, float] = {}
        hybrid = getattr(self.policy, "actor_hybrid", None)
        if hybrid is not None and hasattr(hybrid, "last_branch_weights_mean"):
            mean = hybrid.last_branch_weights_mean
            if mean is not None:
                values = mean.detach().cpu().tolist()
                diagnostics.update(
                    {
                        "sequence_branch_weight_gru": float(values[0]),
                        "sequence_branch_weight_retnet": float(values[1]),
                        "sequence_branch_weight_mamba": float(values[2]),
                        "sequence_branch_weight_entropy": float(hybrid.last_branch_weights_entropy or 0.0),
                    }
                )
            if hasattr(hybrid, "disable_diagnostics"):
                hybrid.disable_diagnostics()
        mambagate = getattr(self.policy, "actor_mambagate", None)
        if mambagate is not None and hasattr(mambagate, "last_gate_weights_mean"):
            mean = mambagate.last_gate_weights_mean
            if mean is not None:
                values = mean.detach().cpu().tolist()
                diagnostics.update(
                    {
                        "sequence_gate_weight_gru": float(values[0]),
                        "sequence_gate_weight_retnet": float(values[1]),
                        "sequence_gate_weight_entropy": float(mambagate.last_gate_weights_entropy or 0.0),
                    }
                )
            raw_mean = (
                mambagate.last_gate_raw_weights_mean
                if hasattr(mambagate, "last_gate_raw_weights_mean")
                else None
            )
            if raw_mean is not None:
                raw_values = raw_mean.detach().cpu().tolist()
                diagnostics.update(
                    {
                        "sequence_gate_raw_weight_gru_diag": float(raw_values[0]),
                        "sequence_gate_raw_weight_retnet_diag": float(raw_values[1]),
                        "sequence_gate_raw_weight_entropy_diag": float(
                            mambagate.last_gate_raw_weights_entropy or 0.0
                        ),
                    }
                )
            if hasattr(mambagate, "disable_diagnostics"):
                mambagate.disable_diagnostics()
        return diagnostics

    def _initialize_runtime(self) -> None:
        warm_start = self._policy_init_summary is not None
        startup_mode = "policy_warm_start" if warm_start else "fresh_start"
        if self.config.resume and self._try_resume_from_checkpoint():
            return
        if self.config.resume:
            self._startup_mode = "resume_miss"
            startup_mode = (
                "policy_warm_start_after_resume_miss"
                if warm_start
                else "fresh_start_after_resume_miss"
            )
            dataset_pointer_raw = self._read_dataset_pointer_raw()
            self._print_console_event(
                "RESUME_MISS",
                {
                    "reason": "no_valid_checkpoint_found",
                    "checkpoint_dir": str(self.artifacts.checkpoints),
                    "dataset_pointer": str(self.artifacts.dataset_pointer_txt),
                },
            )
        else:
            dataset_pointer_raw = self._read_dataset_pointer_raw()

        start_index = self._coerce_start_index(self.env.decision_start)
        self.current_obs, _ = self.env.reset(start_index=start_index)
        self.current_policy_state = self.policy.initial_state(1, device=self.device)
        start_payload = {
            "dataset_index": start_index,
            "resume": False,
            "policy_init": self._policy_init_summary,
            "global_step": 0,
            "optimizer_state_entries": len(self.optimizer.state),
        }
        self.logger.log(
            "policy_warm_start" if warm_start else "fresh_start",
            start_payload,
        )
        self._startup_mode = startup_mode
        self._startup_checkpoint = None
        self._startup_summary = {
            "mode": self._startup_mode,
            "resume_requested": self.config.resume,
            "checkpoint_path": None,
            "checkpoint_global_step": 0,
            "checkpoint_update": 0,
            "checkpoint_dataset_index": None,
            "dataset_pointer_file": str(self.artifacts.dataset_pointer_txt),
            "dataset_pointer_raw": dataset_pointer_raw,
            "resume_start_index": start_index,
            "resume_time_real": int(self.current_obs["time_real"]),
            "next_checkpoint_step": self.state.next_checkpoint_step,
            "device": str(self.device),
            "experiment_tag": self.config.experiment_tag,
            "policy_init": self._policy_init_summary,
            "optimizer_state_entries": len(self.optimizer.state),
            "recurrent_state_fresh": True,
        }
        self._print_console_event(
            "POLICY_WARM_START" if warm_start else "FRESH_START",
            {
                "dataset_index": start_index,
                "global_step": self.state.global_step,
                "update": self.state.update,
                "checkpoint": None,
                "policy_init_checkpoint": (
                    self._policy_init_summary["checkpoint_path"]
                    if self._policy_init_summary is not None
                    else None
                ),
                "policy_init_source_step": (
                    self._policy_init_summary["source_global_step"]
                    if self._policy_init_summary is not None
                    else None
                ),
                "optimizer_state_entries": len(self.optimizer.state),
            },
        )

    def _try_resume_from_checkpoint(self) -> bool:
        for path in self._checkpoint_candidates():
            try:
                payload = torch.load(path, map_location="cpu")
                self._validate_checkpoint_payload(payload)
                self.policy.load_state_dict(payload["policy_state_dict"])
                self.optimizer.load_state_dict(payload["optimizer_state_dict"])
                self._load_obs_normalizer_state(payload.get("obs_normalizer_state"))
                trainer_state = payload.get("trainer_state", {})
                self.state = TrainerState(**trainer_state)
                self._reconcile_next_checkpoint_step()

                dataset_index = self._read_dataset_pointer()
                if dataset_index is None:
                    dataset_index = int(payload.get("dataset_index", self.env.decision_start))
                dataset_index = self._coerce_start_index(dataset_index)

                self.current_obs, _ = self.env.reset(start_index=dataset_index)
                self.current_policy_state = self.policy.initial_state(1, device=self.device)
                self._startup_mode = "resume"
                self._startup_checkpoint = str(path)
                pointer_raw = self._read_dataset_pointer_raw()
                self._startup_summary = {
                    "mode": self._startup_mode,
                    "resume_requested": True,
                    "checkpoint_path": str(path),
                    "checkpoint_global_step": self.state.global_step,
                    "checkpoint_update": self.state.update,
                    "checkpoint_dataset_index": int(payload.get("dataset_index", dataset_index)),
                    "dataset_pointer_file": str(self.artifacts.dataset_pointer_txt),
                    "dataset_pointer_raw": pointer_raw,
                    "resume_start_index": dataset_index,
                    "resume_time_real": int(self.current_obs["time_real"]),
                    "next_checkpoint_step": self.state.next_checkpoint_step,
                    "device": str(self.device),
                    "experiment_tag": self.config.experiment_tag,
                }
                self.logger.log(
                    "resume",
                    {
                        "checkpoint_path": str(path),
                        "dataset_index": dataset_index,
                        "global_step": self.state.global_step,
                        "update": self.state.update,
                    },
                )
                self._print_console_event(
                    "RESUME",
                    {
                        "checkpoint": str(path),
                        "dataset_index": dataset_index,
                        "global_step": self.state.global_step,
                        "update": self.state.update,
                    },
                )
                return True
            except Exception as exc:
                self.logger.log(
                    "checkpoint_invalid",
                    {
                        "checkpoint_path": str(path),
                        "error": repr(exc),
                    },
                )
                self._print_console_event(
                    "CHECKPOINT_INVALID",
                    {
                        "checkpoint_path": str(path),
                        "error": repr(exc),
                    },
                )
        return False

    def _checkpoint_candidates(self) -> list[Path]:
        candidates: list[Path] = []
        if self.artifacts.last_checkpoint_txt.exists():
            text = self.artifacts.last_checkpoint_txt.read_text(encoding="utf-8").strip()
            if text:
                candidates.append(Path(text))
        candidates.extend(sorted(self.artifacts.checkpoints.glob("checkpoint_step_*.pt"), reverse=True))

        ordered: list[Path] = []
        seen: set[str] = set()
        for path in candidates:
            key = str(path.resolve()) if path.exists() else str(path)
            if key in seen:
                continue
            seen.add(key)
            ordered.append(path)
        return ordered

    def _validate_checkpoint_payload(self, payload: Mapping[str, Any]) -> None:
        if "policy_state_dict" not in payload:
            raise KeyError("Checkpoint missing policy_state_dict.")
        if "optimizer_state_dict" not in payload:
            raise KeyError("Checkpoint missing optimizer_state_dict.")
        probe_policy = PolicyV1(copy.deepcopy(self.policy.config))
        probe_actor_parameters, probe_critic_parameters = self._partition_optimizer_parameters(
            probe_policy
        )
        probe_optimizer = torch.optim.Adam(
            [
                {
                    "params": probe_actor_parameters,
                    "lr": float(self.config.learning_rate),
                    "optimizer_role": "actor_shared",
                    "adaptive_lr": True,
                },
                {
                    "params": probe_critic_parameters,
                    "lr": float(self.config.critic_learning_rate),
                    "optimizer_role": "critic",
                    "adaptive_lr": False,
                },
            ]
        )
        probe_policy.load_state_dict(payload["policy_state_dict"])
        probe_optimizer.load_state_dict(payload["optimizer_state_dict"])
        trainer_state = payload.get("trainer_state")
        if trainer_state is not None:
            TrainerState(**trainer_state)

    def _read_dataset_pointer(self) -> int | None:
        raw = self._read_dataset_pointer_raw()
        if raw is None:
            return None
        try:
            return int(raw)
        except ValueError:
            return None

    def _read_dataset_pointer_raw(self) -> str | None:
        if not self.artifacts.dataset_pointer_txt.exists():
            return None
        text = self.artifacts.dataset_pointer_txt.read_text(encoding="utf-8").strip()
        if not text:
            return None
        return text

    def _load_obs_normalizer_state(self, checkpoint_state: Mapping[str, Any] | None = None) -> None:
        if self.artifacts.obs_normalizer_json.exists():
            payload = json.loads(self.artifacts.obs_normalizer_json.read_text(encoding="utf-8"))
            self.obs_normalizer.load_state_dict(payload)
        elif checkpoint_state is not None:
            self.obs_normalizer.load_state_dict(checkpoint_state)
        if bool(self.config.raw_account_zero_spread):
            self.obs_normalizer.force_constant_features(
                "market_features",
                self.env.raw_spread_market_feature_indices(),
                value=0.0,
            )

    def _maybe_save_checkpoint(self) -> None:
        if self.state.global_step < self.state.next_checkpoint_step:
            return
        while self.state.next_checkpoint_step <= self.state.global_step:
            self.state.next_checkpoint_step += self.config.checkpoint_every_steps
        self._save_checkpoint(force=False)

    def _save_checkpoint(self, *, force: bool) -> None:
        if self.current_obs is None:
            return

        checkpoint_path = self.artifacts.checkpoints / f"checkpoint_step_{self.state.global_step:09d}.pt"
        payload = {
            "saved_at": datetime.now(UTC).isoformat(),
            "policy_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "obs_normalizer_state": self.obs_normalizer.state_dict(),
            "trainer_state": asdict(self.state),
            "dataset_index": self._current_dataset_index(),
            "policy_config": asdict(self.policy.config),
            "training_config": asdict(self.config),
        }
        torch.save(payload, checkpoint_path)

        dataset_index = self._current_dataset_index()
        self.obs_normalizer.save(self.artifacts.obs_normalizer_json)
        self.artifacts.last_checkpoint_txt.write_text(str(checkpoint_path), encoding="utf-8")
        self.artifacts.dataset_pointer_txt.write_text(str(dataset_index), encoding="utf-8")
        self.artifacts.resume_state_json.write_text(
            json.dumps(
                {
                    "saved_at": payload["saved_at"],
                    "checkpoint_path": str(checkpoint_path),
                    "dataset_index": dataset_index,
                    "global_step": self.state.global_step,
                    "update": self.state.update,
                    "next_checkpoint_step": self.state.next_checkpoint_step,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        self.logger.log(
            "checkpoint_saved",
            {
                "checkpoint_path": str(checkpoint_path),
                "dataset_index": dataset_index,
                "global_step": self.state.global_step,
                "update": self.state.update,
                "next_checkpoint_step": self.state.next_checkpoint_step,
                "force": force,
            },
        )
        self._print_console_event(
            "CHECKPOINT_SAVED",
            {
                "checkpoint": str(checkpoint_path),
                "dataset_index": dataset_index,
                "global_step": self.state.global_step,
                "update": self.state.update,
                "force": force,
            },
        )

    def _current_dataset_index(self) -> int:
        if self.current_obs is not None:
            return int(self.current_obs["index"])
        return int(self.env.current_index)

    def _next_episode_start_index(self) -> int:
        current_index = int(self.env.current_index)
        if current_index >= self.env.decision_end:
            return int(self.env.decision_start)
        return self._coerce_start_index(current_index)

    def _coerce_start_index(self, index: int) -> int:
        if not (self.env.decision_start <= index < self.env.decision_end):
            index = self.env.decision_start
        candidate = int(index)
        while candidate < self.env.decision_end and not bool(self.env.valid_mask[candidate]):
            candidate += 1
        if candidate >= self.env.decision_end:
            candidate = self.env.decision_start
            while candidate < self.env.decision_end and not bool(self.env.valid_mask[candidate]):
                candidate += 1
        if candidate >= self.env.decision_end:
            raise RuntimeError("No valid start index available in the selected split.")
        return candidate

    def _reconcile_next_checkpoint_step(self) -> None:
        if self.state.next_checkpoint_step <= 0:
            self.state.next_checkpoint_step = self.config.checkpoint_every_steps
        while self.state.next_checkpoint_step <= self.state.global_step:
            self.state.next_checkpoint_step += self.config.checkpoint_every_steps

    def _recurrent_minibatches_per_epoch(self, rollout: RolloutBatch) -> int:
        chunk_lengths = [int(length) for length in rollout.chunk_lengths.tolist()]
        if not chunk_lengths:
            return 0
        uniform_chunking = (
            len(set(chunk_lengths)) == 1
            and chunk_lengths[0] == int(self.config.sequence_length)
        )
        if not uniform_chunking:
            return 1
        chunks_per_minibatch = max(
            int(self.config.minibatch_size) // chunk_lengths[0],
            1,
        )
        return int(math.ceil(len(chunk_lengths) / chunks_per_minibatch))

    def _iter_recurrent_minibatches(
        self,
        *,
        rollout: RolloutBatch,
        market: Tensor,
        position: Tensor,
        bypass: Tensor,
        oracle_context_fast: Tensor,
        oracle_context_mid: Tensor,
        oracle_context_slow: Tensor,
        episode_starts: Tensor,
        action_masks: dict[str, Tensor],
        actions: dict[str, Tensor],
        old_log_probs: Tensor,
        returns: Tensor,
        advantages: Tensor,
        oracle_targets_by_horizon: Mapping[str, Tensor],
        oracle_side_targets_by_horizon: Mapping[str, Tensor],
        entry_operational_targets: Tensor,
        entry_teacher_sample_weights: Tensor,
        entry_semantic_targets: Tensor,
        entry_outcome_long_targets: Tensor,
        entry_outcome_short_targets: Tensor,
        late_continuation_long_targets: Tensor,
        late_continuation_short_targets: Tensor,
        entry_realized_supervision_weights: Tensor,
        management_operational_targets: Tensor,
        management_semantic_targets: Tensor,
    ) -> list[dict[str, Any]]:
        chunk_lengths = rollout.chunk_lengths.tolist()
        if not chunk_lengths:
            return []

        uniform_chunking = (
            len(set(int(length) for length in chunk_lengths)) == 1
            and int(chunk_lengths[0]) == int(self.config.sequence_length)
        )
        if not uniform_chunking:
            initial_state = PolicyState(
                actor_lstm_h=rollout.initial_state.actor_lstm_h.to(self.device),
                actor_lstm_c=rollout.initial_state.actor_lstm_c.to(self.device),
                actor_gru_h=rollout.initial_state.actor_gru_h.to(self.device),
                critic_gru_h=rollout.initial_state.critic_gru_h.to(self.device),
            )
            return [
                {
                    "initial_state": initial_state,
                    "market": market,
                    "position": position,
                    "bypass": bypass,
                    "oracle_context_fast": oracle_context_fast,
                    "oracle_context_mid": oracle_context_mid,
                    "oracle_context_slow": oracle_context_slow,
                    "episode_starts": episode_starts,
                    "action_masks": action_masks,
                    "actions": actions,
                    "old_log_probs": old_log_probs,
                    "returns": returns,
                    "advantages": advantages,
                    "oracle_targets_by_horizon": oracle_targets_by_horizon,
                    "oracle_side_targets_by_horizon": oracle_side_targets_by_horizon,
                    "entry_operational_targets": entry_operational_targets,
                    "entry_teacher_sample_weights": entry_teacher_sample_weights,
                    "entry_semantic_targets": entry_semantic_targets,
                    "entry_outcome_long_targets": entry_outcome_long_targets,
                    "entry_outcome_short_targets": entry_outcome_short_targets,
                    "late_continuation_long_targets": late_continuation_long_targets,
                    "late_continuation_short_targets": late_continuation_short_targets,
                    "entry_realized_supervision_weights": entry_realized_supervision_weights,
                    "management_operational_targets": management_operational_targets,
                    "management_semantic_targets": management_semantic_targets,
                }
            ]

        seq_len = int(chunk_lengths[0])
        chunk_starts = [int(value) for value in rollout.chunk_starts.tolist()]
        num_chunks = len(chunk_starts)
        chunks_per_minibatch = max(self.config.minibatch_size // seq_len, 1)
        permutation = torch.randperm(num_chunks).tolist()
        batches: list[dict[str, Any]] = []
        chunk_initial_state = rollout.chunk_initial_state

        for start_idx in range(0, num_chunks, chunks_per_minibatch):
            selected = permutation[start_idx : start_idx + chunks_per_minibatch]
            starts = [chunk_starts[idx] for idx in selected]
            state_index = torch.tensor(selected, dtype=torch.int64)
            batch = {
                "initial_state": PolicyState(
                    actor_lstm_h=chunk_initial_state.actor_lstm_h.index_select(1, state_index).to(self.device),
                    actor_lstm_c=chunk_initial_state.actor_lstm_c.index_select(1, state_index).to(self.device),
                    actor_gru_h=chunk_initial_state.actor_gru_h.index_select(1, state_index).to(self.device),
                    critic_gru_h=chunk_initial_state.critic_gru_h.index_select(1, state_index).to(self.device),
                ),
                "market": torch.stack([market[0, pos : pos + seq_len] for pos in starts], dim=0),
                "position": torch.stack([position[0, pos : pos + seq_len] for pos in starts], dim=0),
                "bypass": torch.stack([bypass[0, pos : pos + seq_len] for pos in starts], dim=0),
                "oracle_context_fast": torch.stack([oracle_context_fast[0, pos : pos + seq_len] for pos in starts], dim=0),
                "oracle_context_mid": torch.stack([oracle_context_mid[0, pos : pos + seq_len] for pos in starts], dim=0),
                "oracle_context_slow": torch.stack([oracle_context_slow[0, pos : pos + seq_len] for pos in starts], dim=0),
                "episode_starts": torch.stack([episode_starts[0, pos : pos + seq_len] for pos in starts], dim=0),
                "action_masks": {
                    name: torch.stack([tensor[0, pos : pos + seq_len] for pos in starts], dim=0)
                    for name, tensor in action_masks.items()
                },
                "actions": {
                    name: torch.stack([tensor[0, pos : pos + seq_len] for pos in starts], dim=0)
                    for name, tensor in actions.items()
                },
                "old_log_probs": torch.stack([old_log_probs[0, pos : pos + seq_len] for pos in starts], dim=0),
                "returns": torch.stack([returns[0, pos : pos + seq_len] for pos in starts], dim=0),
                "advantages": torch.stack([advantages[0, pos : pos + seq_len] for pos in starts], dim=0),
                "oracle_targets_by_horizon": {
                    name: torch.stack([tensor[0, pos : pos + seq_len] for pos in starts], dim=0)
                    for name, tensor in oracle_targets_by_horizon.items()
                },
                "oracle_side_targets_by_horizon": {
                    name: torch.stack([tensor[0, pos : pos + seq_len] for pos in starts], dim=0)
                    for name, tensor in oracle_side_targets_by_horizon.items()
                },
                "entry_operational_targets": torch.stack(
                    [entry_operational_targets[0, pos : pos + seq_len] for pos in starts],
                    dim=0,
                ),
                "entry_teacher_sample_weights": torch.stack(
                    [entry_teacher_sample_weights[0, pos : pos + seq_len] for pos in starts],
                    dim=0,
                ),
                "entry_semantic_targets": torch.stack(
                    [entry_semantic_targets[0, pos : pos + seq_len] for pos in starts],
                    dim=0,
                ),
                "entry_outcome_long_targets": torch.stack(
                    [entry_outcome_long_targets[0, pos : pos + seq_len] for pos in starts],
                    dim=0,
                ),
                "entry_outcome_short_targets": torch.stack(
                    [entry_outcome_short_targets[0, pos : pos + seq_len] for pos in starts],
                    dim=0,
                ),
                "late_continuation_long_targets": torch.stack(
                    [late_continuation_long_targets[0, pos : pos + seq_len] for pos in starts],
                    dim=0,
                ),
                "late_continuation_short_targets": torch.stack(
                    [late_continuation_short_targets[0, pos : pos + seq_len] for pos in starts],
                    dim=0,
                ),
                "entry_realized_supervision_weights": torch.stack(
                    [entry_realized_supervision_weights[0, pos : pos + seq_len] for pos in starts],
                    dim=0,
                ),
                "management_operational_targets": torch.stack(
                    [management_operational_targets[0, pos : pos + seq_len] for pos in starts],
                    dim=0,
                ),
                "management_semantic_targets": torch.stack(
                    [management_semantic_targets[0, pos : pos + seq_len] for pos in starts],
                    dim=0,
                ),
            }
            batches.append(batch)
        return batches

    def _bootstrap_value(self) -> float:
        if self.current_obs is None:
            return 0.0
        return self._bootstrap_value_for_observation(self.current_obs, self.current_policy_state)

    def _bootstrap_value_for_observation(self, raw_obs: Mapping[str, Any], state: PolicyState) -> float:
        normalized_obs = self._normalized_observation(raw_obs, update=False)
        (
            market_tensor,
            position_tensor,
            bypass_tensor,
            oracle_context_tensors,
            episode_start_tensor,
            mask_tensors,
        ) = self._load_step_inputs(normalized_obs)
        with torch.inference_mode():
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.use_mixed_precision):
                output = self.policy(
                    market_tensor,
                    position_tensor,
                    bypass_tensor,
                    oracle_context_fast=oracle_context_tensors["fast"],
                    oracle_context_mid=oracle_context_tensors["mid"],
                    oracle_context_slow=oracle_context_tensors["slow"],
                    state=state,
                    episode_starts=episode_start_tensor,
                    action_masks=mask_tensors,
                )
        return float(output.value.squeeze().item())

    def _gae_reward_for_transition(
        self,
        reward: float,
        *,
        terminated: bool,
        truncated: bool,
        timeout_bootstrap_value: float,
    ) -> float:
        reward_for_gae = float(reward)
        if bool(truncated) and not bool(terminated):
            reward_for_gae += float(self.config.gamma) * float(timeout_bootstrap_value)
        return reward_for_gae

    def _gae(
        self,
        *,
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
        last_value: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        advantages = np.zeros_like(rewards, dtype=np.float32)
        gamma = np.float32(self.config.gamma)
        gae_lambda = np.float32(self.config.gae_lambda)
        gae = np.float32(0.0)
        last_value32 = np.float32(last_value)
        for step in range(len(rewards) - 1, -1, -1):
            next_value = last_value32 if step == len(rewards) - 1 else values[step + 1]
            next_non_terminal = np.float32(1.0) - dones[step]
            delta = rewards[step] + gamma * next_value * next_non_terminal - values[step]
            gae = delta + gamma * gae_lambda * next_non_terminal * gae
            advantages[step] = gae
        returns = advantages + values
        return advantages, returns

    def _selected_entry_target(self, action: Mapping[str, int], supervision: Mapping[str, Any]) -> int:
        entry_action = int(action["entry_operational"])
        return self._selected_entry_target_from_entry_target(entry_action, supervision)

    @staticmethod
    def _selected_entry_target_from_entry_target(
        entry_action: int,
        supervision: Mapping[str, Any],
    ) -> int:
        entry_action = int(entry_action)
        if entry_action == 0:
            return int(supervision["entry_target_short"])
        if entry_action == 2:
            return int(supervision["entry_target_long"])
        return -1

    def _selected_management_target(self, supervision: Mapping[str, Any]) -> int:
        return int(supervision["management_semantic_target"])

    def _apply_entry_veto_to_target(
        self,
        raw_target: int,
        output: Any,
        *,
        bar_index: int,
        return_hold_on_veto: bool = True,
    ) -> int:
        """Optionally redirect advisory-vetoed supervised entries to hold.

        Execution always uses the final hard mask. Callers can keep the raw
        pre-veto target for supervised raw-head diagnostics by passing
        ``return_hold_on_veto=False`` while still logging the blocked attempt.
        """
        if int(raw_target) not in (0, 2):
            return int(raw_target)
        with torch.no_grad():
            veto_short = bool(output.oracle_disagree_veto_short.reshape(-1)[0].item())
            veto_long = bool(output.oracle_disagree_veto_long.reshape(-1)[0].item())
            score = float(output.oracle_directional_score.reshape(-1)[0].item())
            confidence = float(output.oracle_directional_confidence.reshape(-1)[0].item())
            outcome_veto_short = bool(output.entry_outcome_veto_short.reshape(-1)[0].item())
            outcome_veto_long = bool(output.entry_outcome_veto_long.reshape(-1)[0].item())
            long_score = float(output.entry_outcome_long_score.reshape(-1)[0].item())
            short_score = float(output.entry_outcome_short_score.reshape(-1)[0].item())
            long_probs = torch.softmax(output.entry_outcome_long_logits.detach(), dim=-1).reshape(-1, 3)[0]
            short_probs = torch.softmax(output.entry_outcome_short_logits.detach(), dim=-1).reshape(-1, 3)[0]
        if bool(self.config.oracle_disagree_veto_enabled) and int(raw_target) == 0 and veto_short:
            self._log_entry_attempt_blocked(
                bar_index=bar_index,
                side=-1,
                blocked_reason="oracle_disagree_veto",
                oracle_label="long",
                oracle_directional_score=score,
                oracle_confidence=confidence,
                supervised_target=int(raw_target),
            )
            return 1 if bool(return_hold_on_veto) else int(raw_target)
        if bool(self.config.oracle_disagree_veto_enabled) and int(raw_target) == 2 and veto_long:
            self._log_entry_attempt_blocked(
                bar_index=bar_index,
                side=1,
                blocked_reason="oracle_disagree_veto",
                oracle_label="short",
                oracle_directional_score=score,
                oracle_confidence=confidence,
                supervised_target=int(raw_target),
            )
            return 1 if bool(return_hold_on_veto) else int(raw_target)
        if bool(self.config.entry_outcome_enabled) and bool(self.config.entry_outcome_veto_enabled):
            if int(raw_target) == 0 and outcome_veto_short:
                self._log_entry_attempt_blocked(
                    bar_index=bar_index,
                    side=-1,
                    blocked_reason="entry_outcome_veto",
                    entry_outcome_side="short",
                    entry_outcome_score=short_score,
                    entry_outcome_bad_prob=float(short_probs[0].item()),
                    entry_outcome_neutral_prob=float(short_probs[1].item()),
                    entry_outcome_good_prob=float(short_probs[2].item()),
                    supervised_target=int(raw_target),
                )
                return 1 if bool(return_hold_on_veto) else int(raw_target)
            if int(raw_target) == 2 and outcome_veto_long:
                self._log_entry_attempt_blocked(
                    bar_index=bar_index,
                    side=1,
                    blocked_reason="entry_outcome_veto",
                    entry_outcome_side="long",
                    entry_outcome_score=long_score,
                    entry_outcome_bad_prob=float(long_probs[0].item()),
                    entry_outcome_neutral_prob=float(long_probs[1].item()),
                    entry_outcome_good_prob=float(long_probs[2].item()),
                    supervised_target=int(raw_target),
                )
                return 1 if bool(return_hold_on_veto) else int(raw_target)
        return int(raw_target)

    def _log_entry_attempt_blocked(self, **payload: Any) -> None:
        """Emit ``entry_attempt_blocked`` to the env logger so check_run /
        compare_runs can aggregate veto firings alongside other rejected
        attempts. Falls back to the trainer logger if the env logger is not
        available (e.g. partial smoke setups)."""
        record = {
            "global_step": int(self.state.global_step),
            "update": int(self.state.update),
            **payload,
        }
        try:
            env_logger = getattr(self.env, "logger", None)
            if env_logger is not None and hasattr(env_logger, "log"):
                env_logger.log("entry_attempt_blocked", record)
                return
        except Exception:
            pass
        self.logger.log("entry_attempt_blocked", record)

    def _build_decision_context(self, output: Any) -> dict[str, Any]:
        """Compact per-step snapshot attached to trade_open events.

        Layout is compact so a single trade_open log line stays small. The
        env stays oracle-agnostic: this is one of potentially many context
        sources the trainer can attach.
        """
        with torch.inference_mode():
            fast_probs = oracle_side_probs_from_logits(output.oracle_fast_logits.detach()).reshape(-1)
            mid_probs = oracle_side_probs_from_logits(output.oracle_mid_logits.detach()).reshape(-1)
            slow_probs = oracle_side_probs_from_logits(output.oracle_slow_logits.detach()).reshape(-1)
            long_outcome_probs = F.softmax(output.entry_outcome_long_logits.detach(), dim=-1).reshape(-1)
            short_outcome_probs = F.softmax(output.entry_outcome_short_logits.detach(), dim=-1).reshape(-1)
            fast_p = fast_probs.tolist()
            mid_p = mid_probs.tolist()
            slow_p = slow_probs.tolist()
            long_outcome_p = long_outcome_probs.tolist()
            short_outcome_p = short_outcome_probs.tolist()

        if min(len(fast_p), len(mid_p), len(slow_p)) < 2:
            return {}

        weight_fast = float(self.config.oracle_prior_fast_weight)
        weight_mid = float(self.config.oracle_prior_mid_weight)
        weight_slow = float(self.config.oracle_prior_slow_weight)
        denom = max(weight_fast + weight_mid + weight_slow, 1e-9)
        score = (
            weight_fast * (fast_p[1] - fast_p[0])
            + weight_mid * (mid_p[1] - mid_p[0])
            + weight_slow * (slow_p[1] - slow_p[0])
        ) / denom
        confidence = (
            weight_fast * max(fast_p[0], fast_p[1])
            + weight_mid * max(mid_p[0], mid_p[1])
            + weight_slow * max(slow_p[0], slow_p[1])
        ) / denom
        threshold = 0.05
        if score >= threshold:
            label = "long"
        elif score <= -threshold:
            label = "short"
        else:
            label = "neutral"

        context: dict[str, Any] = {
            "oracle": {
                "fast_p_short": fast_p[0],
                "fast_p_short_edge": fast_p[0],
                "fast_p_neutral": max(0.0, 1.0 - max(fast_p[0], fast_p[1])),
                "fast_p_no_edge": max(0.0, 1.0 - max(fast_p[0], fast_p[1])),
                "fast_p_long": fast_p[1],
                "fast_p_long_edge": fast_p[1],
                "mid_p_short": mid_p[0],
                "mid_p_short_edge": mid_p[0],
                "mid_p_neutral": max(0.0, 1.0 - max(mid_p[0], mid_p[1])),
                "mid_p_no_edge": max(0.0, 1.0 - max(mid_p[0], mid_p[1])),
                "mid_p_long": mid_p[1],
                "mid_p_long_edge": mid_p[1],
                "slow_p_short": slow_p[0],
                "slow_p_short_edge": slow_p[0],
                "slow_p_neutral": max(0.0, 1.0 - max(slow_p[0], slow_p[1])),
                "slow_p_no_edge": max(0.0, 1.0 - max(slow_p[0], slow_p[1])),
                "slow_p_long": slow_p[1],
                "slow_p_long_edge": slow_p[1],
                "directional_score": score,
                "edge_score": score,
                "confidence": confidence,
                "directional_label": label,
                "edge_label": label,
            }
        }
        if min(len(long_outcome_p), len(short_outcome_p)) >= 3:
            long_score = float(long_outcome_p[2] - long_outcome_p[0])
            short_score = float(short_outcome_p[2] - short_outcome_p[0])
            context["entry_outcome"] = {
                "long_p_bad": long_outcome_p[0],
                "long_p_neutral": long_outcome_p[1],
                "long_p_good": long_outcome_p[2],
                "long_score": long_score,
                "long_label": ENTRY_OUTCOME_LABELS[int(np.argmax(long_outcome_p))],
                "short_p_bad": short_outcome_p[0],
                "short_p_neutral": short_outcome_p[1],
                "short_p_good": short_outcome_p[2],
                "short_score": short_score,
                "short_label": ENTRY_OUTCOME_LABELS[int(np.argmax(short_outcome_p))],
            }
        return context

    def _policy_trace(
        self,
        output: Any,
        actions: Mapping[str, Tensor],
        log_probs: Mapping[str, Tensor],
        entropies: Mapping[str, Tensor],
    ) -> dict[str, Any]:
        trace = {
            "value": float(output.value.squeeze().item()),
            "actions": {name: int(tensor.item()) for name, tensor in actions.items()},
            "log_probs": {name: float(tensor.squeeze().item()) for name, tensor in log_probs.items()},
            "entropies": {name: float(tensor.squeeze().item()) for name, tensor in entropies.items()},
        }
        if not self.config.log_full_policy_trace:
            return trace

        trace.update(
            {
                "entry_operational_logits": tensor_to_list(output.entry_operational_logits),
                "entry_operational_probs": tensor_to_list(F.softmax(output.entry_operational_logits, dim=-1)),
                "entry_semantic_logits": tensor_to_list(output.entry_semantic_logits),
                "entry_semantic_probs": tensor_to_list(F.softmax(output.entry_semantic_logits, dim=-1)),
                "management_operational_logits": tensor_to_list(output.management_operational_logits),
                "management_operational_probs": tensor_to_list(F.softmax(output.management_operational_logits, dim=-1)),
                "management_semantic_logits": tensor_to_list(output.management_semantic_logits),
                "management_semantic_probs": tensor_to_list(F.softmax(output.management_semantic_logits, dim=-1)),
                "oracle_fast_logits": tensor_to_list(output.oracle_fast_logits),
                "oracle_fast_probs": tensor_to_list(oracle_side_probs_from_logits(output.oracle_fast_logits)),
                "oracle_mid_logits": tensor_to_list(output.oracle_mid_logits),
                "oracle_mid_probs": tensor_to_list(oracle_side_probs_from_logits(output.oracle_mid_logits)),
                "oracle_slow_logits": tensor_to_list(output.oracle_slow_logits),
                "oracle_slow_probs": tensor_to_list(oracle_side_probs_from_logits(output.oracle_slow_logits)),
                "oracle_feature": tensor_to_list(output.oracle_feature),
            }
        )
        return trace

    def _render_progress(
        self,
        metrics: Mapping[str, Any] | None = None,
        *,
        phase: str = "train",
        force: bool = False,
        force_newline: bool = False,
    ) -> None:
        if not force and self.state.global_step < self._next_progress_poll_step:
            return
        self._next_progress_poll_step = self.state.global_step + self._progress_poll_stride
        now = time.monotonic()
        if not force and (now - self._last_terminal_render) < self.config.terminal_update_interval_seconds:
            return
        self._last_terminal_render = now
        snapshot = self.env.progress_snapshot()
        total_progress = self.state.global_step / max(self.config.total_timesteps, 1)
        bar_width = 20
        filled = int(bar_width * total_progress)
        bar = "#" * filled + "-" * (bar_width - filled)
        delta_steps = self.state.global_step - self._last_progress_step
        delta_time = max(now - self._last_progress_time, 1e-6)
        if delta_steps > 0:
            inst_rate = delta_steps / delta_time
            if self._display_step_rate <= 0.0:
                self._display_step_rate = inst_rate
            else:
                self._display_step_rate = (0.85 * self._display_step_rate) + (0.15 * inst_rate)
        elif metrics is not None and metrics.get("iteration_seconds") and metrics.get("rollout_steps"):
            iter_seconds = max(float(metrics["iteration_seconds"]), 1e-6)
            self._display_step_rate = float(metrics["rollout_steps"]) / iter_seconds
        elif self._display_step_rate <= 0.0:
            elapsed = max(now - self._train_started_at, 1e-6)
            self._display_step_rate = self.state.global_step / elapsed
        its = self._display_step_rate
        self._last_progress_step = self.state.global_step
        self._last_progress_time = now
        line = (
            f" {bar} {total_progress * 100:5.1f}% "
            f"| {self.state.global_step:,}/{self.config.total_timesteps:,} "
            f"| {phase[:5]:>5} "
            f"| ep {snapshot['episode_progress'] * 100:4.1f}% "
            f"| {its:,.0f} it/s "
            f"| EqGL {snapshot['portfolio_global_usd']:+8.2f} "
            f"| EqEP {snapshot['portfolio_episode_usd']:+8.2f} "
            f"| DDep {snapshot['dd_episode_usd']:7.2f}"
        )
        if metrics is not None:
            line += f" | R {float(metrics.get('rollout_reward_mean', 0.0)):+.4f}"
        pad = max(self._last_progress_line_length - len(line), 0)
        sys.stdout.write("\r" + line + (" " * pad))
        self._last_progress_line_length = len(line)
        if force_newline:
            sys.stdout.write("\n")
            self._last_progress_line_length = 0
        sys.stdout.flush()

    def _maybe_print_terminal_snapshot(self) -> None:
        if self._next_terminal_log_step is None:
            return
        if self.state.global_step < self._next_terminal_log_step:
            return
        snapshot = self.env.progress_snapshot()
        self.logger.log(
            "live_snapshot",
            {
                "global_step": self.state.global_step,
                "episode_id": snapshot["episode_id"],
                "episode_step": snapshot["episode_step"],
                "dataset_index": snapshot["dataset_index"],
                "portfolio_episode_usd": round(snapshot["portfolio_episode_usd"], 2),
                "portfolio_peak_episode_usd": round(snapshot["portfolio_peak_episode_usd"], 2),
                "portfolio_global_usd": round(snapshot["portfolio_global_usd"], 2),
                "portfolio_peak_global_usd": round(snapshot["portfolio_peak_global_usd"], 2),
                "dd_global_usd": round(snapshot["dd_global_usd"], 2),
                "dd_peak_global_usd": round(snapshot["dd_peak_global_usd"], 2),
                "portfolio_current_usd": round(snapshot["portfolio_current_usd"], 2),
                "portfolio_peak_usd": round(snapshot["portfolio_peak_usd"], 2),
                "dd_episode_usd": round(snapshot["dd_episode_usd"], 2),
                "dd_peak_usd": round(snapshot["dd_peak_usd"], 2),
                "win_rate_episode": round(snapshot["win_rate_episode"] * 100.0, 2),
                "win_rate_global": round(snapshot["win_rate_global"] * 100.0, 2),
                "trades_episode": snapshot["trade_count_episode"],
                "trades_global": snapshot["trade_count_global"],
            },
        )
        while self._next_terminal_log_step <= self.state.global_step:
            self._next_terminal_log_step += self.config.terminal_log_every_steps

    def _print_console_banner(self) -> None:
        device_info = str(self.device)
        if torch.cuda.is_available():
            device_info += f" ({torch.cuda.get_device_name(0)})"
        amp_str = "on" if self.use_mixed_precision else "off"
        lines = [
            ("Tag", self.config.experiment_tag),
            ("Device", f"{device_info} | Torch {torch.__version__} | AMP {amp_str}"),
            ("Save root", str(self.artifacts.root)),
            ("Checkpoints", str(self.artifacts.checkpoints)),
            ("Resume file", str(self.artifacts.dataset_pointer_txt)),
            (
                "PPO",
                f"envs {self.config.num_envs} | n_steps {self.config.n_steps:,} | "
                f"batch {self.config.num_envs * self.config.n_steps:,} | "
                f"minibatch {self.config.minibatch_size:,} | seq {self.config.sequence_length}",
            ),
            (
                "Policy",
                f"core {self.config.actor_sequence_core} | "
                f"semantic_heads {'on' if self.config.semantic_action_heads_enabled else 'off'} | "
                f"oracle_heads {'on' if self.config.oracle_heads_enabled else 'off'} | "
                f"PPO {'operational-only' if self.config.ppo_operational_actions_only else 'all-heads'}",
            ),
            (
                "Economy",
                f"RAW spread_zero {'on' if self.config.raw_account_zero_spread else 'off'} | "
                f"round_trip_cost {self.config.slippage_points:.3f} pt | "
                f"SL/TP {self.config.stop_points:.1f}/{self.config.target_points:.1f}",
            ),
            (
                "Episode",
                f"{self.config.env_episode_max_steps:,} steps | "
                f"grace {self.config.barrier_grace_bars} | "
                f"Ckpt every {self.config.checkpoint_every_steps:,} | "
                f"Live log every {self.config.terminal_log_every_steps:,}",
            ),
            (
                "Obs norm",
                f"EMA {self.config.obs_norm_ema_decay:.6f} | "
                f"clip m/p/b/o {self.config.obs_norm_clip_market:.1f}/{self.config.obs_norm_clip_position:.1f}/"
                f"{self.config.obs_norm_clip_bypass:.1f}/{self.config.obs_norm_clip_oracle_context:.1f} | "
                f"oracle_ctx_norm {'on' if self.config.obs_norm_oracle_contexts else 'off'}",
            ),
        ]
        label_w = max(len(k) for k, _ in lines)
        content_lines = [f"  {k:<{label_w}}  {v}" for k, v in lines]
        inner_w = max(len(line) for line in content_lines) + 2
        title = "  Revival Trainer"
        sys.stdout.write("\n")
        sys.stdout.write(f"  +{'=' * inner_w}+\n")
        sys.stdout.write(f"  |{title:<{inner_w}}|\n")
        sys.stdout.write(f"  +{'=' * inner_w}+\n")
        for line in content_lines:
            sys.stdout.write(f"  |{line:<{inner_w}}|\n")
        sys.stdout.write(f"  +{'=' * inner_w}+\n")
        sys.stdout.flush()

    def _print_startup_summary(self) -> None:
        s = self._startup_summary
        ckpt_step = s.get("checkpoint_global_step", 0)
        ckpt_update = s.get("checkpoint_update", 0)
        rows = [
            ("Mode", s.get("mode", "?")),
            ("Tag", s.get("experiment_tag", "?")),
            ("Device", s.get("device", "?")),
            ("Checkpoint", s.get("checkpoint_path") or "(none)"),
            ("Ckpt step/upd", f"{ckpt_step:,} / {ckpt_update:,}"),
            ("Ckpt dataset", s.get("checkpoint_dataset_index") or "-"),
            ("Pointer file", s.get("dataset_pointer_file", "?")),
            ("Pointer raw", s.get("dataset_pointer_raw") or "-"),
            ("Resume index", f"{s.get('resume_start_index', 0):,}"),
            ("Resume time", s.get("resume_time_real", "?")),
            ("PPO batch", f"{self.config.num_envs * self.config.n_steps:,}"),
            ("Minibatch", f"{self.config.minibatch_size:,}"),
            ("Seq length", f"{self.config.sequence_length:,}"),
            ("Obs norm file", str(self.artifacts.obs_normalizer_json)),
            ("Next ckpt", f"{s.get('next_checkpoint_step', 0):,}"),
        ]
        tuning = self.process_tuning_status or {}
        if "requested_process_priority" in tuning:
            requested = str(tuning.get("requested_process_priority"))
            if tuning.get("process_priority_applied"):
                effective = tuning.get("effective_process_priority") or "unknown"
                rows.append(("Proc priority", f"{requested} applied | effective={effective}"))
            else:
                error = tuning.get("process_priority_error") or "unknown error"
                rows.append(("Proc priority", f"{requested} FAILED | {error}"))
        if "requested_cpu_affinity_mask" in tuning:
            requested_mask = int(tuning.get("requested_cpu_affinity_mask", 0))
            if tuning.get("cpu_affinity_applied"):
                effective_mask = tuning.get("effective_cpu_affinity_mask")
                effective = f"0x{int(effective_mask):x}" if effective_mask is not None else "unknown"
                rows.append(("CPU affinity", f"0x{requested_mask:x} applied | effective={effective}"))
            else:
                error = tuning.get("cpu_affinity_error") or "unknown error"
                rows.append(("CPU affinity", f"0x{requested_mask:x} FAILED | {error}"))
        label_w = max(len(k) for k, _ in rows)
        sys.stdout.write("\n")
        sys.stdout.write(f"  -- STARTUP {'-' * 56}\n")
        for k, v in rows:
            sys.stdout.write(f"  |  {k:<{label_w}}   {v}\n")
        sys.stdout.write(f"  {'-' * 68}\n")
        sys.stdout.write(self._format_oracle_schema_banner() + "\n")
        sys.stdout.flush()

    def _format_oracle_schema_banner(self) -> str:
        """Run20 schema-clarity: one-line banner so the operator knows that
        fast/mid/slow are *target horizons* in M1 with multi-timeframe
        context. Falls back to inferred values when running against a bundle
        produced before the schema metadata was added.
        """
        notes = self.env.metadata.get("notes", {}) if isinstance(self.env.metadata, Mapping) else {}
        target_horizons = notes.get("oracle_target_horizons") or notes.get("oracle_horizons") or {}
        target_type = str(notes.get("oracle_target_type") or "directional_legacy")
        context_tfs = notes.get("oracle_context_timeframes") or {
            "fast": "M1",
            "mid": "M5",
            "slow": "M15",
        }
        context_lookbacks = notes.get("oracle_context_lookbacks") or {}

        def _bars(label: str) -> str:
            payload = target_horizons.get(label)
            if isinstance(payload, Mapping):
                bars = payload.get("bars") or payload.get("minutes")
            else:
                bars = payload
            return f"{int(bars)}m" if isinstance(bars, (int, float)) else "?m"

        def _ctx(label: str) -> str:
            tf = str(context_tfs.get(label, "?"))
            lb = context_lookbacks.get(label)
            return f"{tf}/{int(lb)}" if isinstance(lb, (int, float)) else tf

        if not notes.get("oracle_schema_version"):
            return (
                f"  Oracle schema (inferred): targets=M1 bars "
                f"fast={_bars('fast')} mid={_bars('mid')} slow={_bars('slow')} | "
                f"contexts fast={_ctx('fast')} mid={_ctx('mid')} slow={_ctx('slow')}"
            )
        return (
            f"  Oracle schema: {target_type} | targets=M1 bars "
            f"fast={_bars('fast')} mid={_bars('mid')} slow={_bars('slow')} | "
            f"contexts fast={_ctx('fast')} mid={_ctx('mid')} slow={_ctx('slow')}"
        )

    def _print_console_event(self, label: str, payload: Mapping[str, Any]) -> None:
        self._break_progress_line()
        pairs: list[str] = []
        for k, v in payload.items():
            if v is None:
                pairs.append(f"{k}: -")
            elif isinstance(v, bool):
                pairs.append(f"{k}: {'yes' if v else 'no'}")
            elif isinstance(v, float):
                pairs.append(f"{k}: {v:,.2f}")
            elif isinstance(v, int):
                pairs.append(f"{k}: {v:,}")
            else:
                pairs.append(f"{k}: {v}")
        rule_len = max(65 - len(label), 3)
        sys.stdout.write("\n")
        sys.stdout.write(f"  -- {label} {'-' * rule_len}\n")
        sys.stdout.write(f"     {' | '.join(pairs)}\n")
        sys.stdout.flush()
        self._last_terminal_render = 0.0
        self._render_progress(force=True)

    def _print_metric_checkpoint(self, event: Mapping[str, Any]) -> None:
        e = event
        stage = str(e["stage"]).replace("_", " ").upper()
        pf_ep = float(e.get("episode_performance", {}).get("profit_factor", 0.0))
        pf_gl = float(e.get("global_performance", {}).get("profit_factor", 0.0))
        rule = "=" * 92
        self._break_progress_line()
        sys.stdout.write(f"{rule}\n")
        sys.stdout.write(
            f"CHECKPOINT {stage} | ep {e['episode_id']} | "
            f"step {e['episode_step']:,}/{e['episode_max_steps']:,} | "
            f"dataset {e['dataset_index']:,}\n"
        )
        sys.stdout.write(f"{rule}\n")
        sys.stdout.write(
            "EPISODE    "
            f"equity {float(e.get('portfolio_episode_usd', e['episode_performance']['portfolio_current_usd'])):+10.2f}  "
            f"peak {float(e.get('portfolio_peak_episode_usd', e['episode_performance']['portfolio_peak_usd'])):+10.2f}  "
            f"dd {e['dd_episode_usd']:9.2f}\n"
        )
        sys.stdout.write(
            "GLOBAL     "
            f"equity {float(e.get('portfolio_global_usd', e['portfolio_current_usd'])):+10.2f}  "
            f"peak {float(e.get('portfolio_peak_global_usd', e['portfolio_peak_usd'])):+10.2f}  "
            f"dd_now {float(e.get('dd_global_usd', e['global_performance'].get('current_drawdown_usd', 0.0))):9.2f}  "
            f"dd_max {float(e.get('dd_peak_global_usd', e['dd_peak_usd'])):9.2f}\n"
        )
        sys.stdout.write(
            "WINRATE    "
            f"ep {e['win_rate_episode'] * 100:6.2f}%  "
            f"gl {e['win_rate_global'] * 100:6.2f}%  "
            f"pf_ep {pf_ep:5.2f}  "
            f"pf_gl {pf_gl:5.2f}\n"
        )
        sys.stdout.write(
            "W/L AVG    "
            f"winner_ep {e['avg_winner_episode_usd']:+8.2f}  "
            f"winner_gl {e['avg_winner_global_usd']:+8.2f}  "
            f"loser_ep {e['avg_loser_episode_usd']:+8.2f}  "
            f"loser_gl {e['avg_loser_global_usd']:+8.2f}\n"
        )
        sys.stdout.write(
            "ACTIVITY   "
            f"trades/day ep {e['trades_per_day_episode']:7.2f}  "
            f"gl {e['trades_per_day_global']:7.2f}  "
            f"trades ep/gl {e['trade_count_episode']:4d}/{e['trade_count_global']:4d}  "
            f"entries ep/gl {e['entry_count_episode']:4d}/{e['entry_count_global']:4d}\n"
        )
        sys.stdout.write(
            "EXITS      "
            f"manual ep/gl {e['manual_close_count_episode']:4d}/{e['manual_close_count_global']:4d}  "
            f"tp ep/gl {e['auto_tp_count_episode']:4d}/{e['auto_tp_count_global']:4d}  "
            f"sl ep/gl {e['auto_stop_count_episode']:4d}/{e['auto_stop_count_global']:4d}  "
            f"open_now {e['open_positions_current']:2d}\n"
        )
        sys.stdout.write(
            "QUALITY    "
            f"invalid ep/gl {e['invalid_action_count_episode']:4d}/{e['invalid_action_count_global']:4d}  "
            f"time_real {e['time_real']}\n"
        )
        teacher_opportunities = int(e.get("teacher_opportunity_count_global", 0))
        if teacher_opportunities > 0:
            sys.stdout.write(
                "TEACHER    "
                f"opp ep/gl {int(e.get('teacher_opportunity_count_episode', 0)):4d}/"
                f"{teacher_opportunities:4d}  "
                f"accept ep/gl {int(e.get('teacher_accept_count_episode', 0)):4d}/"
                f"{int(e.get('teacher_accept_count_global', 0)):4d}  "
                f"skip ep/gl {int(e.get('teacher_skip_count_episode', 0)):4d}/"
                f"{int(e.get('teacher_skip_count_global', 0)):4d}  "
                f"accept_gl {100.0 * float(e.get('teacher_accept_rate_global', 0.0)):6.2f}%\n"
            )
        sys.stdout.write(f"{rule}\n")
        sys.stdout.flush()
        self._render_progress(force=True)

    def _print_update_summary(self, metrics: Mapping[str, Any]) -> None:
        m = metrics
        update = int(m.get("update", self.state.update))
        global_step = int(m.get("global_step", self.state.global_step))
        dataset_index = int(m.get("dataset_index", self._current_dataset_index()))
        rollout_steps = max(int(m.get("rollout_steps", 0)), 1)
        collect_s = max(float(m.get("collect_seconds", 0.0)), 1e-9)
        update_s = max(float(m.get("update_seconds", 0.0)), 1e-9)
        iter_s = max(float(m.get("iteration_seconds", 0.0)), 1e-9)
        elapsed_s = float(m.get("time_elapsed_seconds", 0.0))

        snapshot = self.env.progress_snapshot()
        entry_cts = self._format_action_counts(m.get("entry_action_counts", {}), ENTRY_ACTION_LABELS)
        mng_cts = self._format_action_counts(
            m.get("management_action_counts", {}), self.management_action_labels
        )
        guide_cts = self._format_action_counts(
            m.get("management_target_counts", {}), self.management_action_labels
        )

        rows: list[tuple[str, str]] = [
            ("rollout/", ""),
            ("  iteration", str(update)),
            ("  global_step", f"{global_step:,}"),
            ("  dataset_index", f"{dataset_index:,}"),
            ("  ep_step", f"{snapshot['episode_step']:,}/{snapshot['episode_max_steps']:,}"),
            ("  reward_mean", f"{float(m.get('rollout_reward_mean', 0.0)):.6f}"),
            ("  reward_sum", f"{float(m.get('rollout_reward_sum', 0.0)):.6f}"),
            ("  value_mean", f"{float(m.get('rollout_value_mean', 0.0)):.6f}"),
            ("actions/", ""),
            ("  entry_s/h/b", entry_cts),
            ("  manage_h/c1/c2", mng_cts),
            ("  guide_h/c1/c2", guide_cts),
            ("  close_signal_steps", str(int(m.get("management_close_signal_steps", 0)))),
            ("trading/", ""),
            ("  entries_opened", str(int(m.get("rollout_entries_opened", 0)))),
            ("  closes_total", str(int(m.get("rollout_closes_total", 0)))),
            ("  manual_closes", str(int(m.get("rollout_manual_closes", 0)))),
            ("  auto_tp", str(int(m.get("rollout_auto_tp_closes", 0)))),
            ("  auto_sl", str(int(m.get("rollout_auto_stop_closes", 0)))),
            ("  open_positions", str(int(m.get("open_positions_end", snapshot["open_positions_current"])))),
            ("  invalid_actions", str(int(m.get("rollout_invalid_actions", 0)))),
            (
                "  teacher opp/a/s",
                f"{int(m.get('rollout_teacher_opportunities', 0))}/"
                f"{int(m.get('rollout_teacher_accepts', 0))}/"
                f"{int(m.get('rollout_teacher_skips', 0))}",
            ),
            (
                "  teacher_accept_rate",
                f"{100.0 * float(m.get('rollout_teacher_accept_rate', 0.0)):.2f}%",
            ),
            ("train/", ""),
            (
                "  kl active/all",
                f"{float(m.get('approx_kl', 0.0)):.6f}/"
                f"{float(m.get('approx_kl_all_steps', m.get('approx_kl', 0.0))):.6f}",
            ),
            (
                "  clip active/all",
                f"{float(m.get('clip_fraction', 0.0)):.4f}/"
                f"{float(m.get('clip_fraction_all_steps', m.get('clip_fraction', 0.0))):.4f}",
            ),
            (
                "  active_decisions n/r",
                f"{int(float(m.get('ppo_active_decision_count_total', 0.0)))}/"
                f"{100.0 * float(m.get('ppo_active_decision_rate', 0.0)):.2f}%",
            ),
            (
                "  actor_mb ok/skip/miss",
                f"{int(m.get('ppo_actor_optimizer_steps_applied', 0))}/"
                f"{int(m.get('ppo_actor_optimizer_steps_skipped_kl', 0))}/"
                f"{int(m.get('ppo_actor_minibatches_not_executed', 0))}",
            ),
            ("  clip_range", f"{self.config.clip_range:.3f}"),
            (
                "  lr actor/critic",
                f"{float(m.get('learning_rate_after_adapt', m.get('learning_rate', self.config.learning_rate))):.8f}/"
                f"{float(m.get('critic_learning_rate', self.config.critic_learning_rate)):.8f}",
            ),
            ("  lr_action", str(m.get("learning_rate_action", "n/a"))),
            (
                "  kl_stop n/lr",
                f"{bool(float(m.get('ppo_kl_early_stop', 0.0)))}/"
                f"{int(m.get('ppo_kl_early_stop_active_decision_count', 0))}/"
                f"{bool(float(m.get('learning_rate_early_stop_eligible', 0.0)))}",
            ),
            ("  explained_variance", f"{float(m.get('explained_variance', 0.0)):.6f}"),
            (
                "  grad actor/critic",
                f"{float(m.get('actor_grad_norm', 0.0)):.4f}/"
                f"{float(m.get('critic_grad_norm', 0.0)):.4f}",
            ),
            ("  entropy", f"{float(m.get('entropy', 0.0)):.6f}"),
            (
                "  entry_choice ent/rate",
                f"{float(m.get('entry_choice_entropy', 0.0)):.4f}/"
                f"{100.0 * float(m.get('entry_choice_rate', 0.0)):.2f}%",
            ),
            (
                "  manage_choice ent/rate",
                f"{float(m.get('management_choice_entropy', 0.0)):.4f}/"
                f"{100.0 * float(m.get('management_choice_rate', 0.0)):.2f}%",
            ),
            ("  entry_adv", f"{float(m.get('entry_event_advantage_mean', 0.0)):.6f}"),
            (
                "  entry_comp rate/margin",
                f"{100.0 * float(m.get('entry_candidate_action_rate_ema', 0.0)):.2f}%/"
                f"{float(m.get('entry_advantage_margin_ema', 0.0)):.6f}",
            ),
            (
                "  entry_teacher sched/eff",
                f"{float(m.get('entry_operational_coef_scheduled', 0.0)):.5f}/"
                f"{float(m.get('entry_operational_coef_effective', 0.0)):.5f}",
            ),
            (
                "  entry_rescue/zero_streak",
                f"{bool(float(m.get('entry_supervision_competence_gate_active_next', 0.0)))}/"
                f"{int(float(m.get('entry_zero_rollout_streak', 0.0)))}",
            ),
            (
                "  rescue released/streak",
                f"{bool(float(m.get('entry_supervision_rescue_released', 0.0)))}/"
                f"{int(float(m.get('entry_supervision_competent_streak', 0.0)))}",
            ),
            ("  entry_vdelta", f"{float(m.get('entry_event_value_next_delta_mean', 0.0)):.6f}"),
            ("loss/", ""),
            (
                "  policy active/all",
                f"{float(m.get('loss_policy', 0.0)):.6f}/"
                f"{float(m.get('loss_policy_all_steps', m.get('loss_policy', 0.0))):.6f}",
            ),
            ("  value", f"{float(m.get('loss_value', 0.0)):.6f}"),
            ("  oracle", f"{float(m.get('loss_oracle', 0.0)):.6f}"),
            ("  entry_outcome", f"{float(m.get('loss_entry_outcome', 0.0)):.6f}"),
            ("  entry_semantic", f"{float(m.get('loss_entry_semantic', 0.0)):.6f}"),
            ("  management_op", f"{float(m.get('loss_management_operational', 0.0)):.6f}"),
            ("  management_sem", f"{float(m.get('loss_management_semantic', 0.0)):.6f}"),
            ("  seq_gate", f"{float(m.get('loss_sequence_gate_balance', 0.0)):.6f}"),
            (
                "  gate raw g/r",
                f"{float(m.get('sequence_gate_raw_weight_gru', 0.0)):.3f}/"
                f"{float(m.get('sequence_gate_raw_weight_retnet', 0.0)):.3f}",
            ),
            (
                "  gate eff g/r",
                f"{float(m.get('sequence_gate_effective_weight_gru', 0.0)):.3f}/"
                f"{float(m.get('sequence_gate_effective_weight_retnet', 0.0)):.3f}",
            ),
            ("time/", ""),
            ("  collect_fps", f"{rollout_steps / collect_s:.0f}"),
            ("  update_fps", f"{rollout_steps / update_s:.0f}"),
            ("  total_fps", f"{rollout_steps / iter_s:.0f}"),
            ("  collect_seconds", f"{collect_s:.3f}"),
            ("  update_seconds", f"{update_s:.3f}"),
            ("  elapsed_seconds", f"{elapsed_s:.1f}"),
        ]
        self._print_metric_table(rows)
        self._last_terminal_render = 0.0
        self._render_progress(force=True)

    def _break_progress_line(self) -> None:
        if self._last_progress_line_length <= 0:
            return
        sys.stdout.write("\n")
        sys.stdout.flush()
        self._last_progress_line_length = 0

    @staticmethod
    def _print_metric_table(rows: list[tuple[str, str]]) -> None:
        key_w = max(len(k) for k, _ in rows)
        val_w = max((len(v) for _, v in rows if v), default=0)
        table_w = key_w + val_w + 5
        rule = "-" * table_w
        sys.stdout.write("\n")
        sys.stdout.write(f"{rule}\n")
        for key, val in rows:
            if not val:
                sys.stdout.write(f"| {key:<{key_w}} |{' ' * (val_w + 2)}|\n")
            else:
                sys.stdout.write(f"| {key:<{key_w}} | {val:<{val_w}} |\n")
        sys.stdout.write(f"{rule}\n")
        sys.stdout.flush()

    @staticmethod
    def _masked_cross_entropy(logits: Tensor, targets: Tensor, *, label_smoothing: float = 0.0) -> Tensor:
        valid = targets >= 0
        if not torch.any(valid):
            return logits.sum() * 0.0
        smoothing = float(np.clip(label_smoothing, 0.0, 0.99))
        return RecurrentPPOTrainer._mask_aware_cross_entropy(
            logits[valid],
            targets[valid],
            label_smoothing=smoothing,
        )

    @staticmethod
    def _mask_aware_cross_entropy(
        logits: Tensor,
        targets: Tensor,
        *,
        label_smoothing: float = 0.0,
        weight: Tensor | None = None,
        reduction: str = "mean",
    ) -> Tensor:
        smoothing = float(np.clip(label_smoothing, 0.0, 0.99))
        if smoothing <= 0.0:
            return F.cross_entropy(logits, targets, weight=weight, reduction=reduction)

        valid_class_mask = logits > (float(HALF_INVALID_LOGIT) * 0.5)
        valid_count = valid_class_mask.sum(dim=-1, keepdim=True).clamp_min(1)
        target_one_hot = F.one_hot(targets, num_classes=logits.shape[-1]).to(dtype=logits.dtype, device=logits.device)
        smooth_dist = valid_class_mask.to(dtype=logits.dtype) / valid_count.to(dtype=logits.dtype)
        target_dist = (1.0 - smoothing) * target_one_hot + smoothing * smooth_dist
        target_dist = target_dist * valid_class_mask.to(dtype=logits.dtype)
        target_dist = target_dist / target_dist.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        log_probs = torch.log_softmax(logits, dim=-1)
        if weight is not None:
            class_weight = weight.to(device=logits.device, dtype=logits.dtype).view(1, -1)
            losses = -(target_dist * log_probs * class_weight).sum(dim=-1)
        else:
            losses = -(target_dist * log_probs).sum(dim=-1)

        if reduction == "none":
            return losses
        if reduction == "sum":
            return losses.sum()
        if reduction == "mean":
            return losses.mean()
        raise ValueError(f"unsupported reduction: {reduction}")

    @staticmethod
    def _weighted_loss_mean(losses: Tensor, weights: Tensor, valid: Tensor) -> Tensor:
        valid_weights = torch.where(valid, weights, torch.zeros_like(weights))
        denom = valid_weights.sum().clamp_min(1e-8)
        return (losses * valid_weights).sum() / denom

    @staticmethod
    def _cap_weight_mass(
        weights: Tensor,
        *,
        capped_mask: Tensor,
        reference_mask: Tensor,
        max_ratio: float,
    ) -> Tensor:
        ratio = float(max_ratio)
        if ratio < 0.0 or not bool(capped_mask.any().item()):
            return weights
        reference_mass = weights[reference_mask].sum()
        capped_mass = weights[capped_mask].sum()
        if not bool((reference_mass > 0.0).item()) or not bool((capped_mass > 0.0).item()):
            return weights
        scale = torch.clamp((reference_mass.detach() * ratio) / capped_mass.detach(), max=1.0)
        return torch.where(capped_mask, weights * scale, weights)

    def _batch_class_weights(self, targets: Tensor, valid: Tensor, num_classes: int) -> Tensor | None:
        if not bool(self.config.event_weighted_supervision_enabled):
            return None
        if not bool(valid.any().item()):
            return None
        selected = targets[valid].reshape(-1)
        counts = torch.bincount(selected, minlength=int(num_classes)).to(device=targets.device, dtype=torch.float32)
        counts = counts.clamp_min(1.0)
        power = float(self.config.semantic_class_balance_power)
        if power <= 0.0:
            return None
        weights = torch.pow(counts.max() / counts, power)
        weights = weights / weights.mean().clamp_min(1e-8)
        weights = weights.clamp(
            min=float(self.config.semantic_class_weight_min),
            max=float(self.config.semantic_class_weight_max),
        )
        return weights

    def _semantic_head_loss(
        self,
        logits: Tensor,
        targets: Tensor,
        *,
        label_smoothing: float,
        no_signal_index: int | None = None,
        no_signal_weight: float = 1.0,
        no_signal_mass_cap: float = -1.0,
    ) -> Tensor:
        valid = targets >= 0
        if not torch.any(valid):
            return logits.sum() * 0.0
        flat_logits = logits.reshape(-1, logits.shape[-1])
        flat_targets = targets.reshape(-1)
        flat_valid = valid.reshape(-1)
        safe_targets = torch.where(flat_valid, flat_targets, torch.zeros_like(flat_targets))
        class_weights = self._batch_class_weights(safe_targets, flat_valid, logits.shape[-1])
        losses = RecurrentPPOTrainer._mask_aware_cross_entropy(
            flat_logits,
            safe_targets,
            label_smoothing=float(np.clip(label_smoothing, 0.0, 0.99)),
            weight=class_weights,
            reduction="none",
        )
        sample_weights = torch.ones_like(losses)
        if no_signal_index is not None:
            no_signal = flat_valid & (safe_targets == int(no_signal_index))
            signal = flat_valid & (safe_targets != int(no_signal_index))
            sample_weights = torch.where(
                no_signal,
                torch.full_like(sample_weights, float(no_signal_weight)),
                sample_weights,
            )
            sample_weights = RecurrentPPOTrainer._cap_weight_mass(
                sample_weights,
                capped_mask=no_signal,
                reference_mask=signal,
                max_ratio=float(no_signal_mass_cap),
            )
        return RecurrentPPOTrainer._weighted_loss_mean(losses, sample_weights, flat_valid)

    def _management_no_exit_index(self) -> int | None:
        labels = tuple(self.env.metadata.get("labels", {}).get("management_semantic", ()))
        try:
            return labels.index("no_exit")
        except ValueError:
            return None

    def _legal_confidence_penalty_heads(
        self,
        output: Any,
        batch: Mapping[str, Tensor],
        *,
        entry_only: bool = False,
    ) -> list[tuple[Tensor, Tensor]]:
        heads = [
            (output.entry_operational_logits, batch["entry_operational_targets"]),
        ]
        if not entry_only:
            heads.append(
                (
                    output.management_operational_logits,
                    batch["management_operational_targets"],
                )
            )
        if bool(self.config.semantic_action_heads_enabled):
            heads.append(
                (output.entry_semantic_logits, batch["entry_semantic_targets"])
            )
            if not entry_only:
                heads.append(
                    (
                        output.management_semantic_logits,
                        batch["management_semantic_targets"],
                    )
                )
        if not entry_only and bool(self.config.entry_outcome_enabled):
            heads.extend(
                (
                    (
                        output.entry_outcome_long_logits,
                        batch["entry_outcome_long_targets"],
                    ),
                    (
                        output.entry_outcome_short_logits,
                        batch["entry_outcome_short_targets"],
                    ),
                )
            )
        return heads

    def _supervised_confidence_penalty(
        self,
        heads: Iterable[tuple[Tensor, Tensor]],
        *,
        coef: float | None = None,
        threshold: float | None = None,
    ) -> Tensor:
        heads = tuple(heads)
        coef = (
            float(self.config.supervised_confidence_penalty_coef)
            if coef is None
            else float(coef)
        )
        if coef <= 0.0:
            first = next(iter(heads), None)
            if first is None:
                return torch.zeros((), device=self.device, dtype=torch.float32)
            return first[0].sum() * 0.0
        threshold_value = (
            float(self.config.supervised_confidence_penalty_threshold)
            if threshold is None
            else float(threshold)
        )
        threshold = float(np.clip(threshold_value, 0.0, 0.9999))
        penalties: list[Tensor] = []
        for logits, targets in heads:
            flat_logits = logits.reshape(-1, logits.shape[-1])
            flat_targets = targets.reshape(-1)
            valid_target = flat_targets >= 0
            valid_class_count = (flat_logits > (float(HALF_INVALID_LOGIT) * 0.5)).sum(dim=-1)
            valid = valid_target & (valid_class_count > 1)
            if not bool(valid.any().item()):
                continue
            max_prob = torch.softmax(flat_logits[valid], dim=-1).max(dim=-1).values
            penalties.append(torch.relu(max_prob - threshold).pow(2).mean())
        if not penalties:
            first = next(iter(heads), None)
            if first is None:
                return torch.zeros((), device=self.device, dtype=torch.float32)
            return first[0].sum() * 0.0
        return torch.stack(penalties).mean()

    @staticmethod
    def _entry_gate_logits(logits: Tensor) -> Tensor:
        operate_logit = torch.logsumexp(torch.stack((logits[..., 0], logits[..., 2]), dim=-1), dim=-1)
        return torch.stack((logits[..., 1], operate_logit), dim=-1)

    @staticmethod
    def _entry_side_logits(logits: Tensor) -> Tensor:
        return torch.stack((logits[..., 0], logits[..., 2]), dim=-1)

    def _entry_operational_loss_components(
        self,
        logits: Tensor,
        targets: Tensor,
        entry_mask: Tensor,
        *,
        entry_outcome_long_targets: Tensor | None = None,
        entry_outcome_short_targets: Tensor | None = None,
        entry_realized_supervision_weights: Tensor | None = None,
        entry_teacher_sample_weights: Tensor | None = None,
    ) -> dict[str, Tensor]:
        if not bool(self.config.entry_split_supervision_enabled):
            total = RecurrentPPOTrainer._entry_operational_legacy_loss(self, logits, targets, entry_mask)
            zero = total * 0.0
            valid = targets >= 0
            action_target = valid & (targets != 1)
            candidate = entry_mask[..., 0] | entry_mask[..., 2]
            return {
                "total": total,
                "gate": total,
                "side": zero,
                "action_target_rate": action_target.to(dtype=logits.dtype).mean(),
                "candidate_rate": candidate.to(dtype=logits.dtype).mean(),
                "side_supervision_rate": zero,
                "dense_outcome_side_rate": zero,
                "outcome_gate_signal_rate": zero,
                "realized_gate_weight_mean": zero,
                "realized_gate_reweighted_rate": zero,
                "teacher_sample_weight_mean": zero,
                "teacher_reweighted_rate": zero,
            }

        valid = targets >= 0
        if not torch.any(valid):
            zero = logits.sum() * 0.0
            return {
                "total": zero,
                "gate": zero,
                "side": zero,
                "action_target_rate": zero,
                "candidate_rate": zero,
                "side_supervision_rate": zero,
                "dense_outcome_side_rate": zero,
                "outcome_gate_signal_rate": zero,
                "realized_gate_weight_mean": zero,
                "realized_gate_reweighted_rate": zero,
                "teacher_sample_weight_mean": zero,
                "teacher_reweighted_rate": zero,
            }

        safe_targets = torch.where(valid, targets, torch.ones_like(targets))
        action_target = valid & (safe_targets != 1)
        hold_target = valid & (safe_targets == 1)
        short_candidate = entry_mask[..., 0].to(dtype=torch.bool)
        long_candidate = entry_mask[..., 2].to(dtype=torch.bool)
        candidate = short_candidate | long_candidate

        side_logits = RecurrentPPOTrainer._entry_side_logits(logits)
        action_long = action_target & (safe_targets == 2)
        single_short_candidate = hold_target & short_candidate & ~long_candidate
        single_long_candidate = hold_target & long_candidate & ~short_candidate

        outcome_short = torch.zeros_like(valid)
        outcome_long = torch.zeros_like(valid)
        dense_outcome_short = torch.zeros_like(valid)
        dense_outcome_long = torch.zeros_like(valid)
        if entry_outcome_long_targets is not None and entry_outcome_short_targets is not None:
            long_good = entry_outcome_long_targets == 2
            short_good = entry_outcome_short_targets == 2
            outcome_long_signal = hold_target & long_good & ~short_good
            outcome_short_signal = hold_target & short_good & ~long_good
            outcome_long = outcome_long_signal & long_candidate
            outcome_short = outcome_short_signal & short_candidate
            if bool(self.config.entry_side_dense_outcome_enabled):
                dense_outcome_long = outcome_long_signal & ~outcome_long
                dense_outcome_short = outcome_short_signal & ~outcome_short

        outcome_gate_signal = (
            (outcome_short | outcome_long)
            if bool(self.config.entry_gate_outcome_signal_enabled)
            else torch.zeros_like(valid)
        )
        gate_positive = action_target | outcome_gate_signal
        gate_logits = RecurrentPPOTrainer._entry_gate_logits(logits)
        gate_targets = gate_positive.to(dtype=torch.long)
        gate_losses = RecurrentPPOTrainer._mask_aware_cross_entropy(
            gate_logits.reshape(-1, 2),
            gate_targets.reshape(-1),
            reduction="none",
            label_smoothing=float(np.clip(self.config.entry_operational_label_smoothing, 0.0, 0.99)),
        ).reshape_as(targets)
        gate_weights = torch.full_like(gate_losses, float(self.config.entry_gate_dead_hold_weight))
        gate_weights = torch.where(
            hold_target & candidate & ~outcome_gate_signal,
            torch.full_like(gate_weights, float(self.config.entry_gate_candidate_hold_weight)),
            gate_weights,
        )
        gate_weights = torch.where(
            outcome_gate_signal,
            torch.full_like(gate_weights, float(self.config.entry_gate_outcome_weight)),
            gate_weights,
        )
        gate_weights = torch.where(
            action_target,
            torch.full_like(gate_weights, float(self.config.entry_gate_action_weight)),
            gate_weights,
        )
        teacher_sample_weight_mean = logits.sum() * 0.0
        teacher_reweighted_rate = logits.sum() * 0.0
        teacher_weights = torch.ones_like(gate_weights)
        if entry_teacher_sample_weights is not None:
            teacher_weights = torch.clamp(
                entry_teacher_sample_weights.to(
                    device=logits.device,
                    dtype=gate_weights.dtype,
                ),
                min=1.0,
            )
            if bool(action_target.any().item()):
                selected_teacher_weights = teacher_weights[action_target]
                teacher_sample_weight_mean = selected_teacher_weights.mean()
                teacher_reweighted_rate = (
                    selected_teacher_weights > 1.000001
                ).to(dtype=logits.dtype).mean()
            gate_weights = torch.where(
                action_target,
                gate_weights * teacher_weights,
                gate_weights,
            )
        realized_gate_weight_mean = logits.sum() * 0.0
        realized_gate_reweighted_rate = logits.sum() * 0.0
        if (
            bool(self.config.entry_realized_supervision_enabled)
            and entry_realized_supervision_weights is not None
        ):
            realized_weights = entry_realized_supervision_weights.to(device=logits.device, dtype=gate_weights.dtype)
            realized_weights = torch.clamp(realized_weights, 0.0, 1.0)
            positive_gate_supervision = valid & gate_positive
            if bool(positive_gate_supervision.any().item()):
                gate_weights = torch.where(
                    positive_gate_supervision,
                    gate_weights * realized_weights,
                    gate_weights,
                )
                selected_weights = realized_weights[positive_gate_supervision]
                realized_gate_weight_mean = selected_weights.mean()
                realized_gate_reweighted_rate = (selected_weights < 0.999).to(dtype=logits.dtype).mean()
        dead_hold = valid & hold_target & ~candidate
        informative_gate = valid & (action_target | candidate | outcome_gate_signal)
        gate_weights = RecurrentPPOTrainer._cap_weight_mass(
            gate_weights,
            capped_mask=dead_hold,
            reference_mask=informative_gate,
            max_ratio=float(self.config.entry_gate_dead_hold_mass_cap),
        )
        gate_loss = RecurrentPPOTrainer._weighted_loss_mean(gate_losses, gate_weights, valid)

        side_valid = (
            action_target
            | single_short_candidate
            | single_long_candidate
            | outcome_short
            | outcome_long
            | dense_outcome_short
            | dense_outcome_long
        )
        if not bool(side_valid.any().item()):
            side_loss = logits.sum() * 0.0
        else:
            side_targets = torch.zeros_like(safe_targets)
            side_targets = torch.where(
                action_long | single_long_candidate | outcome_long | dense_outcome_long,
                torch.ones_like(side_targets),
                side_targets,
            )
            side_losses = RecurrentPPOTrainer._mask_aware_cross_entropy(
                side_logits.reshape(-1, 2),
                side_targets.reshape(-1),
                reduction="none",
                label_smoothing=float(np.clip(self.config.entry_side_label_smoothing, 0.0, 0.99)),
            ).reshape_as(targets)
            side_weights = torch.zeros_like(side_losses)
            side_weights = torch.where(
                dense_outcome_short | dense_outcome_long,
                torch.full_like(side_weights, float(self.config.entry_side_dense_outcome_weight)),
                side_weights,
            )
            side_weights = torch.where(
                single_short_candidate | single_long_candidate,
                torch.full_like(side_weights, float(self.config.entry_side_single_candidate_weight)),
                side_weights,
            )
            side_weights = torch.where(
                outcome_short | outcome_long,
                torch.full_like(side_weights, float(self.config.entry_side_outcome_weight)),
                side_weights,
            )
            side_weights = torch.where(
                action_target,
                torch.full_like(side_weights, float(self.config.entry_side_action_weight)),
                side_weights,
            )
            side_weights = torch.where(
                action_target,
                side_weights * teacher_weights,
                side_weights,
            )
            side_loss = RecurrentPPOTrainer._weighted_loss_mean(side_losses, side_weights, side_valid)

        total = gate_loss + float(self.config.entry_side_loss_weight) * side_loss
        return {
            "total": total,
            "gate": gate_loss,
            "side": side_loss,
            "action_target_rate": action_target.to(dtype=logits.dtype).mean(),
            "candidate_rate": candidate.to(dtype=logits.dtype).mean(),
            "side_supervision_rate": side_valid.to(dtype=logits.dtype).mean(),
            "dense_outcome_side_rate": (dense_outcome_short | dense_outcome_long).to(dtype=logits.dtype).mean(),
            "outcome_gate_signal_rate": outcome_gate_signal.to(dtype=logits.dtype).mean(),
            "realized_gate_weight_mean": realized_gate_weight_mean,
            "realized_gate_reweighted_rate": realized_gate_reweighted_rate,
            "teacher_sample_weight_mean": teacher_sample_weight_mean,
            "teacher_reweighted_rate": teacher_reweighted_rate,
        }

    def _entry_operational_loss(self, logits: Tensor, targets: Tensor, entry_mask: Tensor) -> Tensor:
        return RecurrentPPOTrainer._entry_operational_loss_components(self, logits, targets, entry_mask)["total"]

    def _entry_operational_legacy_loss(self, logits: Tensor, targets: Tensor, entry_mask: Tensor) -> Tensor:
        valid = targets >= 0
        if not torch.any(valid):
            return logits.sum() * 0.0
        safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
        ce = RecurrentPPOTrainer._mask_aware_cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            safe_targets.reshape(-1),
            reduction="none",
            label_smoothing=float(np.clip(self.config.entry_operational_label_smoothing, 0.0, 0.99)),
        ).reshape_as(targets)
        probs = torch.softmax(logits, dim=-1)
        # Gamma below 1 has a singular derivative at pt=1. Masks can make the
        # target probability exactly 1, so clamp both sides before focal power.
        target_probs = probs.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1).clamp(1e-6, 1.0 - 1e-6)
        gamma = max(float(self.config.entry_operational_focal_gamma), 0.0)
        focal = (1.0 - target_probs).pow(gamma) if gamma > 0.0 else torch.ones_like(target_probs)

        candidate = entry_mask[..., 0] | entry_mask[..., 2]
        hold_target = safe_targets == 1
        action_target = (safe_targets != 1) & valid
        weights = torch.full_like(ce, float(self.config.entry_operational_hold_weight))
        weights = torch.where(
            hold_target & candidate,
            torch.full_like(weights, float(self.config.entry_operational_candidate_hold_weight)),
            weights,
        )
        weights = torch.where(
            action_target,
            torch.full_like(weights, float(self.config.entry_operational_action_weight)),
            weights,
        )
        if bool(self.config.event_weighted_supervision_enabled):
            passive_hold = valid & hold_target & ~candidate
            informative = valid & (action_target | (hold_target & candidate))
            weights = RecurrentPPOTrainer._cap_weight_mass(
                weights,
                capped_mask=passive_hold,
                reference_mask=informative,
                max_ratio=float(self.config.entry_operational_passive_hold_mass_cap),
            )
        weighted = ce * focal * weights
        return weighted[valid].sum() / weights[valid].sum().clamp_min(1.0)

    def _management_operational_loss(
        self,
        logits: Tensor,
        targets: Tensor,
        management_mask: Tensor | None = None,
    ) -> Tensor:
        valid = targets >= 0
        if not torch.any(valid):
            return logits.sum() * 0.0
        safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
        ce = RecurrentPPOTrainer._mask_aware_cross_entropy(
            logits,
            safe_targets,
            reduction="none",
            label_smoothing=float(np.clip(self.config.management_operational_label_smoothing, 0.0, 0.99)),
        )
        probs = torch.softmax(logits, dim=-1)
        pt = probs.gather(1, safe_targets.unsqueeze(1)).squeeze(1).clamp_min(1e-6)
        gamma = float(self.config.management_operational_focal_gamma)
        focal = torch.pow(1.0 - pt, gamma) if gamma > 0.0 else torch.ones_like(ce)
        close_target = valid & (safe_targets != 0)
        if management_mask is not None:
            close_available = management_mask[..., 1:].any(dim=-1)
        else:
            close_available = torch.ones_like(valid, dtype=torch.bool)
        hold_target = valid & (safe_targets == 0)
        in_position_hold = hold_target & close_available
        passive_hold = hold_target & ~close_available
        sample_weights = torch.full_like(ce, float(self.config.management_operational_no_position_hold_weight))
        sample_weights = torch.where(
            in_position_hold,
            torch.full_like(sample_weights, float(self.config.management_operational_in_position_hold_weight)),
            sample_weights,
        )
        sample_weights = torch.where(
            close_target,
            torch.full_like(sample_weights, float(self.config.management_operational_close_weight)),
            sample_weights,
        )
        if bool(self.config.event_weighted_supervision_enabled):
            sample_weights = RecurrentPPOTrainer._cap_weight_mass(
                sample_weights,
                capped_mask=passive_hold,
                reference_mask=close_target | in_position_hold,
                max_ratio=float(self.config.management_operational_passive_hold_mass_cap),
            )
        return RecurrentPPOTrainer._weighted_loss_mean(ce * focal, sample_weights, valid)

    def _oracle_warmup_ratio(self) -> float:
        warmup = int(self.config.oracle_warmup_steps)
        if warmup <= 0:
            return 1.0
        return float(min(max(self.state.global_step, 0) / float(warmup), 1.0))

    def _entry_outcome_warmup_ratio(self) -> float:
        warmup = int(self.config.entry_outcome_warmup_steps)
        if warmup <= 0:
            return 1.0
        return float(min(max(self.state.global_step, 0) / float(warmup), 1.0))

    def _sync_aux_feature_scales(self) -> tuple[float, float]:
        """Keep collect and update paths on the same oracle/outcome warmup."""
        oracle_ratio = self._oracle_warmup_ratio()
        entry_outcome_ratio = self._entry_outcome_warmup_ratio()
        self.policy.oracle_feature_scale.fill_(float(oracle_ratio))
        self.policy.entry_outcome_feature_scale.fill_(float(entry_outcome_ratio))
        return float(oracle_ratio), float(entry_outcome_ratio)

    def _scheduled_value(
        self,
        start_value: float,
        end_value: float,
        *,
        start_step: int,
        end_step: int,
        mid_step: int = -1,
        mid_value: float | None = None,
    ) -> float:
        if not bool(self.config.aux_loss_schedule_enabled):
            return float(start_value)
        current_step = int(max(getattr(self.state, "global_step", 0), 0))
        start_step = int(max(start_step, 0))
        end_step = int(max(end_step, start_step))
        mid_step = int(mid_step)
        if (
            mid_value is not None
            and start_step < mid_step < end_step
        ):
            if current_step <= mid_step:
                progress = (current_step - start_step) / float(mid_step - start_step)
                progress = float(np.clip(progress, 0.0, 1.0))
                return float(start_value + progress * (float(mid_value) - start_value))
            progress = (current_step - mid_step) / float(end_step - mid_step)
            progress = float(np.clip(progress, 0.0, 1.0))
            return float(float(mid_value) + progress * (end_value - float(mid_value)))
        if end_step <= start_step:
            return float(end_value) if current_step >= end_step else float(start_value)
        progress = (current_step - start_step) / float(end_step - start_step)
        progress = float(np.clip(progress, 0.0, 1.0))
        return float(start_value + progress * (end_value - start_value))

    @staticmethod
    def _masked_mean(values: Tensor, mask: Tensor) -> Tensor:
        """Average values over a boolean mask without leaking gradients elsewhere."""
        mask = mask.to(device=values.device, dtype=torch.bool)
        if mask.shape != values.shape:
            mask = mask.reshape(values.shape)
        weights = mask.to(dtype=values.dtype)
        denominator = weights.sum()
        if not bool(mask.any().item()):
            return values.sum() * 0.0
        return (values * weights).sum() / denominator

    @staticmethod
    def _ppo_decision_mask(
        action_masks: Mapping[str, Tensor],
        action_names: tuple[str, ...],
    ) -> Tensor:
        """Mark steps where at least one PPO head has an actual legal choice."""
        decision_mask: Tensor | None = None
        for name in action_names:
            mask_name = (
                "entry_operational_final"
                if name == "entry_operational" and "entry_operational_final" in action_masks
                else name
            )
            if mask_name not in action_masks:
                raise KeyError(f"Missing action mask for PPO head {name!r}: expected {mask_name!r}.")
            head_mask = action_masks[mask_name].to(dtype=torch.bool)
            head_choice = head_mask.sum(dim=-1) > 1
            decision_mask = head_choice if decision_mask is None else (decision_mask | head_choice)
        if decision_mask is None:
            raise ValueError("At least one PPO action head is required to build a decision mask.")
        return decision_mask

    @classmethod
    def _normalize_policy_advantages(
        cls,
        advantages: Tensor,
        decision_mask: Tensor,
    ) -> Tensor:
        """Normalize against actionable decisions rather than forced-action timesteps."""
        decision_mask = decision_mask.to(device=advantages.device, dtype=torch.bool)
        if decision_mask.shape != advantages.shape:
            decision_mask = decision_mask.reshape(advantages.shape)
        if not bool(decision_mask.any().item()):
            return advantages * 0.0
        selected = advantages[decision_mask]
        mean = selected.mean()
        std = selected.std(unbiased=False)
        return (advantages - mean) / (std + 1e-8)

    @classmethod
    def _ppo_distribution_shift_metrics(
        cls,
        log_ratio: Tensor,
        ratio: Tensor,
        decision_mask: Tensor,
        *,
        clip_range: float,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return active/all-step KL and clipping metrics using PPO's stable KL estimate."""
        approx_kl_per_step = (ratio - 1.0) - log_ratio
        clipped_per_step = ((ratio - 1.0).abs() > float(clip_range)).to(dtype=ratio.dtype)
        return (
            cls._masked_mean(approx_kl_per_step, decision_mask),
            cls._masked_mean(clipped_per_step, decision_mask),
            approx_kl_per_step.mean(),
            clipped_per_step.mean(),
        )

    @staticmethod
    def _choice_conditioned_entropy(
        entropy_per_step: Tensor,
        action_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Average entropy only where the policy has more than one legal action."""
        choice_mask = action_mask.to(dtype=torch.bool).sum(dim=-1) > 1
        if choice_mask.shape != entropy_per_step.shape:
            choice_mask = choice_mask.reshape(entropy_per_step.shape)
        choice_rate = choice_mask.to(dtype=entropy_per_step.dtype).mean()
        if not bool(choice_mask.any().item()):
            return entropy_per_step.sum() * 0.0, choice_rate
        return entropy_per_step[choice_mask].mean(), choice_rate

    def _entry_supervision_gate_status(self, scheduled_coef: float) -> dict[str, float]:
        enabled = bool(self.config.entry_supervision_competence_gate_enabled)
        initialized = bool(getattr(self.state, "entry_competence_ema_initialized", False))
        action_rate = float(getattr(self.state, "entry_candidate_action_rate_ema", 0.0))
        advantage_margin = float(getattr(self.state, "entry_advantage_margin_ema", 0.0))
        zero_streak = int(getattr(self.state, "entry_zero_rollout_streak", 0))
        rescue_released = bool(
            getattr(self.state, "entry_supervision_rescue_released", False)
        )
        rescue_end_steps = int(self.config.entry_supervision_rescue_end_steps)
        rescue_expired = bool(
            rescue_end_steps >= 0
            and int(self.state.global_step) >= rescue_end_steps
        )
        rescue_available = bool(
            enabled and not rescue_released and not rescue_expired
        )
        zero_streak_ok = zero_streak < max(
            int(self.config.entry_supervision_max_zero_rollouts),
            1,
        )
        competent = (
            initialized
            and action_rate >= float(self.config.entry_supervision_min_candidate_action_rate)
            and advantage_margin >= float(self.config.entry_supervision_min_advantage_margin)
            and zero_streak_ok
        )
        rescue_floor = max(
            float(self.config.entry_operational_coef)
            * float(np.clip(self.config.entry_supervision_rescue_coef_ratio, 0.0, 1.0)),
            0.0,
        )
        configured_max_ratio = float(self.config.entry_supervision_rescue_max_coef_ratio)
        max_ratio = (
            float(np.clip(configured_max_ratio, 0.0, 1.0))
            if configured_max_ratio >= 0.0
            else float(np.clip(self.config.entry_supervision_rescue_coef_ratio, 0.0, 1.0))
        )
        rescue_ceiling = max(
            float(self.config.entry_operational_coef) * max(max_ratio, 0.0),
            rescue_floor,
        )
        target_action_rate = max(
            float(self.config.entry_supervision_min_candidate_action_rate),
            0.0,
        )
        if not initialized:
            action_rate_deficit = 1.0
        elif target_action_rate > 1e-12:
            action_rate_deficit = float(
                np.clip((target_action_rate - action_rate) / target_action_rate, 0.0, 1.0)
            )
        else:
            action_rate_deficit = 0.0
        if not zero_streak_ok:
            action_rate_deficit = 1.0
        rescue_coef = rescue_floor + action_rate_deficit * (rescue_ceiling - rescue_floor)
        after_decay_start = int(self.state.global_step) >= int(
            self.config.entry_supervision_decay_start_steps
        )
        effective_coef = float(scheduled_coef)
        if rescue_available and after_decay_start and not competent:
            effective_coef = max(effective_coef, rescue_coef)
        gate_active = float(effective_coef > float(scheduled_coef) + 1e-12)
        return {
            "effective_coef": effective_coef,
            "gate_active": gate_active,
            "competent": float(competent),
            "candidate_action_rate_ema": action_rate,
            "advantage_margin_ema": advantage_margin,
            "zero_rollout_streak": float(zero_streak),
            "rescue_floor": rescue_floor,
            "rescue_ceiling": rescue_ceiling,
            "rescue_deficit_ratio": action_rate_deficit,
            "rescue_coef": rescue_coef,
            "rescue_applied_coef": rescue_coef if gate_active else 0.0,
            "rescue_available": float(rescue_available),
            "rescue_released": float(rescue_released),
            "rescue_expired": float(rescue_expired),
            "competent_streak": float(
                getattr(
                    self.state,
                    "entry_supervision_competent_streak",
                    0,
                )
            ),
        }

    def _update_entry_supervision_competence(
        self,
        metrics: Mapping[str, Any],
        *,
        rollout_steps: int,
    ) -> dict[str, Any]:
        candidate_rate = max(float(metrics.get("entry_split_candidate_rate", 0.0)), 0.0)
        candidate_steps = candidate_rate * max(int(rollout_steps), 0)
        entries_opened = max(float(metrics.get("rollout_entries_opened", 0.0)), 0.0)
        candidate_action_rate = (
            float(np.clip(entries_opened / candidate_steps, 0.0, 1.0))
            if candidate_steps >= 1.0
            else 0.0
        )
        entry_count = max(float(metrics.get("entry_event_count", 0.0)), 0.0)
        if entry_count > 0.0:
            advantage_margin = float(metrics.get("entry_event_advantage_mean", 0.0)) - float(
                metrics.get("entry_hold_advantage_mean", 0.0)
            )
        else:
            advantage_margin = min(
                float(self.config.entry_supervision_min_advantage_margin) - 1e-8,
                -1e-8,
            )

        decay = float(np.clip(self.config.entry_supervision_competence_ema_decay, 0.0, 0.9999))
        initialized = bool(getattr(self.state, "entry_competence_ema_initialized", False))
        if initialized:
            action_ema = decay * float(self.state.entry_candidate_action_rate_ema) + (
                1.0 - decay
            ) * candidate_action_rate
            advantage_ema = decay * float(self.state.entry_advantage_margin_ema) + (
                1.0 - decay
            ) * advantage_margin
        else:
            action_ema = candidate_action_rate
            advantage_ema = advantage_margin
        self.state.entry_candidate_action_rate_ema = float(action_ema)
        self.state.entry_advantage_margin_ema = float(advantage_ema)
        self.state.entry_competence_ema_initialized = True
        if candidate_steps >= 1.0 and entries_opened <= 0.0:
            self.state.entry_zero_rollout_streak = int(self.state.entry_zero_rollout_streak) + 1
        else:
            self.state.entry_zero_rollout_streak = 0

        scheduled_coef = self._scheduled_value(
            float(self.config.entry_operational_coef),
            float(self.config.entry_operational_coef_final),
            start_step=int(self.config.entry_supervision_decay_start_steps),
            end_step=int(self.config.entry_supervision_decay_end_steps),
            mid_step=int(self.config.entry_supervision_decay_mid_steps),
            mid_value=(
                float(self.config.entry_operational_coef_mid)
                if float(self.config.entry_operational_coef_mid) >= 0.0
                else None
            ),
        )
        rescue_enabled = bool(
            self.config.entry_supervision_competence_gate_enabled
        )
        rescue_released = bool(
            getattr(self.state, "entry_supervision_rescue_released", False)
        )
        rescue_end_steps = int(self.config.entry_supervision_rescue_end_steps)
        if (
            rescue_enabled
            and not rescue_released
            and rescue_end_steps >= 0
            and int(self.state.global_step) >= rescue_end_steps
        ):
            self.state.entry_supervision_rescue_released = True
            self.state.entry_supervision_rescue_release_step = int(
                self.state.global_step
            )
            self.state.entry_supervision_rescue_release_reason = (
                "hard_end_step"
            )
            rescue_released = True

        release_probe = self._entry_supervision_gate_status(scheduled_coef)
        release_patience = max(
            int(self.config.entry_supervision_release_patience_updates),
            0,
        )
        if rescue_enabled and not rescue_released and release_patience > 0:
            if bool(release_probe["competent"]):
                self.state.entry_supervision_competent_streak = (
                    int(self.state.entry_supervision_competent_streak) + 1
                )
            else:
                self.state.entry_supervision_competent_streak = 0
            if (
                int(self.state.entry_supervision_competent_streak)
                >= release_patience
            ):
                self.state.entry_supervision_rescue_released = True
                self.state.entry_supervision_rescue_release_step = int(
                    self.state.global_step
                )
                self.state.entry_supervision_rescue_release_reason = (
                    "competence_hysteresis"
                )
        elif not rescue_enabled:
            self.state.entry_supervision_competent_streak = 0

        next_status = self._entry_supervision_gate_status(scheduled_coef)
        return {
            "entry_candidate_action_rate": candidate_action_rate,
            "entry_advantage_margin": advantage_margin,
            "entry_candidate_action_rate_ema": float(action_ema),
            "entry_advantage_margin_ema": float(advantage_ema),
            "entry_zero_rollout_streak": float(self.state.entry_zero_rollout_streak),
            "entry_supervision_competent": float(next_status["competent"]),
            "entry_supervision_competence_gate_active_next": float(next_status["gate_active"]),
            "entry_supervision_competent_streak": float(
                self.state.entry_supervision_competent_streak
            ),
            "entry_supervision_rescue_available": float(
                next_status["rescue_available"]
            ),
            "entry_supervision_rescue_released": float(
                self.state.entry_supervision_rescue_released
            ),
            "entry_supervision_rescue_release_step": float(
                self.state.entry_supervision_rescue_release_step
            ),
            "entry_supervision_rescue_release_reason": str(
                self.state.entry_supervision_rescue_release_reason
            ),
        }

    def _effective_auxiliary_coefficients(self) -> dict[str, float]:
        entry_op_scheduled = self._scheduled_value(
            float(self.config.entry_operational_coef),
            float(self.config.entry_operational_coef_final),
            start_step=int(self.config.entry_supervision_decay_start_steps),
            end_step=int(self.config.entry_supervision_decay_end_steps),
            mid_step=int(self.config.entry_supervision_decay_mid_steps),
            mid_value=(
                float(self.config.entry_operational_coef_mid)
                if float(self.config.entry_operational_coef_mid) >= 0.0
                else None
            ),
        )
        entry_gate_status = self._entry_supervision_gate_status(entry_op_scheduled)
        entry_op = float(entry_gate_status["effective_coef"])
        entry_sem = self._scheduled_value(
            float(self.config.entry_semantic_coef),
            float(self.config.entry_semantic_coef_final),
            start_step=int(self.config.entry_supervision_decay_start_steps),
            end_step=int(self.config.entry_supervision_decay_end_steps),
        )
        management_op = self._scheduled_value(
            float(self.config.management_operational_coef),
            float(self.config.management_operational_coef_final),
            start_step=int(self.config.management_supervision_decay_start_steps),
            end_step=int(self.config.management_supervision_decay_end_steps),
            mid_step=int(self.config.management_supervision_decay_mid_steps),
            mid_value=(
                float(self.config.management_operational_coef_mid)
                if float(self.config.management_operational_coef_mid) >= 0.0
                else None
            ),
        )
        management_sem = self._scheduled_value(
            float(self.config.management_semantic_coef),
            float(self.config.management_semantic_coef_final),
            start_step=int(self.config.management_supervision_decay_start_steps),
            end_step=int(self.config.management_supervision_decay_end_steps),
        )
        entry_outcome_base = self._scheduled_value(
            float(self.config.entry_outcome_coef),
            float(self.config.entry_outcome_coef_final),
            start_step=int(self.config.entry_outcome_growth_start_steps),
            end_step=int(self.config.entry_outcome_growth_end_steps),
        )
        entry_outcome = (
            entry_outcome_base * float(self._entry_outcome_warmup_ratio())
            if bool(self.config.entry_outcome_enabled)
            else 0.0
        )
        late_continuation_base = self._scheduled_value(
            float(self.config.late_continuation_coef),
            float(self.config.late_continuation_coef_final),
            start_step=int(self.config.late_continuation_growth_start_steps),
            end_step=int(self.config.late_continuation_growth_end_steps),
        )
        late_continuation = (
            late_continuation_base
            if bool(self.config.late_continuation_aux_enabled)
            and self.config.actor_sequence_core == "gru_retnet_concat"
            else 0.0
        )
        return {
            "entry_operational": entry_op,
            "entry_operational_scheduled": entry_op_scheduled,
            "entry_supervision_competence_gate_active": entry_gate_status["gate_active"],
            "entry_supervision_rescue_base_coef": entry_gate_status["rescue_floor"],
            "entry_supervision_rescue_max_coef": entry_gate_status["rescue_ceiling"],
            "entry_supervision_rescue_deficit_ratio": entry_gate_status["rescue_deficit_ratio"],
            "entry_supervision_rescue_applied_coef": entry_gate_status["rescue_applied_coef"],
            "entry_supervision_rescue_available": entry_gate_status["rescue_available"],
            "entry_supervision_rescue_released": entry_gate_status["rescue_released"],
            "entry_supervision_competent_streak": entry_gate_status["competent_streak"],
            "entry_semantic": entry_sem,
            "management_operational": management_op,
            "management_semantic": management_sem,
            "entry_outcome": entry_outcome,
            "entry_outcome_base": entry_outcome_base,
            "late_continuation": late_continuation,
            "late_continuation_base": late_continuation_base,
        }

    def _sequence_gate_balance_coef(self) -> float:
        return self._scheduled_value(
            float(self.config.sequence_gate_balance_coef),
            float(self.config.sequence_gate_balance_coef_final),
            start_step=int(self.config.sequence_gate_balance_decay_start_steps),
            end_step=int(self.config.sequence_gate_balance_decay_end_steps),
        )

    def _sequence_gate_balance_loss(self, output: Any) -> dict[str, Tensor]:
        raw_weights = getattr(output, "sequence_gate_raw_weights", None)
        effective_weights = getattr(output, "sequence_gate_effective_weights", None)
        if raw_weights is None or raw_weights.shape[-1] != 2:
            zero = output.value.sum() * 0.0
            return {
                "loss": zero,
                "entropy_loss": zero,
                "retnet_floor_loss": zero,
                "raw_entropy": zero,
                "raw_gru": zero,
                "raw_retnet": zero,
                "effective_gru": zero,
                "effective_retnet": zero,
            }

        flat_raw = raw_weights.reshape(-1, 2).clamp_min(1e-8)
        flat_raw = flat_raw / flat_raw.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        raw_entropy_per_step = -(flat_raw * torch.log(flat_raw)).sum(dim=-1)
        raw_entropy = raw_entropy_per_step.mean()
        raw_mean = flat_raw.mean(dim=0)

        if effective_weights is not None and effective_weights.shape[-1] == 2:
            flat_effective = effective_weights.reshape(-1, 2).clamp_min(1e-8)
            flat_effective = flat_effective / flat_effective.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            effective_mean = flat_effective.mean(dim=0)
        else:
            effective_mean = raw_mean

        entropy_loss = torch.relu(
            torch.as_tensor(
                float(self.config.sequence_gate_min_entropy),
                device=raw_entropy.device,
                dtype=raw_entropy.dtype,
            )
            - raw_entropy
        ).pow(2)
        retnet_floor_loss = torch.relu(
            torch.as_tensor(
                float(self.config.sequence_gate_min_retnet_weight),
                device=raw_mean.device,
                dtype=raw_mean.dtype,
            )
            - raw_mean[1]
        ).pow(2)
        return {
            "loss": entropy_loss + retnet_floor_loss,
            "entropy_loss": entropy_loss,
            "retnet_floor_loss": retnet_floor_loss,
            "raw_entropy": raw_entropy,
            "raw_gru": raw_mean[0],
            "raw_retnet": raw_mean[1],
            "effective_gru": effective_mean[0],
            "effective_retnet": effective_mean[1],
        }

    def _oracle_horizon_weight_vector(self) -> dict[str, float]:
        raw = {
            "fast": float(self.config.oracle_horizon_weight_fast),
            "mid": float(self.config.oracle_horizon_weight_mid),
            "slow": float(self.config.oracle_horizon_weight_slow),
        }
        total = sum(raw.values())
        if total <= 0.0:
            return {name: 1.0 / len(raw) for name in raw}
        return {name: value / total for name, value in raw.items()}

    def _oracle_target_field(self, horizon_name: str) -> str:
        return f"oracle_target_{horizon_name}"

    def _build_oracle_side_targets_by_horizon(self) -> dict[str, np.ndarray]:
        """Build Run63 independent [short_edge, long_edge] oracle targets.

        The bundle keeps the legacy 3-class oracle fields for compatibility.
        Run63 trains the two side logits from independent MFE/MAE conditions so
        short and long edge are no longer forced to compete through a softmax-
        style no-edge class.
        """
        fallback = {
            name: RecurrentPPOTrainer._oracle_side_targets_np(
                np.asarray(self.env.bundle[f"oracle_target_{name}"], dtype=np.int64)
            )
            for name in ORACLE_HORIZON_NAMES
        }
        if not bool(self.config.oracle_independent_side_targets_enabled):
            return fallback

        notes = self.env.metadata.get("notes", {}) if isinstance(self.env.metadata, Mapping) else {}
        horizons = notes.get("oracle_target_horizons") if isinstance(notes, Mapping) else {}
        thresholds = notes.get("oracle_edge_thresholds") if isinstance(notes, Mapping) else {}
        economics = notes.get("oracle_target_economics") if isinstance(notes, Mapping) else {}
        try:
            stop_points = float(economics.get("stop_points", self.env_config.stop_points))
            target_points = float(economics.get("target_points", self.env_config.target_points))
            adverse_weight = float(economics.get("adverse_weight", 0.70))
        except AttributeError:
            stop_points = float(self.env_config.stop_points)
            target_points = float(self.env_config.target_points)
            adverse_weight = 0.70

        high = np.asarray(self.env.bundle["high"], dtype=np.float32)
        low = np.asarray(self.env.bundle["low"], dtype=np.float32)
        close = np.asarray(self.env.bundle["close"], dtype=np.float32)
        valid = np.asarray(self.env.bundle["valid_mask"], dtype=bool)
        n = int(close.shape[0])
        out: dict[str, np.ndarray] = {}
        for name in ORACLE_HORIZON_NAMES:
            horizon_payload = horizons.get(name, {}) if isinstance(horizons, Mapping) else {}
            threshold_payload = thresholds.get(name, {}) if isinstance(thresholds, Mapping) else {}
            horizon = int(horizon_payload.get("bars", {"fast": 15, "mid": 60, "slow": 240}[name]))
            mfe_to_target = float(
                threshold_payload.get("mfe_to_target", {"fast": 0.10, "mid": 0.22, "slow": 0.35}[name])
            )
            max_mae_to_stop = float(
                threshold_payload.get("max_mae_to_stop", {"fast": 0.90, "mid": 0.92, "slow": 0.95}[name])
            )
            min_edge_score = float(
                threshold_payload.get("min_edge_score", {"fast": -0.05, "mid": -0.03, "slow": 0.00}[name])
            )
            excursions = build_future_excursions(
                high,
                low,
                close,
                float(self.env_config.point_size),
                horizon,
            )
            long_mfe = np.asarray(excursions["long_up"], dtype=np.float32) / max(target_points, 1e-6)
            long_mae = np.asarray(excursions["long_down"], dtype=np.float32) / max(stop_points, 1e-6)
            short_mfe = np.asarray(excursions["short_up"], dtype=np.float32) / max(target_points, 1e-6)
            short_mae = np.asarray(excursions["short_down"], dtype=np.float32) / max(stop_points, 1e-6)
            long_score = long_mfe - adverse_weight * long_mae
            short_score = short_mfe - adverse_weight * short_mae
            long_edge = (
                (long_mfe >= mfe_to_target)
                & (long_mae <= max_mae_to_stop)
                & (long_score >= min_edge_score)
            )
            short_edge = (
                (short_mfe >= mfe_to_target)
                & (short_mae <= max_mae_to_stop)
                & (short_score >= min_edge_score)
            )
            side_targets = np.stack((short_edge, long_edge), axis=-1).astype(np.float32)
            invalid_tail = np.arange(n) >= max(n - horizon, 0)
            side_targets[~valid | invalid_tail] = 0.0
            out[name] = side_targets
        return out

    def _compute_oracle_class_weights(self) -> dict[str, Tensor]:
        valid = np.asarray(self.env.bundle["valid_mask"], dtype=bool)
        mask = np.zeros(len(valid), dtype=bool)
        mask[self.env.split_start : self.env.split_end] = True
        mask &= valid
        weights: dict[str, Tensor] = {}
        for horizon_name in ORACLE_HORIZON_NAMES:
            if not np.any(mask):
                pos_counts = np.ones(2, dtype=np.float64)
                neg_counts = np.ones(2, dtype=np.float64)
            else:
                side_targets = np.asarray(self.oracle_side_targets_by_horizon[horizon_name][mask], dtype=np.float32)
                pos_counts = np.maximum(side_targets.sum(axis=0).astype(np.float64), 1.0)
                neg_counts = np.maximum((1.0 - side_targets).sum(axis=0).astype(np.float64), 1.0)
            pos_weight = np.power(neg_counts / pos_counts, float(self.config.oracle_class_weight_power))
            pos_weight = np.clip(
                pos_weight,
                float(self.config.oracle_class_weight_min),
                float(self.config.oracle_class_weight_max),
            )
            weights[horizon_name] = torch.as_tensor(pos_weight, dtype=torch.float32, device=self.device)
        return weights

    @staticmethod
    def _oracle_side_targets_np(targets: np.ndarray) -> np.ndarray:
        """Map legacy oracle classes [short_edge, no_edge, long_edge] to
        independent side labels [short_edge, long_edge]."""
        targets = np.asarray(targets, dtype=np.int64)
        return np.stack((targets == 0, targets == 2), axis=-1).astype(np.float32)

    @staticmethod
    def _oracle_side_targets_tensor(targets: Tensor, *, dtype: torch.dtype) -> Tensor:
        return torch.stack((targets == 0, targets == 2), dim=-1).to(dtype=dtype)

    def _compute_entry_outcome_class_weights(self) -> dict[str, Tensor]:
        valid = np.asarray(self.env.valid_mask, dtype=bool)
        mask = np.zeros(len(valid), dtype=bool)
        mask[self.env.split_start : self.env.split_end] = True
        mask &= valid
        weights: dict[str, Tensor] = {}
        for side_name, targets in (
            ("long", np.asarray(self.env.entry_outcome_long, dtype=np.int64)),
            ("short", np.asarray(self.env.entry_outcome_short, dtype=np.int64)),
        ):
            if not np.any(mask):
                counts = np.ones(len(ENTRY_OUTCOME_LABELS), dtype=np.float64)
            else:
                counts = np.bincount(targets[mask], minlength=len(ENTRY_OUTCOME_LABELS)).astype(np.float64)
                counts = np.maximum(counts, 1.0)
            inv = np.power(counts.max() / counts, float(self.config.entry_outcome_class_weight_power))
            inv /= max(float(inv.mean()), 1e-8)
            inv = np.clip(
                inv,
                float(self.config.entry_outcome_class_weight_min),
                float(self.config.entry_outcome_class_weight_max),
            )
            weights[side_name] = torch.as_tensor(inv, dtype=torch.float32, device=self.device)
        return weights

    def _build_late_continuation_targets(self) -> dict[str, np.ndarray]:
        n = int(len(self.env.valid_mask))
        disabled = not bool(self.config.late_continuation_aux_enabled)
        if disabled:
            return {
                "long": np.full(n, -1, dtype=np.int8),
                "short": np.full(n, -1, dtype=np.int8),
            }

        horizon = int(max(self.config.late_continuation_horizon_bars, 1))
        stop_points = float(self.env_config.stop_points)
        target_points = float(self.env_config.target_points)
        grace = int(max(self.config.barrier_grace_bars, 0))
        high = np.asarray(self.env.bundle["high"], dtype=np.float32)
        low = np.asarray(self.env.bundle["low"], dtype=np.float32)
        open_ = np.asarray(self.env.bundle["open"], dtype=np.float32)
        valid = np.asarray(self.env.bundle["valid_mask"], dtype=bool)
        segment = np.asarray(self.env.bundle["segment_id"], dtype=np.int32)

        first_long_tp = np.full(n, -1, dtype=np.int32)
        first_long_sl = np.full(n, -1, dtype=np.int32)
        first_short_tp = np.full(n, -1, dtype=np.int32)
        first_short_sl = np.full(n, -1, dtype=np.int32)
        max_offset = min(horizon, n - 1)
        for offset in range(1, max_offset + 1):
            if offset <= grace:
                continue
            end = n - offset
            if end <= 1:
                break
            entry_open = open_[1 : end + 1]
            future_high = high[offset:]
            future_low = low[offset:]
            valid_path = (
                valid[:end]
                & valid[1 : end + 1]
                & valid[offset:]
                & (segment[:end] == segment[offset:])
            )
            long_tp_hit = valid_path & ((future_high - entry_open) >= target_points)
            long_sl_hit = valid_path & ((entry_open - future_low) >= stop_points)
            short_tp_hit = valid_path & ((entry_open - future_low) >= target_points)
            short_sl_hit = valid_path & ((future_high - entry_open) >= stop_points)
            target_view = first_long_tp[:end]
            target_view[(target_view < 0) & long_tp_hit] = offset
            target_view = first_long_sl[:end]
            target_view[(target_view < 0) & long_sl_hit] = offset
            target_view = first_short_tp[:end]
            target_view[(target_view < 0) & short_tp_hit] = offset
            target_view = first_short_sl[:end]
            target_view[(target_view < 0) & short_sl_hit] = offset

        long_targets = np.full(n, -1, dtype=np.int8)
        short_targets = np.full(n, -1, dtype=np.int8)
        long_tp_first = (first_long_tp >= 0) & ((first_long_sl < 0) | (first_long_tp < first_long_sl))
        long_sl_first = (first_long_sl >= 0) & ((first_long_tp < 0) | (first_long_sl <= first_long_tp))
        short_tp_first = (first_short_tp >= 0) & ((first_short_sl < 0) | (first_short_tp < first_short_sl))
        short_sl_first = (first_short_sl >= 0) & ((first_short_tp < 0) | (first_short_sl <= first_short_tp))
        long_targets[long_tp_first] = 1
        long_targets[long_sl_first] = 0
        short_targets[short_tp_first] = 1
        short_targets[short_sl_first] = 0
        if bool(self.config.late_continuation_unresolved_is_negative):
            unresolved_valid = valid.copy()
            if n > 1:
                unresolved_valid[:-1] &= segment[:-1] == segment[1:]
            unresolved_valid[-1] = False
            long_targets[unresolved_valid & (long_targets < 0)] = 0
            short_targets[unresolved_valid & (short_targets < 0)] = 0
        invalid = ~valid
        if n > 1:
            invalid[:-1] |= segment[:-1] != segment[1:]
        invalid[-1] = True
        long_targets[invalid] = -1
        short_targets[invalid] = -1
        return {"long": long_targets, "short": short_targets}

    def _compute_late_continuation_pos_weight(self) -> Tensor:
        valid = np.asarray(self.env.valid_mask, dtype=bool)
        split_mask = np.zeros(len(valid), dtype=bool)
        split_mask[self.env.split_start : self.env.split_end] = True
        split_mask &= valid
        weights = []
        for side_name in ("long", "short"):
            targets = np.asarray(self.late_continuation_targets[side_name], dtype=np.int8)
            mask = split_mask & (targets >= 0)
            if not np.any(mask):
                pos = 1.0
                neg = 1.0
            else:
                pos = float(np.maximum(np.sum(targets[mask] == 1), 1))
                neg = float(np.maximum(np.sum(targets[mask] == 0), 1))
            weight = neg / pos
            weight = float(
                np.clip(
                    weight,
                    float(self.config.late_continuation_pos_weight_min),
                    float(self.config.late_continuation_pos_weight_max),
                )
            )
            weights.append(weight)
        return torch.as_tensor(weights, dtype=torch.float32, device=self.device)

    def _build_oracle_aux_start_indices(self) -> tuple[np.ndarray, dict[str, dict[int, np.ndarray]]]:
        if self.config.oracle_aux_batch_sequences <= 0:
            return np.empty(0, dtype=np.int64), {}
        seq_len = int(self.config.sequence_length)
        segment_id = np.asarray(self.env.bundle["segment_id"], dtype=np.int32)
        valid = np.asarray(self.env.bundle["valid_mask"], dtype=bool)
        upper = self.env.split_end - seq_len
        lower = int(self.env.decision_start)
        if upper < lower:
            return np.empty(0, dtype=np.int64), {
                name: {cls: np.empty(0, dtype=np.int64) for cls in range(len(self.env.metadata["labels"]["oracle"]))}
                for name in ORACLE_HORIZON_NAMES
            }

        candidate_starts = np.arange(lower, upper + 1, dtype=np.int64)
        prefix_valid = np.concatenate([[0], np.cumsum(valid.astype(np.int32))])
        window_valid = (prefix_valid[candidate_starts + seq_len] - prefix_valid[candidate_starts]) == seq_len
        same_segment = segment_id[candidate_starts] == segment_id[candidate_starts + seq_len - 1]
        starts = candidate_starts[window_valid & same_segment]
        centers = starts + seq_len // 2

        oracle_dim = len(self.env.metadata["labels"]["oracle"])
        starts_by_horizon: dict[str, dict[int, np.ndarray]] = {}
        for horizon_name in ORACLE_HORIZON_NAMES:
            if bool(self.config.oracle_independent_side_targets_enabled):
                side_targets = np.asarray(self.oracle_side_targets_by_horizon[horizon_name][centers], dtype=np.float32)
                short_edge = side_targets[:, 0] >= 0.5
                long_edge = side_targets[:, 1] >= 0.5
                center_targets = np.full(centers.shape, 1, dtype=np.int64)
                center_targets[short_edge & ~long_edge] = 0
                center_targets[long_edge & ~short_edge] = 2
            else:
                field = self._oracle_target_field(horizon_name)
                oracle_target = np.asarray(self.env.bundle[field], dtype=np.int64)
                center_targets = oracle_target[centers]
            starts_by_horizon[horizon_name] = {
                cls: starts[center_targets == cls].astype(np.int64, copy=False)
                for cls in range(oracle_dim)
            }
        return (
            starts.astype(np.int64, copy=False),
            starts_by_horizon,
        )

    def _sample_oracle_aux_starts(self, num_sequences: int) -> np.ndarray:
        balance_horizon = str(self.config.oracle_aux_balance_horizon)
        if balance_horizon == "rotate":
            balance_horizon = ORACLE_HORIZON_NAMES[self.state.update % len(ORACLE_HORIZON_NAMES)]
        if balance_horizon not in ORACLE_HORIZON_NAMES:
            balance_horizon = "mid"
        starts_by_class = self.oracle_aux_start_indices_by_horizon.get(balance_horizon, {})

        if not self.config.oracle_aux_balance_classes or not starts_by_class:
            return np.random.choice(self.oracle_aux_start_indices, size=num_sequences, replace=False)
        class_ids = [class_id for class_id, values in starts_by_class.items() if len(values) > 0]
        if not class_ids:
            return np.random.choice(self.oracle_aux_start_indices, size=num_sequences, replace=False)
        shuffled = np.random.permutation(np.asarray(class_ids, dtype=np.int64))
        per_class = num_sequences // len(shuffled)
        remainder = num_sequences % len(shuffled)
        selected: list[int] = []
        for index, class_id in enumerate(shuffled.tolist()):
            values = starts_by_class[int(class_id)]
            take = per_class + (1 if index < remainder else 0)
            if take <= 0:
                continue
            take = min(take, len(values))
            if take > 0:
                selected.extend(np.random.choice(values, size=take, replace=False).tolist())
        if len(selected) < num_sequences:
            remaining = num_sequences - len(selected)
            used = set(selected)
            pool = np.asarray([value for value in self.oracle_aux_start_indices.tolist() if int(value) not in used], dtype=np.int64)
            if len(pool) == 0:
                pool = self.oracle_aux_start_indices
            take = min(remaining, len(pool))
            selected.extend(np.random.choice(pool, size=take, replace=False).tolist())
        return np.asarray(selected[:num_sequences], dtype=np.int64)

    def _oracle_auxiliary_loss(self) -> dict[str, Tensor]:
        zero_losses = {
            name: torch.zeros((), device=self.device, dtype=torch.float32)
            for name in ORACLE_HORIZON_NAMES
        }
        if (
            not bool(self.config.oracle_heads_enabled)
            or float(self.config.oracle_coef) == 0.0
            or self.config.oracle_aux_batch_sequences <= 0
            or len(self.oracle_aux_start_indices) == 0
        ):
            return zero_losses
        seq_len = int(self.config.sequence_length)
        num_sequences = min(int(self.config.oracle_aux_batch_sequences), len(self.oracle_aux_start_indices))
        starts = self._sample_oracle_aux_starts(num_sequences)
        center_offset = seq_len // 2
        center_indices = np.asarray(starts, dtype=np.int64) + center_offset

        # Oracle encoders are independent of the actor/critic backbone, so the
        # auxiliary loss can read the oracle context directly from the bundle
        # without running the shared recurrent path.
        ctx_fast_np = self._normalize_oracle_context_array(
            "oracle_context_fast", self.env.bundle["oracle_context_fast"][center_indices]
        )
        ctx_mid_np = self._normalize_oracle_context_array(
            "oracle_context_mid", self.env.bundle["oracle_context_mid"][center_indices]
        )
        ctx_slow_np = self._normalize_oracle_context_array(
            "oracle_context_slow", self.env.bundle["oracle_context_slow"][center_indices]
        )
        ctx_fast = torch.from_numpy(np.asarray(ctx_fast_np, dtype=np.float32)).to(self.device)
        ctx_mid = torch.from_numpy(np.asarray(ctx_mid_np, dtype=np.float32)).to(self.device)
        ctx_slow = torch.from_numpy(np.asarray(ctx_slow_np, dtype=np.float32)).to(self.device)

        logits_map = {
            "fast": self.policy.oracle_fast_head(ctx_fast),
            "mid": self.policy.oracle_mid_head(ctx_mid),
            "slow": self.policy.oracle_slow_head(ctx_slow),
        }
        losses: dict[str, Tensor] = {}
        for name in ORACLE_HORIZON_NAMES:
            field = self._oracle_target_field(name)
            target_np = np.asarray(self.env.bundle[field][center_indices], dtype=np.int64)
            target_tensor = torch.from_numpy(target_np).to(self.device)
            side_target_tensor = torch.from_numpy(
                np.asarray(self.oracle_side_targets_by_horizon[name][center_indices], dtype=np.float32)
            ).to(self.device)
            losses[name] = self._oracle_loss(
                logits_map[name],
                target_tensor,
                self.oracle_class_weights[name],
                side_targets=side_target_tensor,
            )
        return losses

    def _oracle_loss(
        self,
        logits: Tensor,
        targets: Tensor,
        class_weights: Tensor,
        *,
        side_targets: Tensor | None = None,
    ) -> Tensor:
        """Center-only BCE over independent [short_edge, long_edge] logits."""
        if logits.dim() == 2:
            center_logits = logits
            center_targets = targets
            center_side_targets = side_targets
        elif logits.dim() == 3:
            seq_len = logits.shape[1]
            if seq_len == 0:
                return torch.zeros((), device=logits.device, dtype=logits.dtype)
            center = seq_len // 2
            center_logits = logits[:, center, :]
            center_targets = targets[:, center]
            center_side_targets = side_targets[:, center, :] if side_targets is not None else None
        else:
            raise ValueError(f"oracle logits must be rank-2 or rank-3, got shape {tuple(logits.shape)}")
        if center_logits.shape[-1] != 2:
            raise ValueError(
                "Run63 oracle expects independent [short_edge, long_edge] logits, "
                f"got last dim {center_logits.shape[-1]}"
            )
        if center_side_targets is None:
            center_side_targets = RecurrentPPOTrainer._oracle_side_targets_tensor(
                center_targets,
                dtype=center_logits.dtype,
            ).to(center_logits.device)
        else:
            center_side_targets = center_side_targets.to(device=center_logits.device, dtype=center_logits.dtype)
        pos_weight = class_weights.to(device=center_logits.device, dtype=center_logits.dtype)
        losses = F.binary_cross_entropy_with_logits(
            center_logits,
            center_side_targets,
            pos_weight=pos_weight,
            reduction="none",
        ).mean(dim=-1)
        no_edge = center_side_targets.sum(dim=-1) <= 0.0
        sample_weights = torch.where(
            no_edge,
            torch.full_like(losses, float(self.config.oracle_no_edge_loss_weight)),
            torch.ones_like(losses),
        )
        return (losses * sample_weights).sum() / sample_weights.sum().clamp_min(1e-8)

    def _entry_outcome_loss(
        self,
        logits: Tensor,
        targets: Tensor,
        class_weights: Tensor,
        *,
        candidate_mask: Tensor | None = None,
    ) -> Tensor:
        if logits.dim() != 3:
            raise ValueError(f"entry outcome logits must be rank-3, got shape {tuple(logits.shape)}")
        seq_len = logits.shape[1]
        if seq_len == 0:
            return torch.zeros((), device=logits.device, dtype=logits.dtype)
        if bool(getattr(self.config, "entry_outcome_full_sequence_loss_enabled", False)):
            losses = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                weight=class_weights,
                reduction="none",
            )
            if not bool(self.config.event_weighted_supervision_enabled) or candidate_mask is None:
                return losses.mean()
            flat_candidate = candidate_mask.reshape(-1).to(device=losses.device, dtype=torch.bool)
            sample_weights = torch.full_like(losses, float(self.config.entry_outcome_non_candidate_weight))
            sample_weights = torch.where(flat_candidate, torch.ones_like(sample_weights), sample_weights)
            sample_weights = RecurrentPPOTrainer._cap_weight_mass(
                sample_weights,
                capped_mask=~flat_candidate,
                reference_mask=flat_candidate,
                max_ratio=float(self.config.entry_outcome_non_candidate_mass_cap),
            )
            return (losses * sample_weights).sum() / sample_weights.sum().clamp_min(1e-8)

        # Legacy center-only mode remains available for controlled ablations.
        center = seq_len // 2
        center_logits = logits[:, center, :]
        center_targets = targets[:, center]
        losses = F.cross_entropy(center_logits, center_targets, weight=class_weights, reduction="none")
        if not bool(self.config.event_weighted_supervision_enabled) or candidate_mask is None:
            return losses.mean()
        center_candidate = candidate_mask[:, center].to(device=losses.device, dtype=torch.bool)
        sample_weights = torch.full_like(losses, float(self.config.entry_outcome_non_candidate_weight))
        sample_weights = torch.where(center_candidate, torch.ones_like(sample_weights), sample_weights)
        sample_weights = RecurrentPPOTrainer._cap_weight_mass(
            sample_weights,
            capped_mask=~center_candidate,
            reference_mask=center_candidate,
            max_ratio=float(self.config.entry_outcome_non_candidate_mass_cap),
        )
        return (losses * sample_weights).sum() / sample_weights.sum().clamp_min(1e-8)

    def _late_continuation_loss(
        self,
        logits: Tensor,
        long_targets: Tensor,
        short_targets: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if not bool(self.config.late_continuation_aux_enabled):
            zero = logits.sum() * 0.0
            return zero, zero, zero
        if logits.shape[-1] != 2:
            raise ValueError(f"late continuation logits last dim must be 2, got {tuple(logits.shape)}")
        targets = torch.stack([long_targets, short_targets], dim=-1).to(device=logits.device)
        valid = targets >= 0
        if not torch.any(valid):
            zero = logits.sum() * 0.0
            return zero, zero, zero
        target_float = targets.clamp_min(0).to(dtype=logits.dtype)
        pos_weight = self.late_continuation_pos_weight.to(device=logits.device, dtype=logits.dtype)
        losses = F.binary_cross_entropy_with_logits(
            logits,
            target_float,
            pos_weight=pos_weight,
            reduction="none",
        )
        valid_float = valid.to(dtype=logits.dtype)
        loss = (losses * valid_float).sum() / valid_float.sum().clamp_min(1.0)
        with torch.no_grad():
            preds = (torch.sigmoid(logits) >= 0.5).to(dtype=targets.dtype)
            acc = ((preds == targets) & valid).to(dtype=logits.dtype).sum() / valid_float.sum().clamp_min(1.0)
            valid_rate = valid_float.mean()
        return loss, valid_rate, acc

    def _entry_outcome_ranking_loss(
        self,
        long_logits: Tensor,
        short_logits: Tensor,
        long_targets: Tensor,
        short_targets: Tensor,
        candidate_mask: Tensor,
    ) -> Tensor:
        """Teach the outcome head to rank long vs short, not just classify each side.

        The 3-class outcome labels are converted to an EV-like ordinal target
        bad=-1, neutral=0, good=1. The pairwise loss only fires when one side
        is materially better than the other, which directly supports side
        selection without turning neutral-majority bars into more hold labels.
        """
        if long_logits.dim() != 3 or short_logits.dim() != 3:
            raise ValueError(
                "entry outcome ranking expects rank-3 logits, got "
                f"long={tuple(long_logits.shape)}, short={tuple(short_logits.shape)}"
            )
        seq_len = long_logits.shape[1]
        if seq_len == 0:
            return long_logits.sum() * 0.0
        full_sequence = bool(getattr(self.config, "entry_outcome_full_sequence_loss_enabled", False))
        if full_sequence:
            long_probs = torch.softmax(long_logits, dim=-1).reshape(-1, long_logits.shape[-1])
            short_probs = torch.softmax(short_logits, dim=-1).reshape(-1, short_logits.shape[-1])
            long_targets_flat = long_targets.reshape(-1)
            short_targets_flat = short_targets.reshape(-1)
            candidate_flat = candidate_mask.reshape(-1).to(device=long_logits.device, dtype=torch.bool)
        else:
            center = seq_len // 2
            long_probs = torch.softmax(long_logits[:, center, :], dim=-1)
            short_probs = torch.softmax(short_logits[:, center, :], dim=-1)
            long_targets_flat = long_targets[:, center]
            short_targets_flat = short_targets[:, center]
            candidate_flat = candidate_mask[:, center].to(device=long_logits.device, dtype=torch.bool)
        long_score = long_probs[:, 2] - long_probs[:, 0]
        short_score = short_probs[:, 2] - short_probs[:, 0]
        pred_diff = long_score - short_score

        ordinal = torch.tensor(
            [-1.0, 0.0, 1.0],
            device=long_logits.device,
            dtype=long_logits.dtype,
        )
        long_ev = ordinal[long_targets_flat.clamp(0, 2)]
        short_ev = ordinal[short_targets_flat.clamp(0, 2)]
        target_diff = long_ev - short_ev
        valid = target_diff.abs() >= 1.0
        if not bool(valid.any().item()):
            return long_logits.sum() * 0.0

        direction = torch.sign(target_diff)
        margin = float(self.config.entry_outcome_ranking_margin)
        losses = F.softplus(margin - direction * pred_diff)
        weights = torch.where(
            candidate_flat,
            torch.ones_like(losses),
            torch.full_like(losses, float(self.config.entry_outcome_non_candidate_weight)),
        )
        weights = RecurrentPPOTrainer._cap_weight_mass(
            weights,
            capped_mask=~candidate_flat,
            reference_mask=candidate_flat,
            max_ratio=float(self.config.entry_outcome_non_candidate_mass_cap),
        )
        return (losses[valid] * weights[valid]).sum() / weights[valid].sum().clamp_min(1e-8)

    def _oracle_directional_signal(self, output: Any) -> Tensor:
        with torch.no_grad():
            fast_probs = oracle_side_probs_from_logits(output.oracle_fast_logits)
            mid_probs = oracle_side_probs_from_logits(output.oracle_mid_logits)
            slow_probs = oracle_side_probs_from_logits(output.oracle_slow_logits)
            fast_score = fast_probs[..., 1] - fast_probs[..., 0]
            mid_score = mid_probs[..., 1] - mid_probs[..., 0]
            slow_score = slow_probs[..., 1] - slow_probs[..., 0]
            weight_fast = float(self.config.oracle_prior_fast_weight)
            weight_mid = float(self.config.oracle_prior_mid_weight)
            weight_slow = float(self.config.oracle_prior_slow_weight)
            denom = max(weight_fast + weight_mid + weight_slow, 1e-8)
            directional_score = (
                weight_fast * fast_score
                + weight_mid * mid_score
                + weight_slow * slow_score
            ) / denom
            confidence = (
                weight_fast * fast_probs.max(dim=-1).values
                + weight_mid * mid_probs.max(dim=-1).values
                + weight_slow * slow_probs.max(dim=-1).values
            ) / denom
            raw_signal = directional_score * confidence
            threshold = float(self.config.oracle_prior_activation_threshold)
            if threshold > 0.0:
                signal = torch.sign(raw_signal) * torch.relu(raw_signal.abs() - threshold)
            else:
                signal = raw_signal
        return signal

    def _oracle_usage_loss(
        self,
        output: Any,
        entry_operational_targets: Tensor,
        entry_operational_mask: Tensor,
    ) -> Tensor:
        directional_signal = self._oracle_directional_signal(output)
        short_enabled = entry_operational_mask[..., 0]
        buy_enabled = entry_operational_mask[..., 2]
        eligible = short_enabled | buy_enabled
        if not bool(eligible.any().item()):
            return torch.zeros((), device=entry_operational_targets.device, dtype=output.entry_operational_logits.dtype)
        aligned_signal = torch.maximum(
            torch.where(buy_enabled, torch.relu(directional_signal), torch.zeros_like(directional_signal)),
            torch.where(short_enabled, torch.relu(-directional_signal), torch.zeros_like(directional_signal)),
        )
        target_strength = (aligned_signal * float(self.config.oracle_usage_target_gain)).clamp(
            min=float(self.config.oracle_usage_target_floor),
            max=0.95,
        ).to(output.entry_operational_logits.dtype)
        strength_logits = output.oracle_entry_bias_logits[..., 1]
        return F.binary_cross_entropy_with_logits(
            strength_logits[eligible],
            target_strength[eligible],
        )

    def _oracle_agreement_loss(
        self,
        output: Any,
        entry_operational_targets: Tensor,
        entry_operational_mask: Tensor,
    ) -> Tensor:
        directional_signal = self._oracle_directional_signal(output)
        short_enabled = entry_operational_mask[..., 0]
        buy_enabled = entry_operational_mask[..., 2]
        candidate = short_enabled | buy_enabled
        if not bool(candidate.any().item()):
            return torch.zeros((), device=entry_operational_targets.device, dtype=output.entry_operational_logits.dtype)
        hold_bias = output.oracle_entry_bias[..., 1]
        buy_bias = output.oracle_entry_bias[..., 2]
        short_bias = output.oracle_entry_bias[..., 0]
        floor = float(self.config.oracle_usage_agreement_floor)
        long_align = buy_enabled & (directional_signal > floor)
        short_align = short_enabled & (directional_signal < -floor)
        buy_conflict = buy_enabled & (directional_signal < -floor)
        short_conflict = short_enabled & (directional_signal > floor)
        neutral_signal = candidate & (directional_signal.abs() <= floor)

        losses: list[Tensor] = []
        if bool(long_align.any().item()):
            losses.append(F.softplus(floor - (buy_bias - hold_bias)[long_align]).mean())
            long_align_with_short = long_align & short_enabled
            if bool(long_align_with_short.any().item()):
                losses.append(F.softplus(floor - (buy_bias - short_bias)[long_align_with_short]).mean())
        if bool(short_align.any().item()):
            losses.append(F.softplus(floor - (short_bias - hold_bias)[short_align]).mean())
            short_align_with_buy = short_align & buy_enabled
            if bool(short_align_with_buy.any().item()):
                losses.append(F.softplus(floor - (short_bias - buy_bias)[short_align_with_buy]).mean())
        if bool(buy_conflict.any().item()):
            losses.append(F.softplus(floor - (hold_bias - buy_bias)[buy_conflict]).mean())
        if bool(short_conflict.any().item()):
            losses.append(F.softplus(floor - (hold_bias - short_bias)[short_conflict]).mean())
        if bool(neutral_signal.any().item()):
            disabled = torch.full_like(buy_bias, -1e4)
            best_act_bias = torch.maximum(
                torch.where(buy_enabled, buy_bias, disabled),
                torch.where(short_enabled, short_bias, disabled),
            )
            hold_margin = (hold_bias - best_act_bias)[neutral_signal]
            losses.append(F.softplus(floor - hold_margin).mean())
        if not losses:
            return torch.zeros((), device=entry_operational_targets.device, dtype=output.entry_operational_logits.dtype)
        return torch.stack(losses).mean()

    @staticmethod
    def _explained_variance(targets: Tensor, predictions: Tensor) -> float:
        target_var = torch.var(targets, unbiased=False)
        if target_var.item() <= 1e-8:
            return 0.0
        residual_var = torch.var(targets - predictions, unbiased=False)
        return float((1.0 - residual_var / target_var).item())

    @staticmethod
    def _mean_metrics(metrics: list[dict[str, float]]) -> dict[str, float]:
        if not metrics:
            return {}
        keys = sorted({key for item in metrics for key in item})
        reduced = {
            key: float(
                sum(float(item[key]) for item in metrics if key in item)
                / max(sum(1 for item in metrics if key in item), 1)
            )
            for key in keys
        }
        active_weight = sum(float(item.get("ppo_active_decision_count", 0.0)) for item in metrics)
        batch_weight = sum(float(item.get("ppo_batch_step_count", 0.0)) for item in metrics)
        if active_weight > 0.0:
            for key in ("loss_policy", "entropy", "approx_kl", "clip_fraction"):
                reduced[key] = float(
                    sum(
                        float(item.get(key, 0.0))
                        * float(item.get("ppo_active_decision_count", 0.0))
                        for item in metrics
                    )
                    / active_weight
                )
        reduced["ppo_active_decision_count_total"] = float(active_weight)
        reduced["ppo_batch_step_count_total"] = float(batch_weight)
        if batch_weight > 0.0:
            for key in (
                "loss_policy_all_steps",
                "entropy_all_steps",
                "approx_kl_all_steps",
                "clip_fraction_all_steps",
            ):
                reduced[key] = float(
                    sum(
                        float(item.get(key, 0.0)) * float(item.get("ppo_batch_step_count", 0.0))
                        for item in metrics
                    )
                    / batch_weight
                )
            reduced["ppo_active_decision_rate"] = float(active_weight / batch_weight)
        return reduced

    def _zero_debug_feature_metrics(self, batch: Mapping[str, Tensor]) -> dict[str, float]:
        eps = max(float(self.config.zero_debug_feature_epsilon), 0.0)
        result: dict[str, float] = {}
        total_elements = 0
        total_zero = 0
        feature_sources = {
            "market_features": ("market_features", "market"),
            "position_features": ("position_features", "position"),
            "bypass_features": ("bypass_features", "bypass"),
        }
        for name, keys in feature_sources.items():
            tensor = next((batch[key] for key in keys if key in batch), None)
            if tensor is None:
                continue
            with torch.no_grad():
                data = tensor.detach()
                elements = int(data.numel())
                if elements <= 0:
                    continue
                zero_count = int((data.abs() <= eps).sum().item())
                finite_count = int(torch.isfinite(data).sum().item())
                result[f"zero_feature_{name}_rate"] = float(zero_count / elements)
                result[f"zero_feature_{name}_finite_rate"] = float(finite_count / elements)
                result[f"zero_feature_{name}_abs_mean"] = float(data.abs().mean().item())
                result[f"zero_feature_{name}_abs_max"] = float(data.abs().max().item())
                total_elements += elements
                total_zero += zero_count
        if total_elements > 0:
            result["zero_feature_all_rate"] = float(total_zero / total_elements)
        return result

    def _zero_debug_grad_metrics(self, *, skipped: bool) -> dict[str, float]:
        eps = max(float(self.config.zero_debug_grad_epsilon), 0.0)
        total_params = 0
        params_with_grad = 0
        params_none = 0
        params_all_zero = 0
        total_elements = 0
        zero_elements = 0
        abs_sum = 0.0
        abs_max = 0.0
        intentional_inactive_params = 0
        all_trainable_params = 0
        with torch.no_grad():
            for name, param in self.policy.named_parameters():
                if not param.requires_grad:
                    continue
                all_trainable_params += 1
                semantic_head_inactive = bool(self.config.ppo_operational_actions_only) and (
                    (
                        name.startswith("entry_semantic_head.")
                        and float(self.config.entry_semantic_coef) == 0.0
                        and float(self.config.entry_semantic_coef_final) == 0.0
                    )
                    or (
                        name.startswith("management_semantic_head.")
                        and float(self.config.management_semantic_coef) == 0.0
                        and float(self.config.management_semantic_coef_final) == 0.0
                    )
                )
                if semantic_head_inactive:
                    intentional_inactive_params += 1
                    continue
                total_params += 1
                grad = param.grad
                if grad is None:
                    params_none += 1
                    count = int(param.numel())
                    total_elements += count
                    zero_elements += count
                    continue
                params_with_grad += 1
                grad_abs = grad.detach().abs()
                elements = int(grad_abs.numel())
                zero_count = int((grad_abs <= eps).sum().item())
                total_elements += elements
                zero_elements += zero_count
                if zero_count == elements:
                    params_all_zero += 1
                abs_sum += float(grad_abs.sum().item())
                if elements > 0:
                    abs_max = max(abs_max, float(grad_abs.max().item()))
        return {
            "zero_grad_skipped_step": float(bool(skipped)),
            "zero_grad_param_none_rate": float(params_none / max(total_params, 1)),
            "zero_grad_param_all_zero_rate": float(params_all_zero / max(total_params, 1)),
            "zero_grad_param_with_grad_rate": float(params_with_grad / max(total_params, 1)),
            "zero_grad_element_zero_rate": float(zero_elements / max(total_elements, 1)),
            "zero_grad_abs_mean": float(abs_sum / max(total_elements, 1)),
            "zero_grad_abs_max": float(abs_max),
            "zero_grad_intentional_inactive_param_count": float(intentional_inactive_params),
            "zero_grad_intentional_inactive_param_rate": float(
                intentional_inactive_params / max(all_trainable_params, 1)
            ),
        }

    @staticmethod
    def _action_counts(values: list[int], labels: tuple[str, ...]) -> dict[str, int]:
        counts = {label: 0 for label in labels}
        for value in values:
            if 0 <= value < len(labels):
                counts[labels[value]] += 1
        return counts

    @staticmethod
    def _format_action_counts(counts: Mapping[str, Any], labels: tuple[str, ...]) -> str:
        return "/".join(str(int(counts.get(label, 0))) for label in labels)

    @staticmethod
    def _snapshot_delta(end: Mapping[str, Any], start: Mapping[str, Any], key: str) -> int:
        return int(end.get(key, 0)) - int(start.get(key, 0))

    @staticmethod
    def _entry_hold_bucket(hold_bars: int) -> str:
        if hold_bars < 64:
            return "fast_lt64"
        if hold_bars < 180:
            return "medium_64_179"
        if hold_bars < 480:
            return "slow_180_479"
        return "late_ge480"

    @staticmethod
    def _new_entry_realized_supervision_stats() -> dict[str, Any]:
        return {
            "closed": 0,
            "wins": 0,
            "losses": 0,
            "reweighted_losses": 0,
            "bucket_closed": Counter(),
            "bucket_reweighted_losses": Counter(),
        }

    def _apply_entry_realized_supervision_closes(
        self,
        close_events: Iterable[Mapping[str, Any]],
        *,
        open_step_by_trade_id: Mapping[int, int],
        weights: np.ndarray,
        stats: MutableMapping[str, Any],
    ) -> None:
        if not bool(self.config.entry_realized_supervision_enabled):
            return
        loser_floor = float(np.clip(self.config.entry_realized_loser_weight_floor, 0.0, 1.0))
        for close_event in close_events:
            trade_id = int(close_event.get("trade_id", 0) or 0)
            if trade_id <= 0 or trade_id not in open_step_by_trade_id:
                continue
            step_idx = int(open_step_by_trade_id[trade_id])
            if step_idx < 0 or step_idx >= int(weights.shape[0]):
                continue
            pnl_points = float(close_event.get("pnl_points", 0.0) or 0.0)
            hold_bars = int(close_event.get("hold_bars", 0) or 0)
            bucket = RecurrentPPOTrainer._entry_hold_bucket(hold_bars)
            stats["closed"] = int(stats.get("closed", 0)) + 1
            stats["bucket_closed"][bucket] += 1
            if pnl_points > 0.0:
                stats["wins"] = int(stats.get("wins", 0)) + 1
                weights[step_idx] = 1.0
            else:
                stats["losses"] = int(stats.get("losses", 0)) + 1
                stats["reweighted_losses"] = int(stats.get("reweighted_losses", 0)) + 1
                stats["bucket_reweighted_losses"][bucket] += 1
                weights[step_idx] = np.float32(loser_floor)

    @staticmethod
    def _finalize_entry_realized_supervision_stats(stats: Mapping[str, Any]) -> dict[str, Any]:
        closed = int(stats.get("closed", 0) or 0)
        reweighted_losses = int(stats.get("reweighted_losses", 0) or 0)
        bucket_closed: Counter = stats.get("bucket_closed", Counter())
        bucket_reweighted: Counter = stats.get("bucket_reweighted_losses", Counter())
        result: dict[str, Any] = {
            "entry_realized_supervision_closed": closed,
            "entry_realized_supervision_wins": int(stats.get("wins", 0) or 0),
            "entry_realized_supervision_losses": int(stats.get("losses", 0) or 0),
            "entry_realized_supervision_reweighted_losses": reweighted_losses,
            "entry_realized_supervision_reweighted_rate": reweighted_losses / max(closed, 1),
        }
        for bucket in ("fast_lt64", "medium_64_179", "slow_180_479", "late_ge480"):
            bucket_total = int(bucket_closed.get(bucket, 0) or 0)
            bucket_reweighted_total = int(bucket_reweighted.get(bucket, 0) or 0)
            result[f"entry_realized_supervision_{bucket}_closed"] = bucket_total
            result[f"entry_realized_supervision_{bucket}_reweighted_losses"] = bucket_reweighted_total
            result[f"entry_realized_supervision_{bucket}_reweighted_rate"] = (
                bucket_reweighted_total / max(bucket_total, 1)
            )
        return result

    def _log_entry_credit_events(
        self,
        *,
        entry_credit_refs: list[dict[str, Any]],
        values: np.ndarray,
        advantages: np.ndarray,
        returns: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        oracle_directional_scores: np.ndarray,
    ) -> None:
        """Log post-GAE per-entry credit without changing the env event order.

        ``trade_open`` is emitted before GAE exists, so this companion event is
        linked by ``trade_id``. The raw advantage is intentionally pre-PPO
        normalization; rollout mean/std are logged so diagnostics can compare
        raw and normalized views without mixing rollout scales.
        """
        if not entry_credit_refs:
            return
        adv_arr = np.asarray(advantages, dtype=np.float32)
        values_arr = np.asarray(values, dtype=np.float32)
        returns_arr = np.asarray(returns, dtype=np.float32)
        rewards_arr = np.asarray(rewards, dtype=np.float32)
        dones_arr = np.asarray(dones, dtype=np.float32)
        score_arr = np.asarray(oracle_directional_scores, dtype=np.float32)
        finite_adv = adv_arr[np.isfinite(adv_arr)]
        rollout_adv_mean = float(finite_adv.mean()) if finite_adv.size else 0.0
        rollout_adv_std = float(finite_adv.std()) if finite_adv.size else 0.0
        norm_denom = rollout_adv_std + 1e-8
        rollout_len = int(adv_arr.shape[0])
        for ref in entry_credit_refs:
            step_idx = int(ref.get("step_idx", -1))
            if step_idx < 0 or step_idx >= rollout_len:
                continue
            value_next_delta = None
            if step_idx + 1 < rollout_len and not bool(dones_arr[step_idx]):
                value_next_delta = float(values_arr[step_idx + 1] - values_arr[step_idx])
            advantage_raw = float(adv_arr[step_idx])
            event = {
                **{key: value for key, value in ref.items() if key != "step_idx"},
                "rollout_step_idx": step_idx,
                "gamma": float(self.config.gamma),
                "gae_lambda": float(self.config.gae_lambda),
                "advantage_raw": advantage_raw,
                "advantage_normalized": float((advantage_raw - rollout_adv_mean) / norm_denom),
                "rollout_adv_mean": rollout_adv_mean,
                "rollout_adv_std": rollout_adv_std,
                "return": float(returns_arr[step_idx]),
                "value": float(values_arr[step_idx]),
                "reward": float(rewards_arr[step_idx]),
                "value_next_delta": value_next_delta,
                "oracle_score": float(score_arr[step_idx]),
            }
            self.logger.log("entry_credit", event)

    def _build_rollout_diagnostics(
        self,
        *,
        actions: Mapping[str, list[int]],
        start_snapshot: Mapping[str, Any],
        end_snapshot: Mapping[str, Any],
        management_targets: list[int],
        values: np.ndarray | None = None,
        advantages: np.ndarray | None = None,
        returns: np.ndarray | None = None,
        rewards: np.ndarray | None = None,
        oracle_directional_scores: np.ndarray | None = None,
    ) -> dict[str, Any]:
        diagnostics: dict[str, Any] = {
            "entry_action_counts": self._action_counts(actions["entry_operational"], ENTRY_ACTION_LABELS),
            "management_action_counts": self._action_counts(
                actions["management_operational"], self.management_action_labels
            ),
            "management_target_counts": self._action_counts(
                management_targets, self.management_action_labels
            ),
            "management_close_signal_steps": sum(1 for value in management_targets if value > 0),
            "rollout_entries_opened": self._snapshot_delta(end_snapshot, start_snapshot, "entry_count_global"),
            "rollout_closes_total": self._snapshot_delta(end_snapshot, start_snapshot, "trade_count_global"),
            "rollout_manual_closes": self._snapshot_delta(end_snapshot, start_snapshot, "manual_close_count_global"),
            "rollout_auto_tp_closes": self._snapshot_delta(end_snapshot, start_snapshot, "auto_tp_count_global"),
            "rollout_auto_stop_closes": self._snapshot_delta(end_snapshot, start_snapshot, "auto_stop_count_global"),
            "rollout_invalid_actions": self._snapshot_delta(end_snapshot, start_snapshot, "invalid_action_count_global"),
            "rollout_teacher_opportunities": self._snapshot_delta(
                end_snapshot, start_snapshot, "teacher_opportunity_count_global"
            ),
            "rollout_teacher_accepts": self._snapshot_delta(
                end_snapshot, start_snapshot, "teacher_accept_count_global"
            ),
            "rollout_teacher_skips": self._snapshot_delta(
                end_snapshot, start_snapshot, "teacher_skip_count_global"
            ),
            "open_positions_end": int(end_snapshot.get("open_positions_current", 0)),
        }
        teacher_opportunities = float(diagnostics["rollout_teacher_opportunities"])
        diagnostics["rollout_teacher_accept_rate"] = (
            float(diagnostics["rollout_teacher_accepts"]) / teacher_opportunities
            if teacher_opportunities > 0.0
            else 0.0
        )
        if values is None or advantages is None or returns is None:
            return diagnostics

        entry_actions = np.asarray(actions["entry_operational"], dtype=np.int64)
        values_arr = np.asarray(values, dtype=np.float32)
        adv_arr = np.asarray(advantages, dtype=np.float32)
        returns_arr = np.asarray(returns, dtype=np.float32)
        rewards_arr = np.asarray(rewards, dtype=np.float32) if rewards is not None else None
        score_arr = (
            np.asarray(oracle_directional_scores, dtype=np.float32)
            if oracle_directional_scores is not None
            else None
        )

        def finite_mean(array: np.ndarray) -> float:
            clean = array[np.isfinite(array)]
            return float(clean.mean()) if clean.size else 0.0

        def finite_std(array: np.ndarray) -> float:
            clean = array[np.isfinite(array)]
            return float(clean.std()) if clean.size else 0.0

        diagnostics["advantage_raw_mean"] = finite_mean(adv_arr)
        diagnostics["advantage_raw_std"] = finite_std(adv_arr)
        diagnostics["advantage_raw_abs_mean"] = finite_mean(np.abs(adv_arr))
        diagnostics["return_mean"] = finite_mean(returns_arr)
        diagnostics["return_std"] = finite_std(returns_arr)

        def add_group(prefix: str, mask: np.ndarray) -> None:
            mask = np.asarray(mask, dtype=np.bool_)
            count = int(mask.sum())
            diagnostics[f"{prefix}_count"] = count
            if count <= 0:
                diagnostics[f"{prefix}_advantage_mean"] = 0.0
                diagnostics[f"{prefix}_advantage_std"] = 0.0
                diagnostics[f"{prefix}_advantage_abs_mean"] = 0.0
                diagnostics[f"{prefix}_value_mean"] = 0.0
                diagnostics[f"{prefix}_return_mean"] = 0.0
                diagnostics[f"{prefix}_reward_mean"] = 0.0
                diagnostics[f"{prefix}_value_next_delta_mean"] = 0.0
                diagnostics[f"{prefix}_oracle_score_mean"] = 0.0
                return
            diagnostics[f"{prefix}_advantage_mean"] = finite_mean(adv_arr[mask])
            diagnostics[f"{prefix}_advantage_std"] = finite_std(adv_arr[mask])
            diagnostics[f"{prefix}_advantage_abs_mean"] = finite_mean(np.abs(adv_arr[mask]))
            diagnostics[f"{prefix}_value_mean"] = finite_mean(values_arr[mask])
            diagnostics[f"{prefix}_return_mean"] = finite_mean(returns_arr[mask])
            diagnostics[f"{prefix}_reward_mean"] = finite_mean(rewards_arr[mask]) if rewards_arr is not None else 0.0
            next_mask = mask.copy()
            if next_mask.size:
                next_mask[-1] = False
            if next_mask.any():
                value_delta = values_arr[1:] - values_arr[:-1]
                diagnostics[f"{prefix}_value_next_delta_mean"] = finite_mean(value_delta[next_mask[:-1]])
            else:
                diagnostics[f"{prefix}_value_next_delta_mean"] = 0.0
            diagnostics[f"{prefix}_oracle_score_mean"] = (
                finite_mean(score_arr[mask]) if score_arr is not None else 0.0
            )

        add_group("entry_event", entry_actions != 1)
        add_group("short_entry", entry_actions == 0)
        add_group("long_entry", entry_actions == 2)
        add_group("entry_hold", entry_actions == 1)
        return diagnostics

    def _log_head_metrics(self, rollout: RolloutBatch, summary: Mapping[str, Any]) -> None:
        evaluation = self._evaluate_rollout_heads(rollout)
        critic_ablation = evaluation.get("critic_oracle_ablation", {})
        if isinstance(summary, dict) and isinstance(critic_ablation, Mapping):
            for key, value in critic_ablation.items():
                summary[str(key)] = float(value)
        common = {
            "experiment_tag": self.config.experiment_tag,
            "global_step": int(summary.get("global_step", self.state.global_step)),
            "update": int(summary.get("update", self.state.update + 1)),
            "dataset_index": int(summary.get("dataset_index", self._current_dataset_index())),
            "time_real": summary.get("time_real"),
            "rollout_reward_mean": float(summary.get("rollout_reward_mean", 0.0)),
            "rollout_reward_sum": float(summary.get("rollout_reward_sum", 0.0)),
            "entries_opened": int(summary.get("rollout_entries_opened", 0)),
            "closes_total": int(summary.get("rollout_closes_total", 0)),
            "manual_closes": int(summary.get("rollout_manual_closes", 0)),
            "auto_tp_closes": int(summary.get("rollout_auto_tp_closes", 0)),
            "auto_stop_closes": int(summary.get("rollout_auto_stop_closes", 0)),
            "invalid_actions": int(summary.get("rollout_invalid_actions", 0)),
        }

        entry_op = self._entry_operational_head_metrics(rollout, evaluation, summary, common)
        entry_sem = self._entry_semantic_head_metrics(rollout, evaluation, summary, common)
        management_op = self._management_operational_head_metrics(rollout, evaluation, summary, common)
        management_sem = self._management_semantic_head_metrics(rollout, evaluation, summary, common)
        oracle = self._oracle_head_metrics(rollout, evaluation, summary, common)
        entry_outcome = self._entry_outcome_head_metrics(rollout, evaluation, summary, common)

        self.head_loggers["entry_operational"].log("head_metrics", entry_op)
        self.head_loggers["entry_semantic"].log("head_metrics", entry_sem)
        self.head_loggers["management_operational"].log("head_metrics", management_op)
        self.head_loggers["management_semantic"].log("head_metrics", management_sem)
        self.head_loggers["oracle"].log("head_metrics", oracle)
        self.head_loggers["entry_outcome"].log("head_metrics", entry_outcome)

    def _evaluate_rollout_heads(self, rollout: RolloutBatch) -> dict[str, dict[str, Any]]:
        market = rollout.market_features.to(self.device)
        position = rollout.position_features.to(self.device)
        bypass = rollout.bypass_features.to(self.device)
        oracle_context_fast = rollout.oracle_context_fast.to(self.device)
        oracle_context_mid = rollout.oracle_context_mid.to(self.device)
        oracle_context_slow = rollout.oracle_context_slow.to(self.device)
        episode_starts = rollout.episode_starts.to(self.device)
        action_masks = {name: tensor.to(self.device) for name, tensor in rollout.action_masks.items()}
        initial_state = PolicyState(
            actor_lstm_h=rollout.initial_state.actor_lstm_h.to(self.device),
            actor_lstm_c=rollout.initial_state.actor_lstm_c.to(self.device),
            actor_gru_h=rollout.initial_state.actor_gru_h.to(self.device),
            critic_gru_h=rollout.initial_state.critic_gru_h.to(self.device),
        )
        with torch.inference_mode():
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.use_mixed_precision):
                output = self.policy(
                    market,
                    position,
                    bypass,
                    oracle_context_fast=oracle_context_fast,
                    oracle_context_mid=oracle_context_mid,
                    oracle_context_slow=oracle_context_slow,
                    state=initial_state,
                    episode_starts=episode_starts,
                    action_masks=action_masks,
                )
        oracle_scale = float(self.policy.oracle_feature_scale.item())
        with torch.inference_mode():
            self.policy.oracle_feature_scale.zero_()
            try:
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.use_mixed_precision):
                    output_oracle_off = self.policy(
                        market,
                        position,
                        bypass,
                        oracle_context_fast=oracle_context_fast,
                        oracle_context_mid=oracle_context_mid,
                        oracle_context_slow=oracle_context_slow,
                        state=initial_state,
                        episode_starts=episode_starts,
                        action_masks=action_masks,
                    )
            finally:
                self.policy.oracle_feature_scale.fill_(oracle_scale)

        result: dict[str, dict[str, Any]] = {}
        logits_map: dict[str, Tensor] = {
            "entry_operational": output.entry_operational_logits,
            "entry_semantic": output.entry_semantic_logits,
            "entry_outcome_long": output.entry_outcome_long_logits,
            "entry_outcome_short": output.entry_outcome_short_logits,
            "management_operational": output.management_operational_logits,
            "management_semantic": output.management_semantic_logits,
        }
        for horizon_name, horizon_logits in output.oracle_logits_by_horizon().items():
            logits_map[f"oracle_{horizon_name}"] = horizon_logits
        for name, logits in logits_map.items():
            if name.startswith("oracle_"):
                probs = oracle_side_probs_from_logits(logits)
                p_short = probs[..., 0]
                p_long = probs[..., 1]
                threshold = float(self.config.oracle_pseudo_label_threshold)
                pred = torch.full_like(p_short, 1, dtype=torch.long)
                pred = torch.where((p_short >= threshold) & (p_short >= p_long), torch.zeros_like(pred), pred)
                pred = torch.where((p_long >= threshold) & (p_long > p_short), torch.full_like(pred, 2), pred)
                binary_entropy = -(
                    probs * torch.log(probs.clamp_min(1e-8))
                    + (1.0 - probs) * torch.log((1.0 - probs).clamp_min(1e-8))
                )
                entropy = binary_entropy.mean(dim=-1)
                result[name] = {
                    "predictions": pred.squeeze(0).detach().cpu().numpy().astype(np.int64),
                    "confidence_mean": float(probs.max(dim=-1).values.mean().item()),
                    "entropy_mean": float((entropy / max(math.log(2.0), 1e-8)).mean().item()),
                    "short_prob": p_short.squeeze(0).detach().cpu().numpy().astype(np.float32),
                    "long_prob": p_long.squeeze(0).detach().cpu().numpy().astype(np.float32),
                }
                continue
            probs = torch.softmax(logits, dim=-1)
            entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)
            result[name] = {
                "predictions": torch.argmax(logits, dim=-1).squeeze(0).detach().cpu().numpy().astype(np.int64),
                "confidence_mean": float(probs.max(dim=-1).values.mean().item()),
                "entropy_mean": float(entropy.mean().item()),
            }
            if name == "entry_operational":
                result[name]["buy_short_margin"] = (
                    (logits[..., 2] - logits[..., 0]).squeeze(0).detach().cpu().numpy().astype(np.float32)
                )
                raw_logits = output.entry_operational_logits_raw
                raw_probs = torch.softmax(raw_logits, dim=-1)
                raw_entropy = -(raw_probs * torch.log(raw_probs.clamp_min(1e-8))).sum(dim=-1)
                result[name]["raw_predictions"] = (
                    torch.argmax(raw_logits, dim=-1).squeeze(0).detach().cpu().numpy().astype(np.int64)
                )
                result[name]["raw_confidence_mean"] = float(raw_probs.max(dim=-1).values.mean().item())
                result[name]["raw_entropy_mean"] = float(raw_entropy.mean().item())
                result[name]["raw_buy_short_margin"] = (
                    (raw_logits[..., 2] - raw_logits[..., 0]).squeeze(0).detach().cpu().numpy().astype(np.float32)
                )
                result[name]["oracle_entry_bias_abs"] = (
                    output.oracle_entry_bias.abs().squeeze(0).detach().cpu().numpy().astype(np.float32)
                )
                result[name]["oracle_entry_residual_abs"] = (
                    output.oracle_entry_residual.abs().squeeze(0).detach().cpu().numpy().astype(np.float32)
                )
                result[name]["entry_outcome_entry_bias_abs"] = (
                    output.entry_outcome_entry_bias.abs().squeeze(0).detach().cpu().numpy().astype(np.float32)
                )
            elif name == "entry_semantic":
                raw_logits = output.entry_semantic_logits_raw
                raw_probs = torch.softmax(raw_logits, dim=-1)
                raw_entropy = -(raw_probs * torch.log(raw_probs.clamp_min(1e-8))).sum(dim=-1)
                result[name]["raw_predictions"] = (
                    torch.argmax(raw_logits, dim=-1).squeeze(0).detach().cpu().numpy().astype(np.int64)
                )
                result[name]["raw_confidence_mean"] = float(raw_probs.max(dim=-1).values.mean().item())
                result[name]["raw_entropy_mean"] = float(raw_entropy.mean().item())
            elif name == "management_operational":
                raw_logits = output.management_operational_logits_raw
                raw_probs = torch.softmax(raw_logits, dim=-1)
                raw_entropy = -(raw_probs * torch.log(raw_probs.clamp_min(1e-8))).sum(dim=-1)
                result[name]["raw_predictions"] = (
                    torch.argmax(raw_logits, dim=-1).squeeze(0).detach().cpu().numpy().astype(np.int64)
                )
                result[name]["raw_confidence_mean"] = float(raw_probs.max(dim=-1).values.mean().item())
                result[name]["raw_entropy_mean"] = float(raw_entropy.mean().item())
            elif name == "management_semantic":
                raw_logits = output.management_semantic_logits_raw
                raw_probs = torch.softmax(raw_logits, dim=-1)
                raw_entropy = -(raw_probs * torch.log(raw_probs.clamp_min(1e-8))).sum(dim=-1)
                result[name]["raw_predictions"] = (
                    torch.argmax(raw_logits, dim=-1).squeeze(0).detach().cpu().numpy().astype(np.int64)
                )
                result[name]["raw_confidence_mean"] = float(raw_probs.max(dim=-1).values.mean().item())
                result[name]["raw_entropy_mean"] = float(raw_entropy.mean().item())
        result["entry_outcome_signal"] = {
            "long_score": output.entry_outcome_long_score.squeeze(0).detach().cpu().numpy().astype(np.float32),
            "short_score": output.entry_outcome_short_score.squeeze(0).detach().cpu().numpy().astype(np.float32),
            "veto_long": output.entry_outcome_veto_long.squeeze(0).detach().cpu().numpy().astype(bool),
            "veto_short": output.entry_outcome_veto_short.squeeze(0).detach().cpu().numpy().astype(bool),
            "bias_abs": output.entry_outcome_entry_bias.abs().squeeze(0).detach().cpu().numpy().astype(np.float32),
        }
        result["oracle_signal"] = {
            "directional_score": output.oracle_directional_score.squeeze(0).detach().cpu().numpy().astype(np.float32),
            "directional_confidence": output.oracle_directional_confidence.squeeze(0).detach().cpu().numpy().astype(np.float32),
            "veto_short": output.oracle_disagree_veto_short.squeeze(0).detach().cpu().numpy().astype(bool),
            "veto_long": output.oracle_disagree_veto_long.squeeze(0).detach().cpu().numpy().astype(bool),
        }
        off_logits = output_oracle_off.entry_operational_logits
        off_raw_logits = output_oracle_off.entry_operational_logits_raw
        residual_off_raw_logits = output.entry_operational_logits_raw - output.oracle_entry_residual
        residual_off_logits = self.policy._apply_mask(
            residual_off_raw_logits,
            output.effective_entry_operational_mask,
            self.policy._mask_fallback["entry_operational"],
        )
        result["entry_operational_oracle_off"] = {
            "predictions": torch.argmax(off_logits, dim=-1).squeeze(0).detach().cpu().numpy().astype(np.int64),
            "buy_short_margin": (
                (off_logits[..., 2] - off_logits[..., 0]).squeeze(0).detach().cpu().numpy().astype(np.float32)
            ),
            "raw_predictions": (
                torch.argmax(off_raw_logits, dim=-1).squeeze(0).detach().cpu().numpy().astype(np.int64)
            ),
            "raw_buy_short_margin": (
                (off_raw_logits[..., 2] - off_raw_logits[..., 0]).squeeze(0).detach().cpu().numpy().astype(np.float32)
            ),
        }
        result["entry_operational_oracle_residual_off"] = {
            "predictions": torch.argmax(residual_off_logits, dim=-1).squeeze(0).detach().cpu().numpy().astype(np.int64),
            "buy_short_margin": (
                (residual_off_logits[..., 2] - residual_off_logits[..., 0]).squeeze(0).detach().cpu().numpy().astype(np.float32)
            ),
            "raw_predictions": (
                torch.argmax(residual_off_raw_logits, dim=-1).squeeze(0).detach().cpu().numpy().astype(np.int64)
            ),
            "raw_buy_short_margin": (
                (residual_off_raw_logits[..., 2] - residual_off_raw_logits[..., 0]).squeeze(0).detach().cpu().numpy().astype(np.float32)
            ),
        }
        value_on = output.value.detach()
        value_off = output_oracle_off.value.detach()
        value_delta = value_on - value_off
        result["critic_oracle_ablation"] = {
            "critic_oracle_value_on_mean": float(value_on.mean().item()),
            "critic_oracle_value_off_mean": float(value_off.mean().item()),
            "critic_oracle_value_delta_mean": float(value_delta.mean().item()),
            "critic_oracle_value_delta_abs_mean": float(value_delta.abs().mean().item()),
            "critic_oracle_value_delta_std": float(value_delta.std(unbiased=False).item()),
        }
        return result

    def _entry_operational_head_metrics(
        self,
        rollout: RolloutBatch,
        evaluation: Mapping[str, Mapping[str, Any]],
        summary: Mapping[str, Any],
        common: Mapping[str, Any],
    ) -> dict[str, Any]:
        labels = ENTRY_ACTION_LABELS
        sampled = rollout.actions["entry_operational"].squeeze(0).cpu().numpy().astype(np.int64)
        predicted = np.asarray(evaluation["entry_operational"]["predictions"], dtype=np.int64)
        targets = rollout.entry_operational_targets.squeeze(0).cpu().numpy().astype(np.int64)
        selected_targets = rollout.entry_semantic_targets.squeeze(0).cpu().numpy().astype(np.int64)
        selected_quality = rollout.entry_selected_quality.squeeze(0).cpu().numpy().astype(np.float32)
        semantic_masks = rollout.action_masks["entry_semantic"].squeeze(0).cpu().numpy().astype(bool)
        masks = rollout.action_masks["entry_operational"].squeeze(0).cpu().numpy().astype(bool)
        chosen_entries = sampled != 1
        no_edge_idx = len(self.env.metadata["labels"]["entry_semantic"]) - 1
        buy_target = targets == 2
        short_target = targets == 0

        return {
            **common,
            "head": "entry_operational",
            "loss": float(summary.get("loss_entry_operational", 0.0)),
            "loss_gate": float(summary.get("loss_entry_gate", 0.0)),
            "loss_side": float(summary.get("loss_entry_side", 0.0)),
            "coef_effective": float(summary.get("entry_operational_coef_effective", 0.0)),
            "split_supervision_enabled": bool(self.config.entry_split_supervision_enabled),
            "split_action_target_rate": float(summary.get("entry_split_action_target_rate", 0.0)),
            "split_candidate_rate": float(summary.get("entry_split_candidate_rate", 0.0)),
            "split_side_supervision_rate": float(summary.get("entry_split_side_supervision_rate", 0.0)),
            "split_dense_outcome_side_rate": float(summary.get("entry_split_dense_outcome_side_rate", 0.0)),
            "split_use_raw_logits": bool(summary.get("entry_split_use_raw_logits", 0.0)),
            "entropy_mean": float(evaluation["entry_operational"]["entropy_mean"]),
            "confidence_mean": float(evaluation["entry_operational"]["confidence_mean"]),
            "raw_entropy_mean": float(evaluation["entry_operational"].get("raw_entropy_mean", 0.0)),
            "raw_confidence_mean": float(evaluation["entry_operational"].get("raw_confidence_mean", 0.0)),
            "sampled_action_counts": self._action_counts(sampled.tolist(), labels),
            "pred_action_counts": self._action_counts(predicted.tolist(), labels),
            "raw_pred_action_counts": self._action_counts(
                np.asarray(evaluation["entry_operational"].get("raw_predictions", []), dtype=np.int64).tolist(),
                labels,
            ),
            "target_counts": self._action_counts(targets.tolist(), labels),
            "accuracy_sampled": self._rate(np.sum(sampled == targets), len(targets)),
            "accuracy_pred": self._rate(np.sum(predicted == targets), len(targets)),
            "buy_recall_pred": self._rate(np.sum(predicted[buy_target] == 2), int(np.sum(buy_target))),
            "short_recall_pred": self._rate(np.sum(predicted[short_target] == 0), int(np.sum(short_target))),
            "hold_rate_sampled": self._rate(np.sum(sampled == 1), len(sampled)),
            "hold_rate_pred": self._rate(np.sum(predicted == 1), len(predicted)),
            "actionable_target_rate": self._rate(np.sum(targets != 1), len(targets)),
            "chosen_entry_steps": int(np.sum(chosen_entries)),
            "chosen_entry_no_edge_rate": self._rate(
                np.sum(selected_targets[chosen_entries] == no_edge_idx),
                int(np.sum(chosen_entries)),
            ),
            "chosen_entry_negative_quality_rate": self._rate(
                np.sum(selected_quality[chosen_entries] < 0.0),
                int(np.sum(chosen_entries)),
            ),
            "chosen_entry_mean_quality": self._safe_mean(selected_quality[chosen_entries]),
            "semantic_enabled_rate": self._rate(np.sum(np.sum(semantic_masks, axis=1) > 1), semantic_masks.shape[0]),
            "mask_short_rate": self._rate(np.sum(masks[:, 0]), masks.shape[0]),
            "mask_hold_rate": self._rate(np.sum(masks[:, 1]), masks.shape[0]),
            "mask_buy_rate": self._rate(np.sum(masks[:, 2]), masks.shape[0]),
            "confusion_pred_vs_target": self._confusion_counts(predicted, targets, labels),
        }

    def _entry_semantic_head_metrics(
        self,
        rollout: RolloutBatch,
        evaluation: Mapping[str, Mapping[str, Any]],
        summary: Mapping[str, Any],
        common: Mapping[str, Any],
    ) -> dict[str, Any]:
        labels = tuple(self.env.metadata["labels"]["entry_semantic"])
        sampled = rollout.actions["entry_semantic"].squeeze(0).cpu().numpy().astype(np.int64)
        predicted = np.asarray(evaluation["entry_semantic"]["predictions"], dtype=np.int64)
        raw_predicted = np.asarray(evaluation["entry_semantic"].get("raw_predictions", []), dtype=np.int64)
        if raw_predicted.shape[0] != predicted.shape[0]:
            raw_predicted = predicted
        targets = rollout.entry_semantic_targets.squeeze(0).cpu().numpy().astype(np.int64)
        selected_quality = rollout.entry_selected_quality.squeeze(0).cpu().numpy().astype(np.float32)
        masks = rollout.action_masks["entry_semantic"].squeeze(0).cpu().numpy().astype(bool)
        relevant = targets >= 0
        no_edge_idx = len(labels) - 1
        valid_target = relevant & (targets < masks.shape[1])
        target_enabled = np.zeros_like(relevant, dtype=bool)
        if np.any(valid_target):
            row_idx = np.nonzero(valid_target)[0]
            target_enabled[row_idx] = masks[row_idx, targets[row_idx]]
        mask_only_no_edge = (np.sum(masks, axis=1) == 1) & masks[:, no_edge_idx]
        masked_target = relevant & ~target_enabled
        executable_relevant = relevant & target_enabled
        raw_accuracy = self._rate(
            np.sum(raw_predicted[relevant] == targets[relevant]),
            int(np.sum(relevant)),
        )
        raw_accuracy_executable = self._rate(
            np.sum(raw_predicted[executable_relevant] == targets[executable_relevant]),
            int(np.sum(executable_relevant)),
        )

        return {
            **common,
            "head": "entry_semantic",
            "loss": float(summary.get("loss_entry_semantic", 0.0)),
            "coef_effective": float(summary.get("entry_semantic_coef_effective", 0.0)),
            "entropy_mean": float(evaluation["entry_semantic"]["entropy_mean"]),
            "confidence_mean": float(evaluation["entry_semantic"]["confidence_mean"]),
            "raw_entropy_mean": float(evaluation["entry_semantic"].get("raw_entropy_mean", 0.0)),
            "raw_confidence_mean": float(evaluation["entry_semantic"].get("raw_confidence_mean", 0.0)),
            "relevant_steps": int(np.sum(relevant)),
            "opportunity_relevant_steps": int(np.sum(relevant)),
            "executable_relevant_steps": int(np.sum(executable_relevant)),
            "masked_target_steps": int(np.sum(masked_target)),
            "target_enabled_rate": self._rate(np.sum(executable_relevant), int(np.sum(relevant))),
            "masked_target_rate": self._rate(np.sum(masked_target), int(np.sum(relevant))),
            "mask_forced_no_edge_rate": self._rate(
                np.sum(relevant & mask_only_no_edge),
                int(np.sum(relevant)),
            ),
            "sampled_action_counts": self._action_counts(sampled[relevant].tolist(), labels),
            "pred_action_counts": self._action_counts(predicted[relevant].tolist(), labels),
            "raw_pred_action_counts": self._action_counts(raw_predicted[relevant].tolist(), labels),
            "pred_action_counts_executable": self._action_counts(predicted[executable_relevant].tolist(), labels),
            "raw_pred_action_counts_executable": self._action_counts(
                raw_predicted[executable_relevant].tolist(),
                labels,
            ),
            "target_counts": self._action_counts(targets[relevant].tolist(), labels),
            "target_counts_executable": self._action_counts(targets[executable_relevant].tolist(), labels),
            "accuracy_sampled": self._rate(np.sum(sampled[relevant] == targets[relevant]), int(np.sum(relevant))),
            "accuracy_pred": self._rate(np.sum(predicted[relevant] == targets[relevant]), int(np.sum(relevant))),
            "raw_accuracy_pred": raw_accuracy,
            "accuracy_pred_executable": self._rate(
                np.sum(predicted[executable_relevant] == targets[executable_relevant]),
                int(np.sum(executable_relevant)),
            ),
            "raw_accuracy_pred_executable": raw_accuracy_executable,
            "no_edge_target_rate": self._rate(np.sum(targets[relevant] == no_edge_idx), int(np.sum(relevant))),
            "negative_quality_rate": self._rate(np.sum(selected_quality[relevant] < 0.0), int(np.sum(relevant))),
            "mean_quality": self._safe_mean(selected_quality[relevant]),
            "enabled_rate": self._rate(np.sum(np.sum(masks, axis=1) > 1), masks.shape[0]),
            "confusion_pred_vs_target": self._confusion_counts(predicted[relevant], targets[relevant], labels),
            "raw_confusion_pred_vs_target": self._confusion_counts(
                raw_predicted[relevant],
                targets[relevant],
                labels,
            ),
            "confusion_pred_vs_target_executable": self._confusion_counts(
                predicted[executable_relevant],
                targets[executable_relevant],
                labels,
            ),
            "raw_confusion_pred_vs_target_executable": self._confusion_counts(
                raw_predicted[executable_relevant],
                targets[executable_relevant],
                labels,
            ),
        }

    def _entry_outcome_head_metrics(
        self,
        rollout: RolloutBatch,
        evaluation: Mapping[str, Mapping[str, Any]],
        summary: Mapping[str, Any],
        common: Mapping[str, Any],
    ) -> dict[str, Any]:
        labels = ENTRY_OUTCOME_LABELS
        long_pred = np.asarray(evaluation["entry_outcome_long"]["predictions"], dtype=np.int64)
        short_pred = np.asarray(evaluation["entry_outcome_short"]["predictions"], dtype=np.int64)
        long_targets = rollout.entry_outcome_long_targets.squeeze(0).cpu().numpy().astype(np.int64)
        short_targets = rollout.entry_outcome_short_targets.squeeze(0).cpu().numpy().astype(np.int64)
        signal = evaluation.get("entry_outcome_signal", {})
        long_score = np.asarray(signal.get("long_score", []), dtype=np.float32)
        short_score = np.asarray(signal.get("short_score", []), dtype=np.float32)
        veto_long = np.asarray(signal.get("veto_long", []), dtype=bool)
        veto_short = np.asarray(signal.get("veto_short", []), dtype=bool)
        bias_abs = np.asarray(signal.get("bias_abs", []), dtype=np.float32)
        entry_masks = rollout.action_masks["entry_operational"].squeeze(0).cpu().numpy().astype(bool)
        long_candidate = entry_masks[:, 2]
        short_candidate = entry_masks[:, 0]

        return {
            **common,
            "head": "entry_outcome",
            "loss": float(summary.get("loss_entry_outcome", 0.0)),
            "loss_long": float(summary.get("loss_entry_outcome_long", 0.0)),
            "loss_short": float(summary.get("loss_entry_outcome_short", 0.0)),
            "warmup_ratio": float(summary.get("entry_outcome_warmup_ratio", 1.0)),
            "coef_effective": float(summary.get("entry_outcome_coef_effective", 0.0)),
            "entropy_mean": 0.5 * (
                float(evaluation["entry_outcome_long"]["entropy_mean"])
                + float(evaluation["entry_outcome_short"]["entropy_mean"])
            ),
            "confidence_mean": 0.5 * (
                float(evaluation["entry_outcome_long"]["confidence_mean"])
                + float(evaluation["entry_outcome_short"]["confidence_mean"])
            ),
            "long_entropy_mean": float(evaluation["entry_outcome_long"]["entropy_mean"]),
            "short_entropy_mean": float(evaluation["entry_outcome_short"]["entropy_mean"]),
            "long_confidence_mean": float(evaluation["entry_outcome_long"]["confidence_mean"]),
            "short_confidence_mean": float(evaluation["entry_outcome_short"]["confidence_mean"]),
            "long_pred_counts": self._action_counts(long_pred.tolist(), labels),
            "short_pred_counts": self._action_counts(short_pred.tolist(), labels),
            "long_target_counts": self._action_counts(long_targets.tolist(), labels),
            "short_target_counts": self._action_counts(short_targets.tolist(), labels),
            "long_accuracy_pred": self._rate(np.sum(long_pred == long_targets), len(long_targets)),
            "short_accuracy_pred": self._rate(np.sum(short_pred == short_targets), len(short_targets)),
            "long_class_recall": self._class_recall(long_pred, long_targets, labels),
            "short_class_recall": self._class_recall(short_pred, short_targets, labels),
            "long_score_mean": self._safe_mean(long_score),
            "short_score_mean": self._safe_mean(short_score),
            "long_veto_rate_all": self._rate(np.sum(veto_long), veto_long.size),
            "short_veto_rate_all": self._rate(np.sum(veto_short), veto_short.size),
            "long_veto_rate_candidate": self._rate(np.sum(veto_long & long_candidate), int(np.sum(long_candidate))),
            "short_veto_rate_candidate": self._rate(np.sum(veto_short & short_candidate), int(np.sum(short_candidate))),
            "entry_outcome_bias_abs_mean": self._safe_mean(bias_abs),
            "long_confusion_pred_vs_target": self._confusion_counts(long_pred, long_targets, labels),
            "short_confusion_pred_vs_target": self._confusion_counts(short_pred, short_targets, labels),
        }

    def _management_operational_head_metrics(
        self,
        rollout: RolloutBatch,
        evaluation: Mapping[str, Mapping[str, Any]],
        summary: Mapping[str, Any],
        common: Mapping[str, Any],
    ) -> dict[str, Any]:
        labels = self.management_action_labels
        sampled = rollout.actions["management_operational"].squeeze(0).cpu().numpy().astype(np.int64)
        predicted = np.asarray(evaluation["management_operational"]["predictions"], dtype=np.int64)
        raw_predicted = np.asarray(
            evaluation["management_operational"].get("raw_predictions", []),
            dtype=np.int64,
        )
        targets = rollout.management_operational_targets.squeeze(0).cpu().numpy().astype(np.int64)
        masks = rollout.action_masks["management_operational"].squeeze(0).cpu().numpy().astype(bool)
        valid_target_mask = targets >= 0
        signal_mask = targets > 0
        sampled_close_mask = sampled != 0
        pred_close_mask = predicted != 0
        relevant = valid_target_mask

        return {
            **common,
            "head": "management_operational",
            "loss": float(summary.get("loss_management_operational", 0.0)),
            "coef_effective": float(summary.get("management_operational_coef_effective", 0.0)),
            "entropy_mean": float(evaluation["management_operational"]["entropy_mean"]),
            "confidence_mean": float(evaluation["management_operational"]["confidence_mean"]),
            "raw_entropy_mean": float(evaluation["management_operational"].get("raw_entropy_mean", 0.0)),
            "raw_confidence_mean": float(evaluation["management_operational"].get("raw_confidence_mean", 0.0)),
            "sampled_action_counts": self._action_counts(sampled.tolist(), labels),
            "pred_action_counts": self._action_counts(predicted.tolist(), labels),
            "raw_pred_action_counts": self._action_counts(raw_predicted.tolist(), labels),
            "target_counts": self._action_counts(targets[relevant].tolist(), labels),
            "accuracy_sampled": self._rate(np.sum(sampled[relevant] == targets[relevant]), int(np.sum(relevant))),
            "accuracy_pred": self._rate(np.sum(predicted[relevant] == targets[relevant]), int(np.sum(relevant))),
            "close_signal_steps": int(np.sum(signal_mask)),
            "sampled_close_steps": int(np.sum(sampled_close_mask)),
            "pred_close_steps": int(np.sum(pred_close_mask)),
            "capture_rate_sampled": self._rate(np.sum(sampled[signal_mask] == targets[signal_mask]), int(np.sum(signal_mask))),
            "capture_rate_pred": self._rate(np.sum(predicted[signal_mask] == targets[signal_mask]), int(np.sum(signal_mask))),
            "false_close_rate_sampled": self._rate(np.sum(sampled_close_mask & ~signal_mask), int(np.sum(sampled_close_mask))),
            "false_close_rate_pred": self._rate(np.sum(pred_close_mask & ~signal_mask), int(np.sum(pred_close_mask))),
            "mask_close_pos1_rate": self._rate(np.sum(masks[:, 1]), masks.shape[0]),
            "mask_close_pos2_rate": self._rate(np.sum(masks[:, 2]), masks.shape[0]),
            "confusion_pred_vs_target": self._confusion_counts(predicted[relevant], targets[relevant], labels),
        }

    def _management_semantic_head_metrics(
        self,
        rollout: RolloutBatch,
        evaluation: Mapping[str, Mapping[str, Any]],
        summary: Mapping[str, Any],
        common: Mapping[str, Any],
    ) -> dict[str, Any]:
        labels = tuple(self.env.metadata["labels"]["management_semantic"])
        sampled_op = rollout.actions["management_operational"].squeeze(0).cpu().numpy().astype(np.int64)
        sampled = rollout.actions["management_semantic"].squeeze(0).cpu().numpy().astype(np.int64)
        predicted = np.asarray(evaluation["management_semantic"]["predictions"], dtype=np.int64)
        raw_predicted = np.asarray(evaluation["management_semantic"].get("raw_predictions", []), dtype=np.int64)
        targets = rollout.management_semantic_targets.squeeze(0).cpu().numpy().astype(np.int64)
        masks = rollout.action_masks["management_semantic"].squeeze(0).cpu().numpy().astype(bool)
        valid_target_mask = targets >= 0
        signal_mask = valid_target_mask
        acted_mask = (sampled_op != 0) & valid_target_mask

        return {
            **common,
            "head": "management_semantic",
            "loss": float(summary.get("loss_management_semantic", 0.0)),
            "coef_effective": float(summary.get("management_semantic_coef_effective", 0.0)),
            "entropy_mean": float(evaluation["management_semantic"]["entropy_mean"]),
            "confidence_mean": float(evaluation["management_semantic"]["confidence_mean"]),
            "raw_entropy_mean": float(evaluation["management_semantic"].get("raw_entropy_mean", 0.0)),
            "raw_confidence_mean": float(evaluation["management_semantic"].get("raw_confidence_mean", 0.0)),
            "signal_steps": int(np.sum(signal_mask)),
            "acted_steps": int(np.sum(acted_mask)),
            "sampled_action_counts_on_signal": self._action_counts(sampled[signal_mask].tolist(), labels),
            "pred_action_counts_on_signal": self._action_counts(predicted[signal_mask].tolist(), labels),
            "raw_pred_action_counts_on_signal": self._action_counts(raw_predicted[signal_mask].tolist(), labels),
            "target_counts_on_signal": self._action_counts(targets[signal_mask].tolist(), labels),
            "accuracy_sampled_on_signal": self._rate(np.sum(sampled[signal_mask] == targets[signal_mask]), int(np.sum(signal_mask))),
            "accuracy_pred_on_signal": self._rate(np.sum(predicted[signal_mask] == targets[signal_mask]), int(np.sum(signal_mask))),
            "accuracy_sampled_on_acted": self._rate(np.sum(sampled[acted_mask] == targets[acted_mask]), int(np.sum(acted_mask))),
            "accuracy_pred_on_acted": self._rate(np.sum(predicted[acted_mask] == targets[acted_mask]), int(np.sum(acted_mask))),
            "valid_target_steps": int(np.sum(valid_target_mask)),
            "enabled_rate": self._rate(np.sum(np.sum(masks, axis=1) > 1), masks.shape[0]),
            "confusion_pred_vs_target_on_signal": self._confusion_counts(predicted[signal_mask], targets[signal_mask], labels),
        }

    def _oracle_head_metrics(
        self,
        rollout: RolloutBatch,
        evaluation: Mapping[str, Mapping[str, Any]],
        summary: Mapping[str, Any],
        common: Mapping[str, Any],
    ) -> dict[str, Any]:
        labels = tuple(self.env.metadata["labels"]["oracle"])
        targets_by_horizon = {
            "fast": rollout.oracle_targets_fast.squeeze(0).cpu().numpy().astype(np.int64),
            "mid": rollout.oracle_targets_mid.squeeze(0).cpu().numpy().astype(np.int64),
            "slow": rollout.oracle_targets_slow.squeeze(0).cpu().numpy().astype(np.int64),
        }
        side_targets_by_horizon = {
            "fast": rollout.oracle_side_targets_fast.squeeze(0).cpu().numpy().astype(np.float32),
            "mid": rollout.oracle_side_targets_mid.squeeze(0).cpu().numpy().astype(np.float32),
            "slow": rollout.oracle_side_targets_slow.squeeze(0).cpu().numpy().astype(np.float32),
        }
        entry_actions = rollout.actions["entry_operational"].squeeze(0).cpu().numpy().astype(np.int64)

        payload: dict[str, Any] = {
            **common,
            "head": "oracle",
            "loss": float(summary.get("loss_oracle", 0.0)),
            "warmup_ratio": float(summary.get("oracle_warmup_ratio", 1.0)),
            "coef_effective": float(summary.get("oracle_coef_effective", 0.0)),
            "usage_coef_effective": float(summary.get("oracle_usage_coef_effective", 0.0)),
            "usage_loss": float(summary.get("loss_oracle_usage", 0.0)),
            "agreement_coef_effective": float(summary.get("oracle_agreement_coef_effective", 0.0)),
            "agreement_loss": float(summary.get("loss_oracle_agreement", 0.0)),
        }

        oracle_off = evaluation.get("entry_operational_oracle_off", {})
        residual_off = evaluation.get("entry_operational_oracle_residual_off", {})
        entry_masks = rollout.action_masks["entry_operational"].squeeze(0).cpu().numpy().astype(bool)
        oracle_eligible = entry_masks[:, 0] | entry_masks[:, 2]
        payload["entry_oracle_eligible_rate"] = self._rate(np.sum(oracle_eligible), oracle_eligible.shape[0])
        entry_on = np.asarray(evaluation["entry_operational"].get("raw_predictions", []), dtype=np.int64)
        entry_off = np.asarray(oracle_off.get("raw_predictions", []), dtype=np.int64)
        entry_residual_off = np.asarray(residual_off.get("raw_predictions", []), dtype=np.int64)
        margin_on = np.asarray(evaluation["entry_operational"].get("raw_buy_short_margin", []), dtype=np.float32)
        margin_off = np.asarray(oracle_off.get("raw_buy_short_margin", []), dtype=np.float32)
        margin_residual_off = np.asarray(residual_off.get("raw_buy_short_margin", []), dtype=np.float32)
        eligible_count = int(np.sum(oracle_eligible))
        if entry_on.size and entry_on.shape == entry_off.shape and eligible_count > 0:
            payload["entry_action_change_rate_oracle_off"] = self._rate(
                np.sum(entry_on[oracle_eligible] != entry_off[oracle_eligible]),
                eligible_count,
            )
        else:
            payload["entry_action_change_rate_oracle_off"] = None
        if entry_on.size and entry_on.shape == entry_residual_off.shape and eligible_count > 0:
            payload["entry_action_change_rate_oracle_residual_off"] = self._rate(
                np.sum(entry_on[oracle_eligible] != entry_residual_off[oracle_eligible]),
                eligible_count,
            )
        else:
            payload["entry_action_change_rate_oracle_residual_off"] = None
        if margin_on.size and margin_on.shape == margin_off.shape and eligible_count > 0:
            payload["entry_buy_short_margin_shift_mean"] = self._safe_mean(
                np.abs(margin_on[oracle_eligible] - margin_off[oracle_eligible])
            )
        else:
            payload["entry_buy_short_margin_shift_mean"] = None
        if margin_on.size and margin_on.shape == margin_residual_off.shape and eligible_count > 0:
            payload["entry_oracle_residual_margin_shift_mean"] = self._safe_mean(
                np.abs(margin_on[oracle_eligible] - margin_residual_off[oracle_eligible])
            )
        else:
            payload["entry_oracle_residual_margin_shift_mean"] = None
        bias_abs = np.asarray(evaluation["entry_operational"].get("oracle_entry_bias_abs", []), dtype=np.float32)
        if bias_abs.size and bias_abs.shape[0] == oracle_eligible.shape[0] and eligible_count > 0:
            payload["oracle_entry_bias_abs_mean"] = self._safe_mean(bias_abs[oracle_eligible])
        else:
            payload["oracle_entry_bias_abs_mean"] = None
        residual_abs = np.asarray(evaluation["entry_operational"].get("oracle_entry_residual_abs", []), dtype=np.float32)
        if residual_abs.size and residual_abs.shape[0] == oracle_eligible.shape[0] and eligible_count > 0:
            payload["oracle_entry_residual_abs_mean"] = self._safe_mean(residual_abs[oracle_eligible])
        else:
            payload["oracle_entry_residual_abs_mean"] = None
        oracle_signal = evaluation.get("oracle_signal", {})
        oracle_veto_short = np.asarray(oracle_signal.get("veto_short", []), dtype=bool)
        oracle_veto_long = np.asarray(oracle_signal.get("veto_long", []), dtype=bool)
        oracle_score = np.asarray(oracle_signal.get("directional_score", []), dtype=np.float32)
        short_enabled = entry_masks[:, 0] if entry_masks.ndim == 2 and entry_masks.shape[1] >= 3 else np.zeros_like(oracle_eligible)
        long_enabled = entry_masks[:, 2] if entry_masks.ndim == 2 and entry_masks.shape[1] >= 3 else np.zeros_like(oracle_eligible)
        payload["oracle_veto_short_rate"] = (
            self._rate(np.sum(oracle_veto_short & short_enabled), int(np.sum(short_enabled)))
            if oracle_veto_short.shape == short_enabled.shape
            else None
        )
        payload["oracle_veto_long_rate"] = (
            self._rate(np.sum(oracle_veto_long & long_enabled), int(np.sum(long_enabled)))
            if oracle_veto_long.shape == long_enabled.shape
            else None
        )
        payload["oracle_directional_score_mean_on_eligible"] = (
            self._safe_mean(oracle_score[oracle_eligible])
            if oracle_score.shape == oracle_eligible.shape and eligible_count > 0
            else None
        )
        if oracle_score.shape == oracle_eligible.shape:
            mid_long_band = (
                (oracle_score >= float(self.config.oracle_mid_long_penalty_min_score))
                & (oracle_score < float(self.config.oracle_mid_long_penalty_max_score))
            )
            short_leak_band = (oracle_score > -0.20) & (oracle_score <= -0.15)
            sampled_long = entry_actions == 2
            sampled_short = entry_actions == 0
            payload["oracle_mid_long_band_candidate_count"] = int(np.sum(mid_long_band & long_enabled))
            payload["oracle_mid_long_band_candidate_rate"] = self._rate(
                np.sum(mid_long_band & long_enabled),
                int(np.sum(long_enabled)),
            )
            payload["oracle_mid_long_band_entry_count"] = int(np.sum(mid_long_band & sampled_long))
            payload["oracle_mid_long_band_entry_rate"] = self._rate(
                np.sum(mid_long_band & sampled_long),
                int(np.sum(sampled_long)),
            )
            payload["oracle_short_leak_band_candidate_count"] = int(np.sum(short_leak_band & short_enabled))
            payload["oracle_short_leak_band_candidate_rate"] = self._rate(
                np.sum(short_leak_band & short_enabled),
                int(np.sum(short_enabled)),
            )
            payload["oracle_short_leak_band_entry_count"] = int(np.sum(short_leak_band & sampled_short))
            payload["oracle_short_leak_band_entry_rate"] = self._rate(
                np.sum(short_leak_band & sampled_short),
                int(np.sum(sampled_short)),
            )
        else:
            payload["oracle_mid_long_band_candidate_count"] = 0
            payload["oracle_mid_long_band_candidate_rate"] = None
            payload["oracle_mid_long_band_entry_count"] = 0
            payload["oracle_mid_long_band_entry_rate"] = None
            payload["oracle_short_leak_band_candidate_count"] = 0
            payload["oracle_short_leak_band_candidate_rate"] = None
            payload["oracle_short_leak_band_entry_count"] = 0
            payload["oracle_short_leak_band_entry_rate"] = None

        for horizon_name in ORACLE_HORIZON_NAMES:
            eval_key = f"oracle_{horizon_name}"
            predicted = np.asarray(evaluation[eval_key]["predictions"], dtype=np.int64)
            targets = targets_by_horizon[horizon_name]
            side_targets = side_targets_by_horizon[horizon_name]
            short_prob = np.asarray(evaluation[eval_key].get("short_prob", []), dtype=np.float32)
            long_prob = np.asarray(evaluation[eval_key].get("long_prob", []), dtype=np.float32)
            short_target = side_targets[:, 0] >= 0.5
            long_target = side_targets[:, 1] >= 0.5
            both_target = short_target & long_target
            no_edge_target = ~(short_target | long_target)
            short_pred_binary = short_prob >= float(self.config.oracle_pseudo_label_threshold)
            long_pred_binary = long_prob >= float(self.config.oracle_pseudo_label_threshold)
            pseudo_targets = np.full_like(targets, 1)
            pseudo_targets[short_target & ~long_target] = 0
            pseudo_targets[long_target & ~short_target] = 2
            horizon_payload = {
                "loss_rollout": float(summary.get(f"loss_oracle_rollout_{horizon_name}", 0.0)),
                "loss_aux": float(summary.get(f"loss_oracle_aux_{horizon_name}", 0.0)),
                "loss_total": float(summary.get(f"loss_oracle_{horizon_name}", 0.0)),
                "entropy_mean": float(evaluation[eval_key]["entropy_mean"]),
                "confidence_mean": float(evaluation[eval_key]["confidence_mean"]),
                "objective": "independent_side_bce_v3",
                "short_prob_mean": self._safe_mean(short_prob),
                "long_prob_mean": self._safe_mean(long_prob),
                "short_target_rate": self._rate(np.sum(short_target), len(targets)),
                "long_target_rate": self._rate(np.sum(long_target), len(targets)),
                "both_edge_target_rate": self._rate(np.sum(both_target), len(targets)),
                "no_edge_target_rate": self._rate(np.sum(no_edge_target), len(targets)),
                "short_pred_rate": self._rate(np.sum(short_pred_binary), short_pred_binary.size),
                "long_pred_rate": self._rate(np.sum(long_pred_binary), long_pred_binary.size),
                "short_binary_accuracy": self._rate(np.sum(short_pred_binary == short_target), len(targets)),
                "long_binary_accuracy": self._rate(np.sum(long_pred_binary == long_target), len(targets)),
                "short_edge_recall": self._rate(np.sum(short_pred_binary & short_target), int(np.sum(short_target))),
                "long_edge_recall": self._rate(np.sum(long_pred_binary & long_target), int(np.sum(long_target))),
                "pred_counts": self._action_counts(predicted.tolist(), labels),
                "target_counts": self._action_counts(pseudo_targets.tolist(), labels),
                "legacy_target_counts": self._action_counts(targets.tolist(), labels),
                "accuracy_pred": self._rate(np.sum(predicted == pseudo_targets), len(targets)),
                "class_recall": self._class_recall(predicted, pseudo_targets, labels),
                "confusion_pred_vs_target": self._confusion_counts(predicted, pseudo_targets, labels),
                "entry_dist_on_short": self._action_counts(
                    entry_actions[predicted == 0].tolist(), ENTRY_ACTION_LABELS
                ),
                "entry_dist_on_neutral": self._action_counts(
                    entry_actions[predicted == 1].tolist(), ENTRY_ACTION_LABELS
                ),
                "entry_dist_on_long": self._action_counts(
                    entry_actions[predicted == 2].tolist(), ENTRY_ACTION_LABELS
                ),
                "action_flip_rate_when_pred_changes": self._action_flip_rate(predicted, entry_actions),
            }
            payload[horizon_name] = horizon_payload

        return payload

    @staticmethod
    def _action_flip_rate(oracle_pred: np.ndarray, entry_action: np.ndarray) -> float | None:
        if len(oracle_pred) < 2 or len(entry_action) < 2:
            return None
        oracle_changed = oracle_pred[1:] != oracle_pred[:-1]
        if not np.any(oracle_changed):
            return None
        action_changed = entry_action[1:] != entry_action[:-1]
        return float(np.mean(action_changed[oracle_changed]))

    @staticmethod
    def _rate(numerator: int | float, denominator: int | float) -> float | None:
        if denominator == 0:
            return None
        return float(numerator) / float(denominator)

    @staticmethod
    def _safe_mean(values: np.ndarray) -> float | None:
        if values.size == 0:
            return None
        return float(np.mean(values, dtype=np.float32))

    @staticmethod
    def _confusion_counts(predictions: np.ndarray, targets: np.ndarray, labels: tuple[str, ...] | list[str]) -> dict[str, dict[str, int]]:
        confusion = {str(target): {str(pred): 0 for pred in labels} for target in labels}
        if predictions.size == 0 or targets.size == 0:
            return confusion
        for pred, target in zip(predictions.tolist(), targets.tolist(), strict=False):
            if 0 <= int(target) < len(labels) and 0 <= int(pred) < len(labels):
                confusion[str(labels[int(target)])][str(labels[int(pred)])] += 1
        return confusion

    @staticmethod
    def _class_recall(predictions: np.ndarray, targets: np.ndarray, labels: tuple[str, ...] | list[str]) -> dict[str, float | None]:
        recall: dict[str, float | None] = {}
        for idx, label in enumerate(labels):
            mask = targets == idx
            recall[str(label)] = None if not np.any(mask) else float(np.mean(predictions[mask] == idx))
        return recall

    @staticmethod
    def _set_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _load_step_inputs(
        self,
        obs: Mapping[str, Any],
    ) -> tuple[Tensor, Tensor, Tensor, dict[str, Tensor], Tensor, dict[str, Tensor]]:
        np.copyto(self._step_feature_cpu_slices["market_features"], obs["market_features"])
        np.copyto(self._step_feature_cpu_slices["position_features"], obs["position_features"])
        np.copyto(self._step_feature_cpu_slices["bypass_features"], obs["bypass_features"])
        np.copyto(self._step_feature_cpu_slices["oracle_context_fast"], obs["oracle_context_fast"])
        np.copyto(self._step_feature_cpu_slices["oracle_context_mid"], obs["oracle_context_mid"])
        np.copyto(self._step_feature_cpu_slices["oracle_context_slow"], obs["oracle_context_slow"])
        self._step_feature_buffer[0].copy_(self._step_feature_cpu_tensor, non_blocking=True)
        self._step_episode_start_buffer[0] = bool(obs["episode_start"])
        for name, cpu_slice in self._step_mask_cpu_slices.items():
            np.copyto(cpu_slice, obs["action_masks"][name])
        self._step_mask_flat_buffer[0].copy_(self._step_mask_cpu_tensor, non_blocking=True)
        return (
            self._step_market_buffer,
            self._step_position_buffer,
            self._step_bypass_buffer,
            self._step_oracle_context_buffers,
            self._step_episode_start_buffer,
            self._step_mask_buffers,
        )

    def _normalized_observation(self, observation: Mapping[str, Any], *, update: bool) -> dict[str, Any]:
        return self.obs_normalizer.normalize_observation(observation, update=update)

    def _normalize_oracle_context_array(self, name: str, values: np.ndarray) -> np.ndarray:
        if (
            self.obs_normalizer.config.normalize_oracle_contexts
            and name in self.obs_normalizer.groups
        ):
            return self.obs_normalizer.normalize_array(name, values, update=False)
        return np.asarray(values, dtype=np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Revival with single-env RecurrentPPO.")
    parser.add_argument("--experiment-tag", default="RevivalRun81")
    parser.add_argument("--artifact-root", default="training_artifacts")
    parser.add_argument("--bundle-path", default="data/processed_gold_v1_s7_t16/dataset_bundle.npz")
    parser.add_argument("--metadata-path", default="data/processed_gold_v1_s7_t16/metadata.json")
    parser.add_argument(
        "--policy-init-checkpoint",
        default="",
        help=(
            "Initialize policy weights (and, by default, the observation normalizer) "
            "from a checkpoint while starting global_step, recurrent state and "
            "optimizer from zero. "
            "A valid checkpoint of the current run still takes resume priority."
        ),
    )
    parser.add_argument(
        "--policy-init-load-normalizer",
        dest="policy_init_load_normalizer",
        action="store_true",
        default=True,
        help="Load the source checkpoint normalizer during a policy warm-start (default).",
    )
    parser.add_argument(
        "--policy-init-reset-normalizer",
        dest="policy_init_load_normalizer",
        action="store_false",
        help=(
            "Warm-start policy weights only and initialize normalization from the "
            "current metadata. Resume checkpoints of the current run still restore "
            "their own normalizer."
        ),
    )
    parser.add_argument("--total-timesteps", type=int, default=20_000_000)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--n-steps", "--rollout-steps", dest="n_steps", type=int, default=8_192)
    parser.add_argument("--batch-size", "--minibatch-size", dest="minibatch_size", type=int, default=4_096)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument(
        "--actor-sequence-core",
        default="hybrid_retnet_gru_mambagate",
        choices=[
            "lstm_gru",
            "gru_only",
            "retnet_tiny",
            "retnet_wide",
            "mamba_tiny",
            "mamba_full_local",
            "xlstm",
            "hybrid_mamba_retnet_gru",
            "hybrid_retnet_gru_mambagate",
            "gru_retnet_concat",
        ],
    )
    parser.add_argument("--actor-stem-dim", type=int, default=320)
    parser.add_argument("--actor-lstm-hidden-dim", type=int, default=192)
    parser.add_argument("--actor-gru-hidden-dim", type=int, default=192)
    parser.add_argument("--actor-fusion-dim", type=int, default=224)
    parser.add_argument("--critic-stem-dim", type=int, default=192)
    parser.add_argument("--critic-gru-hidden-dim", type=int, default=128)
    parser.add_argument("--critic-uses-oracle-feature", dest="critic_uses_oracle_feature", action="store_true", default=True)
    parser.add_argument("--no-critic-oracle-feature", dest="critic_uses_oracle_feature", action="store_false")
    parser.add_argument("--head-hidden-dim", type=int, default=160)
    parser.add_argument("--purpose-action-heads", dest="purpose_action_heads_enabled", action="store_true", default=False)
    parser.add_argument("--no-purpose-action-heads", dest="purpose_action_heads_enabled", action="store_false")
    parser.add_argument(
        "--semantic-action-heads",
        dest="semantic_action_heads_enabled",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no-semantic-action-heads",
        dest="semantic_action_heads_enabled",
        action="store_false",
    )
    parser.add_argument(
        "--ppo-operational-actions-only",
        dest="ppo_operational_actions_only",
        action="store_true",
        default=False,
        help="Build PPO ratio/entropy from entry/management operational actions only.",
    )
    parser.add_argument(
        "--ppo-all-action-heads",
        dest="ppo_operational_actions_only",
        action="store_false",
    )
    parser.add_argument(
        "--ppo-active-decision-normalization",
        dest="ppo_active_decision_normalization_enabled",
        action="store_true",
        default=True,
        help=(
            "Normalize PPO advantages, policy loss, entropy, KL and clip fraction only over "
            "steps where at least one PPO action head has multiple legal actions."
        ),
    )
    parser.add_argument(
        "--no-ppo-active-decision-normalization",
        dest="ppo_active_decision_normalization_enabled",
        action="store_false",
    )
    parser.add_argument("--entry-initial-short-bias", type=float, default=-0.85)
    parser.add_argument("--entry-initial-hold-bias", type=float, default=1.35)
    parser.add_argument("--entry-initial-buy-bias", type=float, default=-0.85)
    parser.add_argument("--management-initial-hold-bias", type=float, default=0.65)
    parser.add_argument("--management-initial-close1-bias", type=float, default=-0.25)
    parser.add_argument("--management-initial-close2-bias", type=float, default=-0.25)
    parser.add_argument("--actor-retnet-decay", type=float, default=0.95)
    parser.add_argument("--actor-mamba-decay", type=float, default=0.95)
    parser.add_argument("--actor-mamba-d-state", type=int, default=16)
    parser.add_argument("--actor-mamba-expand", type=int, default=2)
    parser.add_argument("--actor-mamba-conv-kernel", type=int, default=4)
    parser.add_argument("--actor-mamba-dt-min", type=float, default=0.001)
    parser.add_argument("--actor-mamba-dt-max", type=float, default=0.1)
    parser.add_argument("--actor-mamba-dt-init-floor", type=float, default=1e-4)
    parser.add_argument("--actor-xlstm-layers", type=int, default=2)
    parser.add_argument("--actor-xlstm-expansion", type=int, default=2)
    parser.add_argument("--hybrid-branch-hidden-dim", type=int, default=128)
    parser.add_argument("--hybrid-fusion-hidden-dim", type=int, default=192)
    parser.add_argument("--hybrid-mamba-d-state", type=int, default=8)
    parser.add_argument("--hybrid-mamba-expand", type=int, default=1)
    parser.add_argument("--hybrid-mamba-conv-kernel", type=int, default=4)
    parser.add_argument("--hybrid-retnet-decay", type=float, default=0.95)
    parser.add_argument("--hybrid-gate-hidden-dim", type=int, default=128)
    parser.add_argument("--hybrid-gate-state-dim", type=int, default=128)
    parser.add_argument("--hybrid-gate-dt-min", type=float, default=0.001)
    parser.add_argument("--hybrid-gate-dt-max", type=float, default=0.1)
    parser.add_argument("--hybrid-gate-residual-scale", type=float, default=0.25)
    parser.add_argument("--hybrid-gate-min-branch-weight", type=float, default=0.20)
    parser.add_argument("--hybrid-gate-temperature", type=float, default=1.75)
    parser.add_argument("--long-context-drop-gru-prob", type=float, default=0.0)
    parser.add_argument("--long-context-drop-long-prob", type=float, default=0.0)
    parser.add_argument("--sequence-gate-balance-coef", type=float, default=0.08)
    parser.add_argument("--sequence-gate-balance-coef-final", type=float, default=0.08)
    parser.add_argument("--sequence-gate-balance-decay-start-steps", type=int, default=0)
    parser.add_argument("--sequence-gate-balance-decay-end-steps", type=int, default=20_000_000)
    parser.add_argument("--sequence-gate-min-entropy", type=float, default=0.62)
    parser.add_argument("--sequence-gate-min-retnet-weight", type=float, default=0.35)
    parser.add_argument("--entry-uses-position-embedding", dest="entry_uses_position_embedding", action="store_true", default=False)
    parser.add_argument("--no-entry-uses-position-embedding", dest="entry_uses_position_embedding", action="store_false")
    parser.add_argument("--decision-fusion-enabled", dest="decision_fusion_enabled", action="store_true", default=False)
    parser.add_argument("--no-decision-fusion", dest="decision_fusion_enabled", action="store_false")
    parser.add_argument("--decision-fusion-hidden-dim", type=int, default=224)
    parser.add_argument("--oracle-entry-residual-enabled", dest="oracle_entry_residual_enabled", action="store_true", default=False)
    parser.add_argument("--no-oracle-entry-residual", dest="oracle_entry_residual_enabled", action="store_false")
    parser.add_argument("--oracle-entry-residual-hidden-dim", type=int, default=32)
    parser.add_argument("--oracle-entry-residual-cap", type=float, default=0.25)
    parser.add_argument("--update-epochs", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=2.4e-4)
    parser.add_argument("--critic-learning-rate", type=float, default=2.4e-4)
    parser.add_argument("--target-kl", type=float, default=0.030)
    parser.add_argument("--kl-early-stop-enabled", dest="kl_early_stop_enabled", action="store_true", default=True)
    parser.add_argument("--no-kl-early-stop", dest="kl_early_stop_enabled", action="store_false")
    parser.add_argument("--kl-early-stop-multiplier", type=float, default=2.0)
    parser.add_argument("--adaptive-lr-enabled", dest="adaptive_lr_enabled", action="store_true", default=True)
    parser.add_argument("--no-adaptive-lr", dest="adaptive_lr_enabled", action="store_false")
    parser.add_argument("--adaptive-lr-min", type=float, default=1e-5)
    parser.add_argument("--adaptive-lr-max", type=float, default=9.6e-4)
    parser.add_argument("--adaptive-lr-up-factor", type=float, default=1.08)
    parser.add_argument("--adaptive-lr-down-factor", type=float, default=0.70)
    parser.add_argument("--adaptive-lr-low-kl-fraction", type=float, default=0.35)
    parser.add_argument("--adaptive-lr-high-kl-fraction", type=float, default=1.00)
    parser.add_argument("--adaptive-lr-low-clip-fraction", type=float, default=0.06)
    parser.add_argument("--adaptive-lr-high-clip-fraction", type=float, default=0.25)
    parser.add_argument(
        "--adaptive-lr-early-stop-min-active-decisions",
        type=int,
        default=128,
        help=(
            "Minimum active decisions in the triggering minibatch for a KL "
            "early-stop to independently lower actor LR. The safety stop "
            "still applies below this count."
        ),
    )
    parser.add_argument("--gamma", type=float, default=0.997)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.20)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.009)
    parser.add_argument(
        "--entry-choice-entropy-coef",
        type=float,
        default=0.0,
        help="Extra entropy bonus averaged only over states with multiple legal entry actions.",
    )
    parser.add_argument("--oracle-coef", type=float, default=0.09)
    parser.add_argument("--oracle-class-weight-power", type=float, default=1.00)
    parser.add_argument("--oracle-class-weight-min", type=float, default=0.75)
    parser.add_argument("--oracle-class-weight-max", type=float, default=3.00)
    parser.add_argument("--oracle-no-edge-loss-weight", type=float, default=0.18)
    parser.add_argument("--oracle-pseudo-label-threshold", type=float, default=0.50)
    parser.add_argument("--oracle-aux-batch-sequences", type=int, default=8)
    parser.add_argument("--oracle-aux-loss-mix", type=float, default=0.25)
    parser.add_argument("--no-oracle-aux-balance-classes", action="store_true")
    parser.add_argument(
        "--oracle-independent-side-targets-enabled",
        dest="oracle_independent_side_targets_enabled",
        action="store_true",
        default=True,
        help="Run63: train oracle side logits from independent side-edge targets instead of 3-way legacy labels.",
    )
    parser.add_argument(
        "--no-oracle-independent-side-targets",
        dest="oracle_independent_side_targets_enabled",
        action="store_false",
        help="Fallback to Run62 legacy 3-way label mapping for oracle side targets.",
    )
    parser.add_argument("--oracle-horizon-weight-fast", type=float, default=0.15)
    parser.add_argument("--oracle-horizon-weight-mid", type=float, default=0.35)
    parser.add_argument("--oracle-horizon-weight-slow", type=float, default=0.50)
    parser.add_argument("--oracle-warmup-steps", type=int, default=50_000)
    parser.add_argument("--oracle-aux-balance-horizon", type=str, default="rotate", choices=[*ORACLE_HORIZON_NAMES, "rotate"])
    parser.add_argument("--oracle-usage-coef", type=float, default=0.14)
    parser.add_argument("--oracle-agreement-coef", type=float, default=0.06)
    parser.add_argument("--oracle-usage-target-gain", type=float, default=2.75)
    parser.add_argument("--oracle-usage-target-floor", type=float, default=0.03)
    parser.add_argument("--oracle-usage-margin-mix-mid", type=float, default=0.35)
    parser.add_argument("--oracle-usage-margin-mix-slow", type=float, default=0.65)
    parser.add_argument("--oracle-usage-agreement-floor", type=float, default=0.10)
    parser.add_argument("--oracle-prior-strength", type=float, default=2.00)
    parser.add_argument("--oracle-prior-activation-threshold", type=float, default=0.0)
    parser.add_argument("--oracle-prior-fast-weight", type=float, default=0.10)
    parser.add_argument("--oracle-prior-mid-weight", type=float, default=0.35)
    parser.add_argument("--oracle-prior-slow-weight", type=float, default=0.55)
    parser.add_argument("--oracle-prior-signal-gain", type=float, default=6.0)
    parser.add_argument("--oracle-prior-min-strength", type=float, default=0.40)
    parser.add_argument("--oracle-prior-min-activeness", type=float, default=0.35)
    parser.add_argument("--oracle-prior-hold-strength", type=float, default=2.25)
    parser.add_argument("--oracle-prior-opposite-penalty", type=float, default=0.60)
    parser.add_argument("--oracle-weak-long-penalty-enabled", dest="oracle_weak_long_penalty_enabled", action="store_true", default=False)
    parser.add_argument("--no-oracle-weak-long-penalty", dest="oracle_weak_long_penalty_enabled", action="store_false")
    parser.add_argument("--oracle-weak-long-penalty-floor-score", type=float, default=0.03)
    parser.add_argument("--oracle-weak-long-penalty-target-score", type=float, default=0.05)
    parser.add_argument("--oracle-weak-long-buy-penalty", type=float, default=0.45)
    parser.add_argument("--oracle-weak-long-hold-bonus", type=float, default=0.25)
    parser.add_argument("--oracle-mid-long-penalty-enabled", dest="oracle_mid_long_penalty_enabled", action="store_true", default=True)
    parser.add_argument("--no-oracle-mid-long-penalty", dest="oracle_mid_long_penalty_enabled", action="store_false")
    parser.add_argument("--oracle-mid-long-penalty-min-score", type=float, default=0.05)
    parser.add_argument("--oracle-mid-long-penalty-max-score", type=float, default=0.11)
    parser.add_argument("--oracle-mid-long-buy-penalty", type=float, default=0.75)
    parser.add_argument("--oracle-mid-long-hold-bonus", type=float, default=0.45)
    parser.add_argument("--decision-oracle-feature-scale", type=float, default=0.00)
    parser.add_argument("--entry-operational-coef", type=float, default=0.35)
    parser.add_argument("--entry-operational-coef-final", type=float, default=0.14)
    parser.add_argument("--entry-operational-hold-weight", type=float, default=0.30)
    parser.add_argument("--entry-operational-candidate-hold-weight", type=float, default=0.80)
    parser.add_argument("--entry-operational-action-weight", type=float, default=2.50)
    parser.add_argument("--entry-operational-focal-gamma", type=float, default=0.85)
    parser.add_argument("--entry-operational-label-smoothing", type=float, default=0.02)
    parser.add_argument("--entry-split-supervision-enabled", dest="entry_split_supervision_enabled", action="store_true", default=True)
    parser.add_argument("--no-entry-split-supervision", dest="entry_split_supervision_enabled", action="store_false")
    parser.add_argument("--entry-split-use-raw-logits", dest="entry_split_use_raw_logits", action="store_true", default=True)
    parser.add_argument("--no-entry-split-use-raw-logits", dest="entry_split_use_raw_logits", action="store_false")
    parser.add_argument("--entry-gate-action-weight", type=float, default=10.00)
    parser.add_argument("--entry-gate-candidate-hold-weight", type=float, default=0.85)
    parser.add_argument("--entry-gate-dead-hold-weight", type=float, default=0.005)
    parser.add_argument("--entry-gate-dead-hold-mass-cap", type=float, default=0.03)
    parser.add_argument("--entry-gate-outcome-signal-enabled", dest="entry_gate_outcome_signal_enabled", action="store_true", default=True)
    parser.add_argument("--no-entry-gate-outcome-signal", dest="entry_gate_outcome_signal_enabled", action="store_false")
    parser.add_argument("--entry-gate-outcome-weight", type=float, default=2.50)
    parser.add_argument("--entry-side-action-weight", type=float, default=4.00)
    parser.add_argument("--entry-side-single-candidate-weight", type=float, default=0.40)
    parser.add_argument("--entry-side-outcome-weight", type=float, default=0.75)
    parser.add_argument("--entry-side-dense-outcome-enabled", dest="entry_side_dense_outcome_enabled", action="store_true", default=True)
    parser.add_argument("--no-entry-side-dense-outcome", dest="entry_side_dense_outcome_enabled", action="store_false")
    parser.add_argument("--entry-side-dense-outcome-weight", type=float, default=0.35)
    parser.add_argument("--entry-side-loss-weight", type=float, default=0.80)
    parser.add_argument("--entry-side-label-smoothing", type=float, default=0.02)
    parser.add_argument("--entry-semantic-coef", type=float, default=0.08)
    parser.add_argument("--entry-semantic-coef-final", type=float, default=0.04)
    parser.add_argument("--entry-semantic-label-smoothing", type=float, default=0.05)
    parser.add_argument("--entry-outcome-enabled", dest="entry_outcome_enabled", action="store_true", default=False)
    parser.add_argument("--no-entry-outcome", dest="entry_outcome_enabled", action="store_false")
    parser.add_argument("--entry-outcome-coef", type=float, default=0.0)
    parser.add_argument("--entry-outcome-warmup-steps", type=int, default=100_000)
    parser.add_argument("--entry-outcome-class-weight-power", type=float, default=0.75)
    parser.add_argument("--entry-outcome-class-weight-min", type=float, default=0.70)
    parser.add_argument("--entry-outcome-class-weight-max", type=float, default=4.00)
    parser.add_argument("--entry-outcome-prior-strength", type=float, default=0.35)
    parser.add_argument("--entry-outcome-hold-strength", type=float, default=0.20)
    parser.add_argument("--entry-outcome-veto-enabled", dest="entry_outcome_veto_enabled", action="store_true", default=False)
    parser.add_argument("--no-entry-outcome-veto", dest="entry_outcome_veto_enabled", action="store_false")
    parser.add_argument("--entry-outcome-veto-bad-prob", type=float, default=0.68)
    parser.add_argument("--entry-outcome-veto-good-prob", type=float, default=0.18)
    parser.add_argument("--entry-outcome-veto-bad-prob-long", type=float, default=-1.0)
    parser.add_argument("--entry-outcome-veto-good-prob-long", type=float, default=-1.0)
    parser.add_argument("--entry-outcome-veto-bad-prob-short", type=float, default=-1.0)
    parser.add_argument("--entry-outcome-veto-good-prob-short", type=float, default=-1.0)
    parser.add_argument("--entry-outcome-veto-min-scale", type=float, default=0.95)
    parser.add_argument("--oracle-heads-enabled", dest="oracle_heads_enabled", action="store_true", default=True)
    parser.add_argument("--no-oracle-heads", dest="oracle_heads_enabled", action="store_false")
    parser.add_argument("--management-operational-coef", type=float, default=0.55)
    parser.add_argument("--management-operational-coef-final", type=float, default=0.35)
    parser.add_argument("--management-operational-label-smoothing", type=float, default=0.02)
    parser.add_argument("--management-semantic-coef", type=float, default=0.20)
    parser.add_argument("--management-semantic-coef-final", type=float, default=0.06)
    parser.add_argument("--management-semantic-label-smoothing", type=float, default=0.02)
    parser.add_argument("--entry-outcome-coef-final", type=float, default=0.0)
    parser.add_argument("--aux-loss-schedule-enabled", dest="aux_loss_schedule_enabled", action="store_true", default=True)
    parser.add_argument("--no-aux-loss-schedule", dest="aux_loss_schedule_enabled", action="store_false")
    parser.add_argument("--entry-supervision-decay-start-steps", type=int, default=1_000_000)
    parser.add_argument("--entry-supervision-decay-mid-steps", type=int, default=-1)
    parser.add_argument("--entry-operational-coef-mid", type=float, default=-1.0)
    parser.add_argument("--entry-supervision-decay-end-steps", type=int, default=2_000_000)
    parser.add_argument(
        "--entry-supervision-competence-gate",
        dest="entry_supervision_competence_gate_enabled",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--no-entry-supervision-competence-gate",
        dest="entry_supervision_competence_gate_enabled",
        action="store_false",
    )
    parser.add_argument("--entry-supervision-competence-ema-decay", type=float, default=0.90)
    parser.add_argument("--entry-supervision-min-candidate-action-rate", type=float, default=0.02)
    parser.add_argument("--entry-supervision-min-advantage-margin", type=float, default=0.0)
    parser.add_argument("--entry-supervision-rescue-coef-ratio", type=float, default=0.025)
    parser.add_argument(
        "--entry-supervision-rescue-max-coef-ratio",
        type=float,
        default=-1.0,
        help=(
            "Optional upper bound for proportional entry-supervision rescue. "
            "Negative preserves the legacy fixed rescue ratio."
        ),
    )
    parser.add_argument("--entry-supervision-max-zero-rollouts", type=int, default=3)
    parser.add_argument(
        "--entry-supervision-release-patience-updates",
        type=int,
        default=0,
        help=(
            "Consecutive competent updates required to permanently release "
            "entry rescue. Zero preserves legacy reactivation behavior."
        ),
    )
    parser.add_argument(
        "--entry-supervision-rescue-end-steps",
        type=int,
        default=-1,
        help=(
            "Hard global-step deadline that permanently releases entry "
            "rescue. Negative disables the deadline."
        ),
    )
    parser.add_argument("--management-supervision-decay-start-steps", type=int, default=1_000_000)
    parser.add_argument("--management-supervision-decay-mid-steps", type=int, default=-1)
    parser.add_argument("--management-operational-coef-mid", type=float, default=-1.0)
    parser.add_argument("--management-supervision-decay-end-steps", type=int, default=3_000_000)
    parser.add_argument("--entry-outcome-growth-start-steps", type=int, default=0)
    parser.add_argument("--entry-outcome-growth-end-steps", type=int, default=2_000_000)
    parser.add_argument(
        "--late-continuation-aux-enabled",
        dest="late_continuation_aux_enabled",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--no-late-continuation-aux",
        dest="late_continuation_aux_enabled",
        action="store_false",
    )
    parser.add_argument("--late-continuation-coef", type=float, default=0.0)
    parser.add_argument("--late-continuation-coef-final", type=float, default=0.0)
    parser.add_argument("--late-continuation-growth-start-steps", type=int, default=0)
    parser.add_argument("--late-continuation-growth-end-steps", type=int, default=1_000_000)
    parser.add_argument("--late-continuation-horizon-bars", type=int, default=180)
    parser.add_argument(
        "--late-continuation-unresolved-is-negative",
        dest="late_continuation_unresolved_is_negative",
        action="store_true",
        default=False,
        help=(
            "For the late-continuation aux label, treat bars that do not hit TP "
            "or SL inside H as negative instead of invalid. Opt-in for dense "
            "Run85-style continuation supervision."
        ),
    )
    parser.add_argument(
        "--late-continuation-ignore-unresolved",
        dest="late_continuation_unresolved_is_negative",
        action="store_false",
    )
    parser.add_argument("--late-continuation-pos-weight-min", type=float, default=0.50)
    parser.add_argument("--late-continuation-pos-weight-max", type=float, default=5.00)
    parser.add_argument(
        "--entry-supervision-apply-advisory-veto-to-targets",
        dest="entry_supervision_apply_advisory_veto_to_targets",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no-entry-supervision-apply-advisory-veto-to-targets",
        dest="entry_supervision_apply_advisory_veto_to_targets",
        action="store_false",
    )
    parser.add_argument("--event-weighted-supervision-enabled", dest="event_weighted_supervision_enabled", action="store_true", default=True)
    parser.add_argument("--no-event-weighted-supervision", dest="event_weighted_supervision_enabled", action="store_false")
    parser.add_argument("--entry-realized-supervision-enabled", dest="entry_realized_supervision_enabled", action="store_true", default=False)
    parser.add_argument("--no-entry-realized-supervision", dest="entry_realized_supervision_enabled", action="store_false")
    parser.add_argument("--entry-realized-loser-weight-floor", type=float, default=0.20)
    parser.add_argument("--entry-operational-passive-hold-mass-cap", type=float, default=0.20)
    parser.add_argument("--semantic-class-balance-power", type=float, default=0.85)
    parser.add_argument("--semantic-class-weight-min", type=float, default=0.35)
    parser.add_argument("--semantic-class-weight-max", type=float, default=4.00)
    parser.add_argument("--management-operational-no-position-hold-weight", type=float, default=0.02)
    parser.add_argument("--management-operational-in-position-hold-weight", type=float, default=0.35)
    parser.add_argument("--management-operational-close-weight", type=float, default=3.00)
    parser.add_argument("--management-operational-passive-hold-mass-cap", type=float, default=0.20)
    parser.add_argument("--management-semantic-no-exit-weight", type=float, default=0.08)
    parser.add_argument("--management-semantic-no-exit-mass-cap", type=float, default=0.25)
    parser.add_argument("--entry-outcome-full-sequence-loss", dest="entry_outcome_full_sequence_loss_enabled", action="store_true", default=True)
    parser.add_argument("--no-entry-outcome-full-sequence-loss", dest="entry_outcome_full_sequence_loss_enabled", action="store_false")
    parser.add_argument("--entry-outcome-non-candidate-weight", type=float, default=0.02)
    parser.add_argument("--entry-outcome-non-candidate-mass-cap", type=float, default=0.15)
    parser.add_argument("--entry-outcome-ranking-coef", type=float, default=0.05)
    parser.add_argument("--entry-outcome-ranking-margin", type=float, default=0.75)
    parser.add_argument("--supervised-confidence-penalty-coef", type=float, default=0.010)
    parser.add_argument("--supervised-confidence-penalty-threshold", type=float, default=0.985)
    parser.add_argument("--entry-confidence-penalty-coef", type=float, default=0.025)
    parser.add_argument("--entry-confidence-penalty-threshold", type=float, default=0.880)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--critic-max-grad-norm", type=float, default=0.5)
    parser.add_argument("--checkpoint-every-steps", type=int, default=25_000)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--log-forward-close-counterfactuals",
        dest="log_forward_close_counterfactuals",
        action="store_true",
        default=True,
        help=(
            "Log diagnostic-only forward MFE/MAE after trade_close. This leaks "
            "future path only into logs, never into training state/reward."
        ),
    )
    parser.add_argument(
        "--no-log-forward-close-counterfactuals",
        dest="log_forward_close_counterfactuals",
        action="store_false",
    )
    parser.add_argument(
        "--forward-close-counterfactual-horizons",
        type=int,
        nargs="+",
        default=[64, 180, 480, 960],
        help="Bars after close to evaluate for management counterfactual diagnostics.",
    )
    parser.add_argument("--env-split", default="train")
    parser.add_argument("--env-episode-max-steps", type=int, default=DEFAULT_EPISODE_MAX_STEPS)
    parser.add_argument(
        "--position-slots",
        type=int,
        default=2,
        help="Concurrent position slots (legacy 2). >2 widens the management action space.",
    )
    parser.add_argument("--trading-day-bars", type=int, default=TRADING_DAY_BARS)
    parser.add_argument("--management-only-episodes-path", default="")
    parser.add_argument("--management-only-cost-points", type=float, default=-1.0)
    parser.add_argument(
        "--management-only-end-on-close",
        dest="management_only_end_on_close",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no-management-only-end-on-close",
        dest="management_only_end_on_close",
        action="store_false",
    )
    parser.add_argument(
        "--management-only-min-manual-close-bars",
        type=int,
        default=0,
        help=(
            "In management-only teacher episodes, hide/reject manual close actions "
            "until the open slot has held at least this many bars. Auto SL/TP and "
            "teacher-horizon closes are unaffected."
        ),
    )
    parser.add_argument(
        "--management-only-side-filter",
        choices=("both", "long", "short"),
        default="both",
        help="Optional side filter for management-only teacher episodes.",
    )
    parser.add_argument(
        "--management-teacher-labels-path",
        default="",
        help=(
            "Optional JSONL of external management targets keyed by "
            "(entry_index, bar_index, side). Used by Run96 SFT-style "
            "management supervision."
        ),
    )
    parser.add_argument(
        "--management-teacher-delta-reward",
        dest="management_teacher_delta_reward_enabled",
        action="store_true",
        default=False,
        help=(
            "Run97: add terminal reward equal to model PnL minus the fixed "
            "management-only teacher PnL, normalized by teacher stop distance."
        ),
    )
    parser.add_argument(
        "--no-management-teacher-delta-reward",
        dest="management_teacher_delta_reward_enabled",
        action="store_false",
    )
    parser.add_argument("--management-teacher-delta-reward-scale", type=float, default=1.0)
    parser.add_argument("--management-teacher-delta-reward-clip", type=float, default=3.0)
    parser.add_argument("--stop-points", type=float, default=7.0)
    parser.add_argument("--target-points", type=float, default=16.0)
    parser.add_argument("--slippage-points", type=float, default=0.0)
    parser.add_argument(
        "--raw-account-zero-spread",
        action="store_true",
        help="Force spread-derived observation channels to zero in train/eval/live.",
    )
    parser.add_argument(
        "--session-breakdown-setup",
        dest="session_breakdown_setup_enabled",
        action="store_true",
        default=False,
        help="Enable the causal local-session opening-range breakdown entry setup.",
    )
    parser.add_argument("--session-breakdown-timezone", default="America/New_York")
    parser.add_argument("--session-breakdown-start-minute", type=int, default=570)
    parser.add_argument("--session-breakdown-range-minutes", type=int, default=30)
    parser.add_argument("--session-breakdown-trade-minutes", type=int, default=120)
    parser.add_argument("--session-breakdown-stop-atr-multiple", type=float, default=2.50)
    parser.add_argument("--session-breakdown-min-stop-points", type=float, default=2.0)
    parser.add_argument(
        "--session-breakdown-target-enabled",
        action="store_true",
        default=False,
        help="Enable the finite target reference as an executable TP barrier.",
    )
    parser.add_argument("--session-breakdown-target-reference-r", type=float, default=1.0)
    parser.add_argument("--session-breakdown-max-hold-bars", type=int, default=18)
    parser.add_argument(
        "--no-session-breakdown-force-close-on-horizon",
        dest="session_breakdown_force_close_on_horizon",
        action="store_false",
        default=True,
    )
    parser.add_argument(
        "--no-session-breakdown-teacher-management-targets",
        dest="session_breakdown_teacher_management_targets",
        action="store_false",
        default=True,
    )
    parser.add_argument(
        "--session-breakdown-reentry",
        dest="session_breakdown_reentry_enabled",
        action="store_true",
        default=False,
        help="Enable the causal post-exit pullback/rebreak tier-B short setup.",
    )
    parser.add_argument("--session-breakdown-reentry-depth-atr", type=float, default=0.50)
    parser.add_argument("--session-breakdown-reentry-end-minutes", type=int, default=210)
    parser.add_argument(
        "--session-breakdown-reentry-wait-bars-after-exit",
        type=int,
        default=3,
    )
    parser.add_argument("--session-breakdown-max-entries-per-day", type=int, default=2)
    parser.add_argument(
        "--session-breakdown-reentry-supervision-weight",
        type=float,
        default=2.50,
    )
    parser.add_argument(
        "--session-breakdown-discovery",
        dest="session_breakdown_discovery_enabled",
        action="store_true",
        default=False,
        help=(
            "Allow short PPO exploration inside a causal NY pressure arm without "
            "turning those bars into positive teacher labels."
        ),
    )
    parser.add_argument("--session-breakdown-discovery-start-minute", type=int, default=480)
    parser.add_argument("--session-breakdown-discovery-end-minute", type=int, default=810)
    parser.add_argument("--session-breakdown-discovery-impulse-bars", type=int, default=3)
    parser.add_argument(
        "--session-breakdown-discovery-impulse-atr-multiple",
        type=float,
        default=0.40,
    )
    parser.add_argument(
        "--session-breakdown-discovery-breakout-lookback-bars",
        type=int,
        default=12,
    )
    parser.add_argument("--session-breakdown-discovery-armed-bars", type=int, default=6)
    parser.add_argument(
        "--session-breakdown-discovery-max-close-location",
        type=float,
        default=0.45,
    )
    parser.add_argument(
        "--session-breakdown-discovery-stop-atr-multiple",
        type=float,
        default=2.0,
    )
    parser.add_argument(
        "--session-breakdown-discovery-max-hold-bars",
        type=int,
        default=15,
    )
    parser.add_argument(
        "--session-breakdown-discovery-max-entries-per-day",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--session-breakdown-discovery-min-entry-gap-bars",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--session-breakdown-max-concurrent-positions",
        type=int,
        choices=(1, 2),
        default=1,
    )
    parser.add_argument(
        "--session-breakdown-source-slot-routing",
        dest="session_breakdown_source_slot_routing_enabled",
        action="store_true",
        help="Reserve slot 1 for Tier A and slot 2 for discovery shorts.",
    )
    parser.add_argument("--regime-envelope-enabled", action="store_true")
    parser.add_argument("--regime-envelope-low-atr-threshold-points", type=float, default=0.5071127414703369)
    parser.add_argument("--regime-envelope-high-atr-threshold-points", type=float, default=0.861054003238678)
    parser.add_argument("--regime-envelope-low-stop-points", type=float, default=7.0)
    parser.add_argument("--regime-envelope-low-target-points", type=float, default=16.0)
    parser.add_argument("--regime-envelope-mid-stop-points", type=float, default=7.0)
    parser.add_argument("--regime-envelope-mid-target-points", type=float, default=16.0)
    parser.add_argument("--regime-envelope-high-stop-points", type=float, default=11.0)
    parser.add_argument("--regime-envelope-high-target-points", type=float, default=18.0)
    parser.add_argument("--barrier-grace-bars", type=int, default=0)
    parser.add_argument("--enforce-max-hold-exit", action="store_true")
    parser.add_argument(
        "--management-long-max-hold-grace",
        dest="management_long_max_hold_grace_enabled",
        action="store_true",
        default=False,
        help=(
            "At max-hold, allow a healthy default-envelope long to continue "
            "for a bounded number of bars. Stop and target stay active."
        ),
    )
    parser.add_argument("--management-long-max-hold-grace-bars", type=int, default=64)
    parser.add_argument(
        "--management-long-max-hold-grace-min-pnl-to-target",
        type=float,
        default=0.10,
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
    parser.add_argument("--defer-episode-truncation-until-flat", action="store_true")
    parser.add_argument(
        "--fixed-post-close-cooldown-bars",
        type=int,
        default=0,
        help=(
            "Minimum slot cooldown applied after every close, in bars. This is an "
            "activity-budget floor layered on top of the existing streak cooldown."
        ),
    )
    parser.add_argument("--management-signal-persistence-bars", type=int, default=6)
    parser.add_argument(
        "--free-management-closes",
        dest="free_management_closes",
        action="store_true",
        default=False,
        help=(
            "Allow the policy to close any open slot without heuristic management "
            "guidance. Useful for swing-PPO runs where SL/TP are hard envelope "
            "limits and management is learned from reward."
        ),
    )
    parser.add_argument(
        "--no-free-management-closes",
        dest="free_management_closes",
        action="store_false",
    )
    parser.add_argument(
        "--management-target-slot-only-mask",
        dest="management_target_slot_only_mask_enabled",
        action="store_true",
        default=False,
        help=(
            "When heuristic management emits a close signal, expose only its "
            "selected slot instead of every open slot."
        ),
    )
    parser.add_argument(
        "--no-management-target-slot-only-mask",
        dest="management_target_slot_only_mask_enabled",
        action="store_false",
    )
    parser.add_argument(
        "--min-manual-close-bars",
        type=int,
        default=0,
        help=(
            "Minimum open-position age before a policy manual close is allowed. "
            "This applies outside management-only episodes as well."
        ),
    )
    parser.add_argument(
        "--management-manual-close-deferral-bars",
        type=int,
        default=0,
        help=(
            "After a valid policy manual-close intent, keep the slot open for this "
            "many additional completed bars before closing at the next open. "
            "Stop, target and max-hold remain active. Zero disables the overlay."
        ),
    )
    parser.add_argument("--management-risk-cut-min-hold-bars", type=int, default=0)
    parser.add_argument(
        "--management-risk-cut-max-pnl-to-stop",
        type=float,
        default=1.0e9,
        help=(
            "Maximum current PnL in stop-R for the volatility/post-gap risk-cut. "
            "Negative values require an adverse trade before the signal can fire."
        ),
    )
    parser.add_argument(
        "--management-risk-cut-min-atr-to-stop",
        type=float,
        default=1.50,
    )
    parser.add_argument(
        "--ignore-semantic-reward-signals",
        dest="ignore_semantic_reward_signals",
        action="store_true",
        default=False,
        help=(
            "Ignore entry/management semantic match and no_edge penalties in the "
            "reward. Use when teacher labels are neutralized and PPO should learn "
            "from trade PnL instead of semantic targets."
        ),
    )
    parser.add_argument(
        "--use-semantic-reward-signals",
        dest="ignore_semantic_reward_signals",
        action="store_false",
    )
    parser.add_argument("--management-take-profit-min-hold-bars", type=int, default=34)
    parser.add_argument("--management-take-profit-hard-pnl-to-target", type=float, default=0.92)
    parser.add_argument("--management-take-profit-soft-pnl-to-target", type=float, default=0.66)
    parser.add_argument("--management-take-profit-soft-mfe-to-target", type=float, default=0.82)
    parser.add_argument("--management-take-profit-retrace-fraction", type=float, default=0.64)
    parser.add_argument("--management-regime-flip-min-hold-bars", type=int, default=34)
    parser.add_argument("--management-regime-flip-min-pnl-to-target", type=float, default=0.50)
    parser.add_argument("--management-regime-flip-min-mfe-to-target", type=float, default=0.62)
    parser.add_argument(
        "--management-giveback-min-hold-bars",
        type=int,
        default=180,
        help=(
            "Run18 D2: minimum hold (bars) before the late-stop giveback gate "
            "is allowed to trigger regime_flip with subtype=giveback_close."
        ),
    )
    parser.add_argument(
        "--management-giveback-min-mfe-to-target",
        type=float,
        default=0.30,
        help=(
            "Run18 D2: minimum MFE / TP ratio for the giveback gate. Default "
            "0.30 (=> ~9.6 pts on TP=32) sized from the late_over_480 stop bucket."
        ),
    )
    parser.add_argument(
        "--management-giveback-max-pnl-to-mfe",
        type=float,
        default=0.30,
        help=(
            "Run18 D2: max retained MFE ratio (current pnl / mfe) for the "
            "giveback gate. Default 0.30 means 70%%+ of MFE has been given back."
        ),
    )
    parser.add_argument(
        "--management-giveback-dry-run",
        dest="management_giveback_dry_run",
        action="store_true",
        default=True,
        help=(
            "Run19: keep the giveback gate diagnostic-only. When set, the gate "
            "increments slot counters and logs giveback_would_fire_* on close "
            "but never closes, never sets subtype, never affects supervision."
        ),
    )
    parser.add_argument(
        "--no-management-giveback-dry-run",
        dest="management_giveback_dry_run",
        action="store_false",
        help="Reactivate the giveback gate operationally (Run18 behavior).",
    )
    parser.add_argument(
        "--sft-late-giveback-enabled",
        dest="sft_late_giveback_enabled",
        action="store_true",
        default=True,
        help="Run27: enable SFT late-giveback scoring on eligible open trades.",
    )
    parser.add_argument(
        "--no-sft-late-giveback",
        dest="sft_late_giveback_enabled",
        action="store_false",
        help="Disable SFT late-giveback scoring.",
    )
    parser.add_argument(
        "--sft-late-giveback-checkpoint",
        default="training_artifacts/SFTLateGivebackProbe1/sft_late_giveback.pt",
    )
    parser.add_argument("--sft-late-giveback-device", default="cpu")
    parser.add_argument("--sft-late-giveback-score-threshold", type=float, default=0.9974)
    parser.add_argument(
        "--sft-late-giveback-operational",
        dest="sft_late_giveback_operational",
        action="store_true",
        default=False,
        help=(
            "Allow the first high-confidence SFT threshold crossing to request a "
            "take_profit close with subtype=sft_late_giveback_cut. Default OFF in Run37."
        ),
    )
    parser.add_argument(
        "--no-sft-late-giveback-operational",
        dest="sft_late_giveback_operational",
        action="store_false",
        help="Keep SFT late-giveback scoring diagnostic-only.",
    )
    parser.add_argument(
        "--management-win-guard-enabled",
        dest="management_win_guard_enabled",
        action="store_true",
        default=True,
        help=(
            "Run23: enable conservative positive-PnL win guard. It closes as "
            "take_profit only after meaningful MFE, retrace, and adverse pressure."
        ),
    )
    parser.add_argument(
        "--no-management-win-guard",
        dest="management_win_guard_enabled",
        action="store_false",
        help="Disable the Run23 conservative win guard.",
    )
    parser.add_argument("--management-win-guard-min-hold-bars", type=int, default=180)
    parser.add_argument("--management-win-guard-min-mfe-to-target", type=float, default=0.58)
    parser.add_argument("--management-win-guard-min-pnl-to-target", type=float, default=0.34)
    parser.add_argument("--management-win-guard-max-pnl-to-mfe", type=float, default=0.45)
    parser.add_argument("--management-win-guard-adverse-pressure", type=float, default=0.10)
    parser.add_argument(
        "--oracle-disagree-veto-enabled",
        dest="oracle_disagree_veto_enabled",
        action="store_true",
        default=True,
        help=(
            "Enable the oracle side-edge disagree veto. Run56 uses "
            "short_edge/no_edge/long_edge targets and requires a positive "
            "edge margin before masking a side."
        ),
    )
    parser.add_argument(
        "--no-oracle-disagree-veto",
        dest="oracle_disagree_veto_enabled",
        action="store_false",
        help="Disable the oracle disagree veto (Run19 / earlier behavior).",
    )
    parser.add_argument(
        "--oracle-disagree-veto-threshold",
        type=float,
        default=0.05,
        help=(
            "Run20 M1: ``oracle_directional_score`` magnitude required to "
            "trigger the veto. Default 0.05. Used as fallback when the "
            "per-side thresholds below stay at the sentinel -1.0."
        ),
    )
    parser.add_argument(
        "--oracle-disagree-veto-threshold-short",
        type=float,
        default=-0.20,
        help=(
            "Run77: per-side edge threshold for short. Short is blocked "
            "when ``oracle_directional_score >= this`` (long_edge signal). "
            "Set exactly -1.0 to fall back to the symmetric threshold."
        ),
    )
    parser.add_argument(
        "--oracle-disagree-veto-threshold-long",
        type=float,
        default=-0.03,
        help=(
            "Run60: per-side edge threshold for long. Long is blocked "
            "when ``oracle_directional_score <= -this`` (short_edge signal)."
        ),
    )
    parser.add_argument(
        "--oracle-short-confirmation-required",
        dest="oracle_short_confirmation_required",
        action="store_true",
        default=False,
        help=(
            "Require confirmed short_edge before a short entry can stay in the "
            "effective entry mask. Default OFF in Run67+; the Run66 replay showed "
            "that score gating plus quality bands was cleaner than probability "
            "confirmation."
        ),
    )
    parser.add_argument(
        "--no-oracle-short-confirmation-required",
        dest="oracle_short_confirmation_required",
        action="store_false",
        help="Disable the short edge confirmation gate.",
    )
    parser.add_argument("--oracle-short-confirmation-max-score", type=float, default=-0.05)
    parser.add_argument("--oracle-short-confirmation-min-prob", type=float, default=0.0)
    parser.add_argument(
        "--oracle-long-confirmation-required",
        dest="oracle_long_confirmation_required",
        action="store_true",
        default=False,
        help=(
            "Require the oracle score to be positive before a long entry "
            "can stay in the effective entry mask. Default OFF in Run67+."
        ),
    )
    parser.add_argument(
        "--no-oracle-long-confirmation-required",
        dest="oracle_long_confirmation_required",
        action="store_false",
        help="Disable long edge confirmation gate.",
    )
    parser.add_argument("--oracle-long-confirmation-min-score", type=float, default=0.03)
    parser.add_argument("--oracle-long-confirmation-min-prob", type=float, default=0.0)
    parser.add_argument("--management-time-decay-min-bars", type=int, default=240)
    parser.add_argument("--management-time-decay-max-abs-pnl-to-stop", type=float, default=0.12)
    parser.add_argument("--management-time-decay-max-mfe-to-target", type=float, default=0.22)
    parser.add_argument(
        "--management-long-activity-exit-enabled",
        dest="management_long_activity_exit_enabled",
        action="store_true",
        default=True,
        help="Run36: close stale positive longs conservatively as take_profit to preserve activity while improving capture.",
    )
    parser.add_argument(
        "--no-management-long-activity-exit",
        dest="management_long_activity_exit_enabled",
        action="store_false",
        help="Disable the Run36 stale-positive-long activity exit.",
    )
    parser.add_argument("--management-long-activity-exit-min-hold-bars", type=int, default=420)
    parser.add_argument("--management-long-activity-exit-min-mfe-to-target", type=float, default=0.34)
    parser.add_argument("--management-long-activity-exit-min-pnl-to-target", type=float, default=0.16)
    parser.add_argument("--management-long-activity-exit-max-pnl-to-mfe", type=float, default=0.52)
    parser.add_argument("--management-long-activity-exit-adverse-pressure", type=float, default=0.08)
    parser.add_argument(
        "--management-long-activity-oracle-agree-min-hold-bars",
        type=int,
        default=540,
        help="Run37: stricter long-activity take-profit hold threshold when the entry oracle agreed with long.",
    )
    parser.add_argument(
        "--management-long-activity-oracle-agree-min-mfe-to-target",
        type=float,
        default=0.42,
        help="Run37: stricter MFE/target threshold for oracle-confirmed long activity exits.",
    )
    parser.add_argument(
        "--management-long-activity-oracle-agree-min-pnl-to-target",
        type=float,
        default=0.22,
        help="Run37: stricter current PnL/target threshold for oracle-confirmed long activity exits.",
    )
    parser.add_argument(
        "--management-long-activity-oracle-agree-max-pnl-to-mfe",
        type=float,
        default=0.40,
        help="Run37: require deeper retrace before closing oracle-confirmed long winners as activity exits.",
    )
    parser.add_argument(
        "--management-long-activity-oracle-agree-adverse-pressure",
        type=float,
        default=0.11,
        help="Run37: stronger adverse-pressure threshold for oracle-confirmed long activity exits.",
    )
    parser.add_argument(
        "--management-tp-extension-enabled",
        dest="management_tp_extension_enabled",
        action="store_true",
        default=False,
        help=(
            "Run78: defer eligible positive win_guard/long_activity take-profit "
            "closes when the winner is still healthy. Protective exits and hard "
            "TP are never deferred."
        ),
    )
    parser.add_argument(
        "--no-management-tp-extension",
        dest="management_tp_extension_enabled",
        action="store_false",
        help="Disable the Run78 selective take-profit extension.",
    )
    parser.add_argument("--management-tp-extension-min-hold-bars", type=int, default=180)
    parser.add_argument("--management-tp-extension-min-mfe-to-target", type=float, default=0.50)
    parser.add_argument("--management-tp-extension-min-pnl-to-target", type=float, default=0.25)
    parser.add_argument("--management-tp-extension-min-retained-mfe", type=float, default=0.60)
    parser.add_argument("--management-tp-extension-max-hold-bars", type=int, default=960)
    parser.add_argument("--entry-quality-floor", type=float, default=0.12)
    parser.add_argument("--entry-long-quality-floor", type=float, default=0.16)
    parser.add_argument(
        "--entry-long-trend-pullback-quality-floor",
        type=float,
        default=0.50,
        help=(
            "Run18 D1: tighter floor applied only when entry_semantic_target=trend_pullback "
            "and side=long. Run17 showed this slice as worst PF leak."
        ),
    )
    parser.add_argument(
        "--entry-long-disabled-semantics",
        nargs="*",
        default=("trend_pullback", "continuation_momentum"),
        help=(
            "Run70+: list of entry semantic labels disabled on the long side. "
            "trend_pullback remains off and continuation_momentum is disabled "
            "again after Run69 showed it as a recurring long-side PF leak. "
            "Pass an empty value to clear."
        ),
    )
    parser.add_argument(
        "--entry-short-disabled-semantics",
        nargs="*",
        default=(),
        help="Run20 M2: list of entry semantic labels disabled on the short side.",
    )
    parser.add_argument(
        "--entry-side-filter",
        choices=("both", "long", "short"),
        default="both",
        help="Restrict operational entries and their supervised target to one side.",
    )
    parser.add_argument(
        "--entry-short-breakout-quality-band-filter",
        dest="entry_short_breakout_quality_band_filter_enabled",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--no-entry-short-breakout-quality-band-filter",
        dest="entry_short_breakout_quality_band_filter_enabled",
        action="store_false",
    )
    parser.add_argument("--entry-short-breakout-quality-reject-low-min", type=float, default=0.42)
    parser.add_argument("--entry-short-breakout-quality-reject-low-max", type=float, default=0.48)
    parser.add_argument("--entry-short-breakout-quality-reject-mid-min", type=float, default=0.538)
    parser.add_argument("--entry-short-breakout-quality-reject-mid-max", type=float, default=0.545)
    parser.add_argument("--entry-short-breakout-quality-reject-high-min", type=float, default=0.557)
    parser.add_argument("--entry-short-breakout-quality-reject-high-max", type=float, default=0.5735)
    parser.add_argument("--entry-short-breakout-quality-reject-top-min", type=float, default=0.582)
    parser.add_argument("--entry-short-breakout-quality-reject-top-max", type=float, default=0.5925)
    parser.add_argument(
        "--entry-long-breakout-quality-band-filter",
        dest="entry_long_breakout_quality_band_filter_enabled",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--no-entry-long-breakout-quality-band-filter",
        dest="entry_long_breakout_quality_band_filter_enabled",
        action="store_false",
    )
    parser.add_argument("--entry-long-breakout-quality-reject-low-min", type=float, default=0.0)
    parser.add_argument("--entry-long-breakout-quality-reject-low-max", type=float, default=0.0)
    parser.add_argument("--entry-long-breakout-quality-reject-mid-min", type=float, default=0.0)
    parser.add_argument("--entry-long-breakout-quality-reject-mid-max", type=float, default=0.0)
    parser.add_argument("--entry-long-breakout-quality-reject-high-min", type=float, default=0.610)
    parser.add_argument("--entry-long-breakout-quality-reject-high-max", type=float, default=0.655)
    parser.add_argument("--entry-long-breakout-quality-reject-top-min", type=float, default=0.0)
    parser.add_argument("--entry-long-breakout-quality-reject-top-max", type=float, default=0.0)
    parser.add_argument(
        "--entry-long-breakout-htf-trend-filter",
        dest="entry_long_breakout_htf_trend_filter_enabled",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--no-entry-long-breakout-htf-trend-filter",
        dest="entry_long_breakout_htf_trend_filter_enabled",
        action="store_false",
    )
    parser.add_argument("--entry-long-breakout-htf-h4-delta-min-points", type=float, default=0.0)
    parser.add_argument("--entry-long-breakout-htf-d1-delta-min-points", type=float, default=0.0)
    parser.add_argument("--entry-long-breakout-htf-sma-gap-min-points", type=float, default=0.0)
    parser.add_argument("--entry-long-breakout-htf-sma-slope-min-points", type=float, default=0.0)
    parser.add_argument("--entry-long-breakout-htf-breakout240-min", type=float, default=0.0)
    parser.add_argument(
        "--entry-long-range-quality-band-filter",
        dest="entry_long_range_quality_band_filter_enabled",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--no-entry-long-range-quality-band-filter",
        dest="entry_long_range_quality_band_filter_enabled",
        action="store_false",
    )
    parser.add_argument("--entry-long-range-quality-reject-low-min", type=float, default=0.160)
    parser.add_argument("--entry-long-range-quality-reject-low-max", type=float, default=0.16265)
    parser.add_argument("--entry-long-range-quality-reject-mid-min", type=float, default=0.1684)
    parser.add_argument("--entry-long-range-quality-reject-mid-max", type=float, default=0.1733)
    parser.add_argument("--entry-short-quality-floor", type=float, default=0.26)
    parser.add_argument("--entry-quality-margin", type=float, default=0.03)
    parser.add_argument("--entry-short-quality-margin", type=float, default=0.08)
    parser.add_argument("--entry-long-regime-bonus-scale", type=float, default=0.08)
    parser.add_argument("--entry-short-regime-penalty-scale", type=float, default=0.12)
    parser.add_argument("--entry-short-early-session-penalty", type=float, default=0.12)
    parser.add_argument(
        "--entry-outcome-target-mode",
        choices=(
            "path_ev",
            "legacy",
            "mfe_mae",
            "first_hit_ev",
            "resolution_matched_path_ev",
            "realized_multi_horizon",
        ),
        default="resolution_matched_path_ev",
    )
    parser.add_argument("--entry-outcome-horizon-bars", type=int, default=960)
    parser.add_argument("--entry-outcome-neutral-ev-band-points", type=float, default=0.25)
    parser.add_argument("--entry-outcome-good-mfe-to-target", type=float, default=0.55)
    parser.add_argument("--entry-outcome-good-max-mae-to-stop", type=float, default=0.75)
    parser.add_argument("--entry-outcome-bad-max-mfe-to-target", type=float, default=0.35)
    parser.add_argument("--entry-outcome-bad-min-mae-to-stop", type=float, default=0.55)
    parser.add_argument("--hard-mask-inactive-entries", action="store_true")
    parser.add_argument("--no-hard-mask-inactive-entries", action="store_true")
    parser.add_argument("--reward-no-edge-entry-penalty", type=float, default=0.04)
    parser.add_argument("--reward-negative-quality-penalty-scale", type=float, default=0.02)
    parser.add_argument("--reward-negative-quality-fixed-penalty", type=float, default=0.01)
    parser.add_argument("--reward-negative-quality-penalty-clip", type=float, default=0.06)
    parser.add_argument("--reward-realized-pnl-scale", type=float, default=0.01)
    parser.add_argument("--reward-unrealized-delta-scale", type=float, default=0.0025)
    parser.add_argument("--reward-equity-delta-mode", action="store_true")
    parser.add_argument("--reward-shift-execution-cost-to-entry", action="store_true")
    parser.add_argument("--reward-equity-delta-scale", type=float, default=0.0025)
    parser.add_argument("--reward-equity-delta-clip", type=float, default=0.08)
    parser.add_argument("--reward-drawdown-scale", type=float, default=0.0015)
    parser.add_argument("--reward-false-manual-close-penalty", type=float, default=0.02)
    parser.add_argument("--reward-churn-penalty-per-event", type=float, default=0.0025)
    parser.add_argument("--reward-auto-target-penalty", type=float, default=0.004)
    parser.add_argument("--reward-auto-stop-penalty", type=float, default=0.015)
    parser.add_argument("--reward-hedge-quality-bonus", type=float, default=0.015)
    parser.add_argument("--reward-hedge-quality-penalty", type=float, default=0.01)
    parser.add_argument("--reward-valid-entry-bonus", type=float, default=0.0)
    parser.add_argument("--reward-missed-entry-opportunity-penalty", type=float, default=0.0)
    parser.add_argument("--reward-positive-quality-bonus-scale", type=float, default=0.008)
    parser.add_argument("--reward-quick-close-penalty", type=float, default=0.005)
    parser.add_argument("--reward-quick-close-min-hold-bars", type=int, default=5)
    parser.add_argument("--reward-winner-target-capture-bonus-scale", type=float, default=0.18)
    parser.add_argument("--reward-winner-target-capture-bonus-clip", type=float, default=0.06)
    parser.add_argument("--reward-low-target-capture-penalty-scale", type=float, default=0.32)
    parser.add_argument("--reward-low-target-capture-threshold", type=float, default=0.82)
    parser.add_argument("--reward-low-mfe-capture-penalty-scale", type=float, default=0.25)
    parser.add_argument("--reward-low-mfe-capture-threshold", type=float, default=0.88)
    parser.add_argument("--reward-premature-winner-retrace-penalty-scale", type=float, default=0.22)
    parser.add_argument("--reward-premature-winner-min-mfe-points", type=float, default=6.0)
    parser.add_argument("--reward-premature-winner-retrace-threshold", type=float, default=0.84)
    parser.add_argument("--reward-short-winner-capture-scale", type=float, default=0.35)
    parser.add_argument("--reward-high-sl-usage-penalty-scale", type=float, default=0.055)
    parser.add_argument("--reward-high-sl-usage-threshold", type=float, default=0.62)
    parser.add_argument("--reward-loser-giveback-penalty-scale", type=float, default=0.060)
    parser.add_argument("--reward-loser-giveback-min-mfe-to-target", type=float, default=0.30)
    parser.add_argument("--reward-loser-giveback-min-sl-usage", type=float, default=0.35)
    parser.add_argument("--reward-capture-penalty-clip", type=float, default=0.075)
    parser.add_argument("--management-operational-focal-gamma", type=float, default=1.5)
    parser.add_argument("--management-operational-class-weight-power", type=float, default=1.0)
    parser.add_argument("--management-operational-class-weight-min", type=float, default=0.50)
    parser.add_argument("--management-operational-class-weight-max", type=float, default=6.0)
    parser.add_argument("--management-operational-hold-weight-cap", type=float, default=0.75)
    parser.add_argument("--management-operational-close-weight-floor", type=float, default=1.50)
    parser.add_argument("--obs-norm-ema-decay", type=float, default=0.999)
    parser.add_argument("--obs-norm-epsilon", type=float, default=1e-5)
    parser.add_argument("--obs-norm-clip-market", type=float, default=8.0)
    parser.add_argument("--obs-norm-clip-position", type=float, default=6.0)
    parser.add_argument("--obs-norm-clip-bypass", type=float, default=6.0)
    parser.add_argument("--obs-norm-clip-oracle-context", type=float, default=6.0)
    parser.add_argument("--obs-norm-oracle-contexts", dest="obs_norm_oracle_contexts", action="store_true", default=True)
    parser.add_argument("--no-obs-norm-oracle-contexts", dest="obs_norm_oracle_contexts", action="store_false")
    parser.add_argument("--no-mixed-precision", action="store_true")
    parser.add_argument("--terminal-update-interval-seconds", type=float, default=0.5)
    parser.add_argument("--terminal-log-every-steps", type=int, default=100)
    parser.add_argument("--process-priority", default="normal", choices=["normal", "above_normal", "high"])
    parser.add_argument("--cpu-affinity-mask", type=lambda value: int(value, 0))
    parser.add_argument(
        "--enable-cudnn-benchmark",
        dest="enable_cudnn_benchmark",
        action="store_true",
        default=False,
        help=(
            "Opt-in: set torch.backends.cudnn.benchmark=True. Default OFF to "
            "preserve default training numerics."
        ),
    )
    parser.add_argument(
        "--enable-tf32",
        dest="enable_tf32",
        action="store_true",
        default=False,
        help=(
            "Opt-in: enable TF32 on matmul and cuDNN. Default OFF to preserve "
            "default training numerics."
        ),
    )
    parser.add_argument(
        "--profile-collect",
        dest="profile_collect",
        action="store_true",
        default=False,
        help=(
            "Opt-in: instrument the collect path with per-category "
            "perf_counter_ns timers and log a breakdown summary every "
            "update. Default OFF -- inactive code path has near-zero "
            "overhead. Diagnostic only; no training semantics change."
        ),
    )
    parser.add_argument("--zero-debug", dest="zero_debug_enabled", action="store_true", default=False)
    parser.add_argument("--no-zero-debug", dest="zero_debug_enabled", action="store_false")
    parser.add_argument("--zero-debug-feature-epsilon", type=float, default=1e-8)
    parser.add_argument("--zero-debug-grad-epsilon", type=float, default=1e-12)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-full-policy-trace", action="store_true")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> RecurrentPPOConfig:
    resume = True
    if args.no_resume:
        resume = False
    elif args.resume:
        resume = True
    if args.num_envs != 1:
        raise ValueError("This trainer currently supports only num_envs=1.")
    if args.n_steps <= 0:
        raise ValueError("n_steps must be > 0.")
    if args.sequence_length <= 0:
        raise ValueError("sequence_length must be > 0.")
    if args.n_steps % args.sequence_length != 0:
        raise ValueError("n_steps must be divisible by sequence_length for recurrent chunking.")
    if args.minibatch_size <= 0 or args.minibatch_size % args.sequence_length != 0:
        raise ValueError("minibatch_size must be > 0 and divisible by sequence_length.")
    if args.minibatch_size > args.n_steps * args.num_envs:
        raise ValueError("minibatch_size cannot exceed total rollout batch size.")
    if (args.n_steps * args.num_envs) % args.minibatch_size != 0:
        raise ValueError("total rollout batch size must be divisible by minibatch_size.")
    if args.adaptive_lr_early_stop_min_active_decisions < 0:
        raise ValueError(
            "adaptive_lr_early_stop_min_active_decisions must be >= 0."
        )
    if args.entry_supervision_release_patience_updates < 0:
        raise ValueError(
            "entry_supervision_release_patience_updates must be >= 0."
        )
    if args.entry_supervision_rescue_end_steps < -1:
        raise ValueError(
            "entry_supervision_rescue_end_steps must be -1 or >= 0."
        )
    hard_mask_inactive_entries = True
    if args.no_hard_mask_inactive_entries:
        hard_mask_inactive_entries = False
    if args.hard_mask_inactive_entries:
        hard_mask_inactive_entries = True
    return RecurrentPPOConfig(
        experiment_tag=args.experiment_tag,
        artifact_root=args.artifact_root,
        bundle_path=args.bundle_path,
        metadata_path=args.metadata_path,
        policy_init_checkpoint=args.policy_init_checkpoint,
        policy_init_load_normalizer=bool(args.policy_init_load_normalizer),
        total_timesteps=args.total_timesteps,
        num_envs=args.num_envs,
        n_steps=args.n_steps,
        minibatch_size=args.minibatch_size,
        sequence_length=args.sequence_length,
        actor_sequence_core=args.actor_sequence_core,
        actor_stem_dim=args.actor_stem_dim,
        actor_lstm_hidden_dim=args.actor_lstm_hidden_dim,
        actor_gru_hidden_dim=args.actor_gru_hidden_dim,
        actor_fusion_dim=args.actor_fusion_dim,
        critic_stem_dim=args.critic_stem_dim,
        critic_gru_hidden_dim=args.critic_gru_hidden_dim,
        critic_uses_oracle_feature=args.critic_uses_oracle_feature,
        head_hidden_dim=args.head_hidden_dim,
        purpose_action_heads_enabled=args.purpose_action_heads_enabled,
        semantic_action_heads_enabled=args.semantic_action_heads_enabled,
        ppo_operational_actions_only=args.ppo_operational_actions_only,
        ppo_active_decision_normalization_enabled=args.ppo_active_decision_normalization_enabled,
        entry_initial_short_bias=args.entry_initial_short_bias,
        entry_initial_hold_bias=args.entry_initial_hold_bias,
        entry_initial_buy_bias=args.entry_initial_buy_bias,
        management_initial_hold_bias=args.management_initial_hold_bias,
        management_initial_close1_bias=args.management_initial_close1_bias,
        management_initial_close2_bias=args.management_initial_close2_bias,
        actor_retnet_decay=args.actor_retnet_decay,
        actor_mamba_decay=args.actor_mamba_decay,
        actor_mamba_d_state=args.actor_mamba_d_state,
        actor_mamba_expand=args.actor_mamba_expand,
        actor_mamba_conv_kernel=args.actor_mamba_conv_kernel,
        actor_mamba_dt_min=args.actor_mamba_dt_min,
        actor_mamba_dt_max=args.actor_mamba_dt_max,
        actor_mamba_dt_init_floor=args.actor_mamba_dt_init_floor,
        actor_xlstm_layers=args.actor_xlstm_layers,
        actor_xlstm_expansion=args.actor_xlstm_expansion,
        hybrid_branch_hidden_dim=args.hybrid_branch_hidden_dim,
        hybrid_fusion_hidden_dim=args.hybrid_fusion_hidden_dim,
        hybrid_mamba_d_state=args.hybrid_mamba_d_state,
        hybrid_mamba_expand=args.hybrid_mamba_expand,
        hybrid_mamba_conv_kernel=args.hybrid_mamba_conv_kernel,
        hybrid_retnet_decay=args.hybrid_retnet_decay,
        hybrid_gate_hidden_dim=args.hybrid_gate_hidden_dim,
        hybrid_gate_state_dim=args.hybrid_gate_state_dim,
        hybrid_gate_dt_min=args.hybrid_gate_dt_min,
        hybrid_gate_dt_max=args.hybrid_gate_dt_max,
        hybrid_gate_residual_scale=args.hybrid_gate_residual_scale,
        hybrid_gate_min_branch_weight=args.hybrid_gate_min_branch_weight,
        hybrid_gate_temperature=args.hybrid_gate_temperature,
        long_context_drop_gru_prob=args.long_context_drop_gru_prob,
        long_context_drop_long_prob=args.long_context_drop_long_prob,
        sequence_gate_balance_coef=args.sequence_gate_balance_coef,
        sequence_gate_balance_coef_final=args.sequence_gate_balance_coef_final,
        sequence_gate_balance_decay_start_steps=args.sequence_gate_balance_decay_start_steps,
        sequence_gate_balance_decay_end_steps=args.sequence_gate_balance_decay_end_steps,
        sequence_gate_min_entropy=args.sequence_gate_min_entropy,
        sequence_gate_min_retnet_weight=args.sequence_gate_min_retnet_weight,
        entry_uses_position_embedding=args.entry_uses_position_embedding,
        decision_fusion_enabled=args.decision_fusion_enabled,
        decision_fusion_hidden_dim=args.decision_fusion_hidden_dim,
        oracle_entry_residual_enabled=args.oracle_entry_residual_enabled,
        oracle_entry_residual_hidden_dim=args.oracle_entry_residual_hidden_dim,
        oracle_entry_residual_cap=args.oracle_entry_residual_cap,
        update_epochs=args.update_epochs,
        learning_rate=args.learning_rate,
        critic_learning_rate=args.critic_learning_rate,
        target_kl=args.target_kl,
        kl_early_stop_enabled=args.kl_early_stop_enabled,
        kl_early_stop_multiplier=args.kl_early_stop_multiplier,
        adaptive_lr_enabled=args.adaptive_lr_enabled,
        adaptive_lr_min=args.adaptive_lr_min,
        adaptive_lr_max=args.adaptive_lr_max,
        adaptive_lr_up_factor=args.adaptive_lr_up_factor,
        adaptive_lr_down_factor=args.adaptive_lr_down_factor,
        adaptive_lr_low_kl_fraction=args.adaptive_lr_low_kl_fraction,
        adaptive_lr_high_kl_fraction=args.adaptive_lr_high_kl_fraction,
        adaptive_lr_low_clip_fraction=args.adaptive_lr_low_clip_fraction,
        adaptive_lr_high_clip_fraction=args.adaptive_lr_high_clip_fraction,
        adaptive_lr_early_stop_min_active_decisions=(
            args.adaptive_lr_early_stop_min_active_decisions
        ),
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        value_coef=args.value_coef,
        entropy_coef=args.entropy_coef,
        entry_choice_entropy_coef=args.entry_choice_entropy_coef,
        oracle_coef=args.oracle_coef,
        oracle_class_weight_power=args.oracle_class_weight_power,
        oracle_class_weight_min=args.oracle_class_weight_min,
        oracle_class_weight_max=args.oracle_class_weight_max,
        oracle_no_edge_loss_weight=args.oracle_no_edge_loss_weight,
        oracle_pseudo_label_threshold=args.oracle_pseudo_label_threshold,
        oracle_aux_batch_sequences=args.oracle_aux_batch_sequences,
        oracle_aux_loss_mix=args.oracle_aux_loss_mix,
        oracle_aux_balance_classes=not args.no_oracle_aux_balance_classes,
        oracle_independent_side_targets_enabled=args.oracle_independent_side_targets_enabled,
        oracle_horizon_weight_fast=args.oracle_horizon_weight_fast,
        oracle_horizon_weight_mid=args.oracle_horizon_weight_mid,
        oracle_horizon_weight_slow=args.oracle_horizon_weight_slow,
        oracle_warmup_steps=args.oracle_warmup_steps,
        oracle_aux_balance_horizon=args.oracle_aux_balance_horizon,
        oracle_usage_coef=args.oracle_usage_coef,
        oracle_agreement_coef=args.oracle_agreement_coef,
        oracle_usage_target_gain=args.oracle_usage_target_gain,
        oracle_usage_target_floor=args.oracle_usage_target_floor,
        oracle_usage_margin_mix_mid=args.oracle_usage_margin_mix_mid,
        oracle_usage_margin_mix_slow=args.oracle_usage_margin_mix_slow,
        oracle_usage_agreement_floor=args.oracle_usage_agreement_floor,
        oracle_prior_strength=args.oracle_prior_strength,
        oracle_prior_activation_threshold=args.oracle_prior_activation_threshold,
        oracle_prior_fast_weight=args.oracle_prior_fast_weight,
        oracle_prior_mid_weight=args.oracle_prior_mid_weight,
        oracle_prior_slow_weight=args.oracle_prior_slow_weight,
        oracle_prior_signal_gain=args.oracle_prior_signal_gain,
        oracle_prior_min_strength=args.oracle_prior_min_strength,
        oracle_prior_min_activeness=args.oracle_prior_min_activeness,
        oracle_prior_hold_strength=args.oracle_prior_hold_strength,
        oracle_prior_opposite_penalty=args.oracle_prior_opposite_penalty,
        oracle_weak_long_penalty_enabled=args.oracle_weak_long_penalty_enabled,
        oracle_weak_long_penalty_floor_score=args.oracle_weak_long_penalty_floor_score,
        oracle_weak_long_penalty_target_score=args.oracle_weak_long_penalty_target_score,
        oracle_weak_long_buy_penalty=args.oracle_weak_long_buy_penalty,
        oracle_weak_long_hold_bonus=args.oracle_weak_long_hold_bonus,
        oracle_mid_long_penalty_enabled=args.oracle_mid_long_penalty_enabled,
        oracle_mid_long_penalty_min_score=args.oracle_mid_long_penalty_min_score,
        oracle_mid_long_penalty_max_score=args.oracle_mid_long_penalty_max_score,
        oracle_mid_long_buy_penalty=args.oracle_mid_long_buy_penalty,
        oracle_mid_long_hold_bonus=args.oracle_mid_long_hold_bonus,
        decision_oracle_feature_scale=args.decision_oracle_feature_scale,
        entry_operational_coef=args.entry_operational_coef,
        entry_operational_coef_final=args.entry_operational_coef_final,
        entry_operational_hold_weight=args.entry_operational_hold_weight,
        entry_operational_candidate_hold_weight=args.entry_operational_candidate_hold_weight,
        entry_operational_action_weight=args.entry_operational_action_weight,
        entry_operational_focal_gamma=args.entry_operational_focal_gamma,
        entry_operational_label_smoothing=args.entry_operational_label_smoothing,
        entry_split_supervision_enabled=args.entry_split_supervision_enabled,
        entry_split_use_raw_logits=args.entry_split_use_raw_logits,
        entry_gate_action_weight=args.entry_gate_action_weight,
        entry_gate_candidate_hold_weight=args.entry_gate_candidate_hold_weight,
        entry_gate_dead_hold_weight=args.entry_gate_dead_hold_weight,
        entry_gate_dead_hold_mass_cap=args.entry_gate_dead_hold_mass_cap,
        entry_gate_outcome_signal_enabled=args.entry_gate_outcome_signal_enabled,
        entry_gate_outcome_weight=args.entry_gate_outcome_weight,
        entry_side_action_weight=args.entry_side_action_weight,
        entry_side_single_candidate_weight=args.entry_side_single_candidate_weight,
        entry_side_outcome_weight=args.entry_side_outcome_weight,
        entry_side_dense_outcome_enabled=args.entry_side_dense_outcome_enabled,
        entry_side_dense_outcome_weight=args.entry_side_dense_outcome_weight,
        entry_side_loss_weight=args.entry_side_loss_weight,
        entry_side_label_smoothing=args.entry_side_label_smoothing,
        entry_semantic_coef=args.entry_semantic_coef,
        entry_semantic_coef_final=args.entry_semantic_coef_final,
        entry_semantic_label_smoothing=args.entry_semantic_label_smoothing,
        entry_outcome_enabled=args.entry_outcome_enabled,
        entry_outcome_coef=args.entry_outcome_coef,
        entry_outcome_warmup_steps=args.entry_outcome_warmup_steps,
        entry_outcome_class_weight_power=args.entry_outcome_class_weight_power,
        entry_outcome_class_weight_min=args.entry_outcome_class_weight_min,
        entry_outcome_class_weight_max=args.entry_outcome_class_weight_max,
        entry_outcome_prior_strength=args.entry_outcome_prior_strength,
        entry_outcome_hold_strength=args.entry_outcome_hold_strength,
        entry_outcome_veto_enabled=args.entry_outcome_veto_enabled,
        entry_outcome_veto_bad_prob=args.entry_outcome_veto_bad_prob,
        entry_outcome_veto_good_prob=args.entry_outcome_veto_good_prob,
        entry_outcome_veto_bad_prob_long=args.entry_outcome_veto_bad_prob_long,
        entry_outcome_veto_good_prob_long=args.entry_outcome_veto_good_prob_long,
        entry_outcome_veto_bad_prob_short=args.entry_outcome_veto_bad_prob_short,
        entry_outcome_veto_good_prob_short=args.entry_outcome_veto_good_prob_short,
        entry_outcome_veto_min_scale=args.entry_outcome_veto_min_scale,
        oracle_heads_enabled=args.oracle_heads_enabled,
        management_operational_coef=args.management_operational_coef,
        management_operational_coef_final=args.management_operational_coef_final,
        management_operational_label_smoothing=args.management_operational_label_smoothing,
        management_semantic_coef=args.management_semantic_coef,
        management_semantic_coef_final=args.management_semantic_coef_final,
        management_semantic_label_smoothing=args.management_semantic_label_smoothing,
        entry_outcome_coef_final=args.entry_outcome_coef_final,
        aux_loss_schedule_enabled=args.aux_loss_schedule_enabled,
        entry_supervision_decay_start_steps=args.entry_supervision_decay_start_steps,
        entry_supervision_decay_mid_steps=args.entry_supervision_decay_mid_steps,
        entry_operational_coef_mid=args.entry_operational_coef_mid,
        entry_supervision_decay_end_steps=args.entry_supervision_decay_end_steps,
        entry_supervision_competence_gate_enabled=args.entry_supervision_competence_gate_enabled,
        entry_supervision_competence_ema_decay=args.entry_supervision_competence_ema_decay,
        entry_supervision_min_candidate_action_rate=args.entry_supervision_min_candidate_action_rate,
        entry_supervision_min_advantage_margin=args.entry_supervision_min_advantage_margin,
        entry_supervision_rescue_coef_ratio=args.entry_supervision_rescue_coef_ratio,
        entry_supervision_rescue_max_coef_ratio=args.entry_supervision_rescue_max_coef_ratio,
        entry_supervision_max_zero_rollouts=args.entry_supervision_max_zero_rollouts,
        entry_supervision_release_patience_updates=(
            args.entry_supervision_release_patience_updates
        ),
        entry_supervision_rescue_end_steps=(
            args.entry_supervision_rescue_end_steps
        ),
        management_supervision_decay_start_steps=args.management_supervision_decay_start_steps,
        management_supervision_decay_mid_steps=args.management_supervision_decay_mid_steps,
        management_operational_coef_mid=args.management_operational_coef_mid,
        management_supervision_decay_end_steps=args.management_supervision_decay_end_steps,
        entry_outcome_growth_start_steps=args.entry_outcome_growth_start_steps,
        entry_outcome_growth_end_steps=args.entry_outcome_growth_end_steps,
        late_continuation_aux_enabled=args.late_continuation_aux_enabled,
        late_continuation_coef=args.late_continuation_coef,
        late_continuation_coef_final=args.late_continuation_coef_final,
        late_continuation_growth_start_steps=args.late_continuation_growth_start_steps,
        late_continuation_growth_end_steps=args.late_continuation_growth_end_steps,
        late_continuation_horizon_bars=args.late_continuation_horizon_bars,
        late_continuation_unresolved_is_negative=args.late_continuation_unresolved_is_negative,
        late_continuation_pos_weight_min=args.late_continuation_pos_weight_min,
        late_continuation_pos_weight_max=args.late_continuation_pos_weight_max,
        entry_supervision_apply_advisory_veto_to_targets=args.entry_supervision_apply_advisory_veto_to_targets,
        event_weighted_supervision_enabled=args.event_weighted_supervision_enabled,
        entry_realized_supervision_enabled=args.entry_realized_supervision_enabled,
        entry_realized_loser_weight_floor=args.entry_realized_loser_weight_floor,
        entry_operational_passive_hold_mass_cap=args.entry_operational_passive_hold_mass_cap,
        semantic_class_balance_power=args.semantic_class_balance_power,
        semantic_class_weight_min=args.semantic_class_weight_min,
        semantic_class_weight_max=args.semantic_class_weight_max,
        management_operational_no_position_hold_weight=args.management_operational_no_position_hold_weight,
        management_operational_in_position_hold_weight=args.management_operational_in_position_hold_weight,
        management_operational_close_weight=args.management_operational_close_weight,
        management_operational_passive_hold_mass_cap=args.management_operational_passive_hold_mass_cap,
        management_semantic_no_exit_weight=args.management_semantic_no_exit_weight,
        management_semantic_no_exit_mass_cap=args.management_semantic_no_exit_mass_cap,
        entry_outcome_full_sequence_loss_enabled=args.entry_outcome_full_sequence_loss_enabled,
        entry_outcome_non_candidate_weight=args.entry_outcome_non_candidate_weight,
        entry_outcome_non_candidate_mass_cap=args.entry_outcome_non_candidate_mass_cap,
        entry_outcome_ranking_coef=args.entry_outcome_ranking_coef,
        entry_outcome_ranking_margin=args.entry_outcome_ranking_margin,
        supervised_confidence_penalty_coef=args.supervised_confidence_penalty_coef,
        supervised_confidence_penalty_threshold=args.supervised_confidence_penalty_threshold,
        entry_confidence_penalty_coef=args.entry_confidence_penalty_coef,
        entry_confidence_penalty_threshold=args.entry_confidence_penalty_threshold,
        max_grad_norm=args.max_grad_norm,
        critic_max_grad_norm=args.critic_max_grad_norm,
        checkpoint_every_steps=args.checkpoint_every_steps,
        device=args.device,
        seed=args.seed,
        resume=resume,
        log_full_policy_trace=not args.no_full_policy_trace,
        log_forward_close_counterfactuals=args.log_forward_close_counterfactuals,
        forward_close_counterfactual_horizons=tuple(args.forward_close_counterfactual_horizons or ()),
        env_split=args.env_split,
        env_episode_max_steps=args.env_episode_max_steps,
        position_slots=args.position_slots,
        trading_day_bars=args.trading_day_bars,
        management_only_episodes_path=args.management_only_episodes_path,
        management_only_cost_points=args.management_only_cost_points,
        management_only_end_on_close=args.management_only_end_on_close,
        management_only_min_manual_close_bars=args.management_only_min_manual_close_bars,
        management_only_side_filter=args.management_only_side_filter,
        management_teacher_labels_path=args.management_teacher_labels_path,
        management_teacher_delta_reward_enabled=args.management_teacher_delta_reward_enabled,
        management_teacher_delta_reward_scale=args.management_teacher_delta_reward_scale,
        management_teacher_delta_reward_clip=args.management_teacher_delta_reward_clip,
        stop_points=args.stop_points,
        target_points=args.target_points,
        slippage_points=args.slippage_points,
        raw_account_zero_spread=bool(args.raw_account_zero_spread),
        session_breakdown_setup_enabled=bool(args.session_breakdown_setup_enabled),
        session_breakdown_timezone=str(args.session_breakdown_timezone),
        session_breakdown_start_minute=args.session_breakdown_start_minute,
        session_breakdown_range_minutes=args.session_breakdown_range_minutes,
        session_breakdown_trade_minutes=args.session_breakdown_trade_minutes,
        session_breakdown_stop_atr_multiple=args.session_breakdown_stop_atr_multiple,
        session_breakdown_min_stop_points=args.session_breakdown_min_stop_points,
        session_breakdown_target_enabled=bool(args.session_breakdown_target_enabled),
        session_breakdown_target_reference_r=args.session_breakdown_target_reference_r,
        session_breakdown_max_hold_bars=args.session_breakdown_max_hold_bars,
        session_breakdown_force_close_on_horizon=bool(
            args.session_breakdown_force_close_on_horizon
        ),
        session_breakdown_teacher_management_targets=bool(
            args.session_breakdown_teacher_management_targets
        ),
        session_breakdown_reentry_enabled=bool(
            args.session_breakdown_reentry_enabled
        ),
        session_breakdown_reentry_depth_atr=(
            args.session_breakdown_reentry_depth_atr
        ),
        session_breakdown_reentry_end_minutes=(
            args.session_breakdown_reentry_end_minutes
        ),
        session_breakdown_reentry_wait_bars_after_exit=(
            args.session_breakdown_reentry_wait_bars_after_exit
        ),
        session_breakdown_max_entries_per_day=(
            args.session_breakdown_max_entries_per_day
        ),
        session_breakdown_reentry_supervision_weight=(
            args.session_breakdown_reentry_supervision_weight
        ),
        session_breakdown_discovery_enabled=bool(
            args.session_breakdown_discovery_enabled
        ),
        session_breakdown_discovery_start_minute=(
            args.session_breakdown_discovery_start_minute
        ),
        session_breakdown_discovery_end_minute=(
            args.session_breakdown_discovery_end_minute
        ),
        session_breakdown_discovery_impulse_bars=(
            args.session_breakdown_discovery_impulse_bars
        ),
        session_breakdown_discovery_impulse_atr_multiple=(
            args.session_breakdown_discovery_impulse_atr_multiple
        ),
        session_breakdown_discovery_breakout_lookback_bars=(
            args.session_breakdown_discovery_breakout_lookback_bars
        ),
        session_breakdown_discovery_armed_bars=(
            args.session_breakdown_discovery_armed_bars
        ),
        session_breakdown_discovery_max_close_location=(
            args.session_breakdown_discovery_max_close_location
        ),
        session_breakdown_discovery_stop_atr_multiple=(
            args.session_breakdown_discovery_stop_atr_multiple
        ),
        session_breakdown_discovery_max_hold_bars=(
            args.session_breakdown_discovery_max_hold_bars
        ),
        session_breakdown_discovery_max_entries_per_day=(
            args.session_breakdown_discovery_max_entries_per_day
        ),
        session_breakdown_discovery_min_entry_gap_bars=(
            args.session_breakdown_discovery_min_entry_gap_bars
        ),
        session_breakdown_max_concurrent_positions=(
            args.session_breakdown_max_concurrent_positions
        ),
        session_breakdown_source_slot_routing_enabled=bool(
            args.session_breakdown_source_slot_routing_enabled
        ),
        regime_envelope_enabled=bool(args.regime_envelope_enabled),
        regime_envelope_low_atr_threshold_points=args.regime_envelope_low_atr_threshold_points,
        regime_envelope_high_atr_threshold_points=args.regime_envelope_high_atr_threshold_points,
        regime_envelope_low_stop_points=args.regime_envelope_low_stop_points,
        regime_envelope_low_target_points=args.regime_envelope_low_target_points,
        regime_envelope_mid_stop_points=args.regime_envelope_mid_stop_points,
        regime_envelope_mid_target_points=args.regime_envelope_mid_target_points,
        regime_envelope_high_stop_points=args.regime_envelope_high_stop_points,
        regime_envelope_high_target_points=args.regime_envelope_high_target_points,
        barrier_grace_bars=args.barrier_grace_bars,
        enforce_max_hold_exit=bool(args.enforce_max_hold_exit),
        management_long_max_hold_grace_enabled=bool(
            args.management_long_max_hold_grace_enabled
        ),
        management_long_max_hold_grace_bars=max(
            int(args.management_long_max_hold_grace_bars),
            0,
        ),
        management_long_max_hold_grace_min_pnl_to_target=float(
            args.management_long_max_hold_grace_min_pnl_to_target
        ),
        management_long_max_hold_grace_min_mfe_to_target=float(
            args.management_long_max_hold_grace_min_mfe_to_target
        ),
        management_long_max_hold_grace_min_retained_mfe=float(
            args.management_long_max_hold_grace_min_retained_mfe
        ),
        defer_episode_truncation_until_flat=bool(args.defer_episode_truncation_until_flat),
        fixed_post_close_cooldown_bars=args.fixed_post_close_cooldown_bars,
        management_signal_persistence_bars=args.management_signal_persistence_bars,
        free_management_closes=args.free_management_closes,
        management_target_slot_only_mask_enabled=(
            args.management_target_slot_only_mask_enabled
        ),
        min_manual_close_bars=args.min_manual_close_bars,
        management_manual_close_deferral_bars=max(
            int(args.management_manual_close_deferral_bars),
            0,
        ),
        ignore_semantic_reward_signals=args.ignore_semantic_reward_signals,
        management_risk_cut_min_hold_bars=args.management_risk_cut_min_hold_bars,
        management_risk_cut_max_pnl_to_stop=args.management_risk_cut_max_pnl_to_stop,
        management_risk_cut_min_atr_to_stop=args.management_risk_cut_min_atr_to_stop,
        management_take_profit_min_hold_bars=args.management_take_profit_min_hold_bars,
        management_take_profit_hard_pnl_to_target=args.management_take_profit_hard_pnl_to_target,
        management_take_profit_soft_pnl_to_target=args.management_take_profit_soft_pnl_to_target,
        management_take_profit_soft_mfe_to_target=args.management_take_profit_soft_mfe_to_target,
        management_take_profit_retrace_fraction=args.management_take_profit_retrace_fraction,
        management_regime_flip_min_hold_bars=args.management_regime_flip_min_hold_bars,
        management_regime_flip_min_pnl_to_target=args.management_regime_flip_min_pnl_to_target,
        management_regime_flip_min_mfe_to_target=args.management_regime_flip_min_mfe_to_target,
        management_giveback_min_hold_bars=args.management_giveback_min_hold_bars,
        management_giveback_min_mfe_to_target=args.management_giveback_min_mfe_to_target,
        management_giveback_max_pnl_to_mfe=args.management_giveback_max_pnl_to_mfe,
        management_giveback_dry_run=args.management_giveback_dry_run,
        sft_late_giveback_enabled=args.sft_late_giveback_enabled,
        sft_late_giveback_checkpoint=args.sft_late_giveback_checkpoint,
        sft_late_giveback_device=args.sft_late_giveback_device,
        sft_late_giveback_score_threshold=args.sft_late_giveback_score_threshold,
        sft_late_giveback_operational=args.sft_late_giveback_operational,
        management_win_guard_enabled=args.management_win_guard_enabled,
        management_win_guard_min_hold_bars=args.management_win_guard_min_hold_bars,
        management_win_guard_min_mfe_to_target=args.management_win_guard_min_mfe_to_target,
        management_win_guard_min_pnl_to_target=args.management_win_guard_min_pnl_to_target,
        management_win_guard_max_pnl_to_mfe=args.management_win_guard_max_pnl_to_mfe,
        management_win_guard_adverse_pressure=args.management_win_guard_adverse_pressure,
        oracle_disagree_veto_enabled=args.oracle_disagree_veto_enabled,
        oracle_disagree_veto_threshold=args.oracle_disagree_veto_threshold,
        oracle_disagree_veto_threshold_short=args.oracle_disagree_veto_threshold_short,
        oracle_disagree_veto_threshold_long=args.oracle_disagree_veto_threshold_long,
        oracle_short_confirmation_required=args.oracle_short_confirmation_required,
        oracle_short_confirmation_max_score=args.oracle_short_confirmation_max_score,
        oracle_short_confirmation_min_prob=args.oracle_short_confirmation_min_prob,
        oracle_long_confirmation_required=args.oracle_long_confirmation_required,
        oracle_long_confirmation_min_score=args.oracle_long_confirmation_min_score,
        oracle_long_confirmation_min_prob=args.oracle_long_confirmation_min_prob,
        management_time_decay_min_bars=args.management_time_decay_min_bars,
        management_time_decay_max_abs_pnl_to_stop=args.management_time_decay_max_abs_pnl_to_stop,
        management_time_decay_max_mfe_to_target=args.management_time_decay_max_mfe_to_target,
        management_long_activity_exit_enabled=args.management_long_activity_exit_enabled,
        management_long_activity_exit_min_hold_bars=args.management_long_activity_exit_min_hold_bars,
        management_long_activity_exit_min_mfe_to_target=args.management_long_activity_exit_min_mfe_to_target,
        management_long_activity_exit_min_pnl_to_target=args.management_long_activity_exit_min_pnl_to_target,
        management_long_activity_exit_max_pnl_to_mfe=args.management_long_activity_exit_max_pnl_to_mfe,
        management_long_activity_exit_adverse_pressure=args.management_long_activity_exit_adverse_pressure,
        management_long_activity_oracle_agree_min_hold_bars=args.management_long_activity_oracle_agree_min_hold_bars,
        management_long_activity_oracle_agree_min_mfe_to_target=args.management_long_activity_oracle_agree_min_mfe_to_target,
        management_long_activity_oracle_agree_min_pnl_to_target=args.management_long_activity_oracle_agree_min_pnl_to_target,
        management_long_activity_oracle_agree_max_pnl_to_mfe=args.management_long_activity_oracle_agree_max_pnl_to_mfe,
        management_long_activity_oracle_agree_adverse_pressure=args.management_long_activity_oracle_agree_adverse_pressure,
        management_tp_extension_enabled=args.management_tp_extension_enabled,
        management_tp_extension_min_hold_bars=args.management_tp_extension_min_hold_bars,
        management_tp_extension_min_mfe_to_target=args.management_tp_extension_min_mfe_to_target,
        management_tp_extension_min_pnl_to_target=args.management_tp_extension_min_pnl_to_target,
        management_tp_extension_min_retained_mfe=args.management_tp_extension_min_retained_mfe,
        management_tp_extension_max_hold_bars=args.management_tp_extension_max_hold_bars,
        entry_quality_floor=args.entry_quality_floor,
        entry_long_quality_floor=args.entry_long_quality_floor,
        entry_long_trend_pullback_quality_floor=args.entry_long_trend_pullback_quality_floor,
        entry_long_disabled_semantics=tuple(args.entry_long_disabled_semantics or ()),
        entry_short_disabled_semantics=tuple(args.entry_short_disabled_semantics or ()),
        entry_side_filter=str(args.entry_side_filter),
        entry_short_breakout_quality_band_filter_enabled=args.entry_short_breakout_quality_band_filter_enabled,
        entry_short_breakout_quality_reject_low_min=args.entry_short_breakout_quality_reject_low_min,
        entry_short_breakout_quality_reject_low_max=args.entry_short_breakout_quality_reject_low_max,
        entry_short_breakout_quality_reject_mid_min=args.entry_short_breakout_quality_reject_mid_min,
        entry_short_breakout_quality_reject_mid_max=args.entry_short_breakout_quality_reject_mid_max,
        entry_short_breakout_quality_reject_high_min=args.entry_short_breakout_quality_reject_high_min,
        entry_short_breakout_quality_reject_high_max=args.entry_short_breakout_quality_reject_high_max,
        entry_short_breakout_quality_reject_top_min=args.entry_short_breakout_quality_reject_top_min,
        entry_short_breakout_quality_reject_top_max=args.entry_short_breakout_quality_reject_top_max,
        entry_long_breakout_quality_band_filter_enabled=args.entry_long_breakout_quality_band_filter_enabled,
        entry_long_breakout_quality_reject_low_min=args.entry_long_breakout_quality_reject_low_min,
        entry_long_breakout_quality_reject_low_max=args.entry_long_breakout_quality_reject_low_max,
        entry_long_breakout_quality_reject_mid_min=args.entry_long_breakout_quality_reject_mid_min,
        entry_long_breakout_quality_reject_mid_max=args.entry_long_breakout_quality_reject_mid_max,
        entry_long_breakout_quality_reject_high_min=args.entry_long_breakout_quality_reject_high_min,
        entry_long_breakout_quality_reject_high_max=args.entry_long_breakout_quality_reject_high_max,
        entry_long_breakout_quality_reject_top_min=args.entry_long_breakout_quality_reject_top_min,
        entry_long_breakout_quality_reject_top_max=args.entry_long_breakout_quality_reject_top_max,
        entry_long_breakout_htf_trend_filter_enabled=args.entry_long_breakout_htf_trend_filter_enabled,
        entry_long_breakout_htf_h4_delta_min_points=args.entry_long_breakout_htf_h4_delta_min_points,
        entry_long_breakout_htf_d1_delta_min_points=args.entry_long_breakout_htf_d1_delta_min_points,
        entry_long_breakout_htf_sma_gap_min_points=args.entry_long_breakout_htf_sma_gap_min_points,
        entry_long_breakout_htf_sma_slope_min_points=args.entry_long_breakout_htf_sma_slope_min_points,
        entry_long_breakout_htf_breakout240_min=args.entry_long_breakout_htf_breakout240_min,
        entry_long_range_quality_band_filter_enabled=args.entry_long_range_quality_band_filter_enabled,
        entry_long_range_quality_reject_low_min=args.entry_long_range_quality_reject_low_min,
        entry_long_range_quality_reject_low_max=args.entry_long_range_quality_reject_low_max,
        entry_long_range_quality_reject_mid_min=args.entry_long_range_quality_reject_mid_min,
        entry_long_range_quality_reject_mid_max=args.entry_long_range_quality_reject_mid_max,
        entry_short_quality_floor=args.entry_short_quality_floor,
        entry_quality_margin=args.entry_quality_margin,
        entry_short_quality_margin=args.entry_short_quality_margin,
        entry_long_regime_bonus_scale=args.entry_long_regime_bonus_scale,
        entry_short_regime_penalty_scale=args.entry_short_regime_penalty_scale,
        entry_short_early_session_penalty=args.entry_short_early_session_penalty,
        entry_outcome_target_mode=args.entry_outcome_target_mode,
        entry_outcome_horizon_bars=args.entry_outcome_horizon_bars,
        entry_outcome_neutral_ev_band_points=args.entry_outcome_neutral_ev_band_points,
        entry_outcome_good_mfe_to_target=args.entry_outcome_good_mfe_to_target,
        entry_outcome_good_max_mae_to_stop=args.entry_outcome_good_max_mae_to_stop,
        entry_outcome_bad_max_mfe_to_target=args.entry_outcome_bad_max_mfe_to_target,
        entry_outcome_bad_min_mae_to_stop=args.entry_outcome_bad_min_mae_to_stop,
        hard_mask_inactive_entries=hard_mask_inactive_entries,
        reward_no_edge_entry_penalty=args.reward_no_edge_entry_penalty,
        reward_negative_quality_penalty_scale=args.reward_negative_quality_penalty_scale,
        reward_negative_quality_fixed_penalty=args.reward_negative_quality_fixed_penalty,
        reward_negative_quality_penalty_clip=args.reward_negative_quality_penalty_clip,
        reward_realized_pnl_scale=args.reward_realized_pnl_scale,
        reward_unrealized_delta_scale=args.reward_unrealized_delta_scale,
        reward_use_equity_delta=bool(args.reward_equity_delta_mode),
        reward_shift_execution_cost_to_entry=bool(args.reward_shift_execution_cost_to_entry),
        reward_equity_delta_scale=args.reward_equity_delta_scale,
        reward_equity_delta_clip=args.reward_equity_delta_clip,
        reward_drawdown_scale=args.reward_drawdown_scale,
        reward_false_manual_close_penalty=args.reward_false_manual_close_penalty,
        reward_churn_penalty_per_event=args.reward_churn_penalty_per_event,
        reward_auto_target_penalty=args.reward_auto_target_penalty,
        reward_auto_stop_penalty=args.reward_auto_stop_penalty,
        reward_hedge_quality_bonus=args.reward_hedge_quality_bonus,
        reward_hedge_quality_penalty=args.reward_hedge_quality_penalty,
        reward_valid_entry_bonus=args.reward_valid_entry_bonus,
        reward_missed_entry_opportunity_penalty=args.reward_missed_entry_opportunity_penalty,
        reward_positive_quality_bonus_scale=args.reward_positive_quality_bonus_scale,
        reward_quick_close_penalty=args.reward_quick_close_penalty,
        reward_quick_close_min_hold_bars=args.reward_quick_close_min_hold_bars,
        reward_winner_target_capture_bonus_scale=args.reward_winner_target_capture_bonus_scale,
        reward_winner_target_capture_bonus_clip=args.reward_winner_target_capture_bonus_clip,
        reward_low_target_capture_penalty_scale=args.reward_low_target_capture_penalty_scale,
        reward_low_target_capture_threshold=args.reward_low_target_capture_threshold,
        reward_low_mfe_capture_penalty_scale=args.reward_low_mfe_capture_penalty_scale,
        reward_low_mfe_capture_threshold=args.reward_low_mfe_capture_threshold,
        reward_premature_winner_retrace_penalty_scale=args.reward_premature_winner_retrace_penalty_scale,
        reward_premature_winner_min_mfe_points=args.reward_premature_winner_min_mfe_points,
        reward_premature_winner_retrace_threshold=args.reward_premature_winner_retrace_threshold,
        reward_short_winner_capture_scale=args.reward_short_winner_capture_scale,
        reward_high_sl_usage_penalty_scale=args.reward_high_sl_usage_penalty_scale,
        reward_high_sl_usage_threshold=args.reward_high_sl_usage_threshold,
        reward_loser_giveback_penalty_scale=args.reward_loser_giveback_penalty_scale,
        reward_loser_giveback_min_mfe_to_target=args.reward_loser_giveback_min_mfe_to_target,
        reward_loser_giveback_min_sl_usage=args.reward_loser_giveback_min_sl_usage,
        reward_capture_penalty_clip=args.reward_capture_penalty_clip,
        management_operational_focal_gamma=args.management_operational_focal_gamma,
        management_operational_class_weight_power=args.management_operational_class_weight_power,
        management_operational_class_weight_min=args.management_operational_class_weight_min,
        management_operational_class_weight_max=args.management_operational_class_weight_max,
        management_operational_hold_weight_cap=args.management_operational_hold_weight_cap,
        management_operational_close_weight_floor=args.management_operational_close_weight_floor,
        obs_norm_ema_decay=args.obs_norm_ema_decay,
        obs_norm_epsilon=args.obs_norm_epsilon,
        obs_norm_clip_market=args.obs_norm_clip_market,
        obs_norm_clip_position=args.obs_norm_clip_position,
        obs_norm_clip_bypass=args.obs_norm_clip_bypass,
        obs_norm_clip_oracle_context=args.obs_norm_clip_oracle_context,
        obs_norm_oracle_contexts=args.obs_norm_oracle_contexts,
        mixed_precision=RecurrentPPOConfig.mixed_precision and not args.no_mixed_precision,
        terminal_update_interval_seconds=args.terminal_update_interval_seconds,
        terminal_log_every_steps=args.terminal_log_every_steps,
        process_priority=args.process_priority,
        cpu_affinity_mask=args.cpu_affinity_mask,
        enable_cudnn_benchmark=bool(getattr(args, "enable_cudnn_benchmark", False)),
        enable_tf32=bool(getattr(args, "enable_tf32", False)),
        profile_collect=bool(getattr(args, "profile_collect", False)),
        zero_debug_enabled=bool(getattr(args, "zero_debug_enabled", False)),
        zero_debug_feature_epsilon=args.zero_debug_feature_epsilon,
        zero_debug_grad_epsilon=args.zero_debug_grad_epsilon,
    )


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def clone_policy_state(state: PolicyState) -> PolicyState:
    return PolicyState(
        actor_lstm_h=state.actor_lstm_h.detach().clone(),
        actor_lstm_c=state.actor_lstm_c.detach().clone(),
        actor_gru_h=state.actor_gru_h.detach().clone(),
        critic_gru_h=state.critic_gru_h.detach().clone(),
    )


def sum_log_probs(
    log_prob_dict: Mapping[str, Tensor],
    names: tuple[str, ...] | None = None,
) -> Tensor:
    selected_names = tuple(log_prob_dict) if names is None else names
    return torch.stack(tuple(log_prob_dict[name] for name in selected_names), dim=0).sum(dim=0)


def sum_entropies(
    entropy_dict: Mapping[str, Tensor],
    names: tuple[str, ...] | None = None,
) -> Tensor:
    selected_names = tuple(entropy_dict) if names is None else names
    return torch.stack(tuple(entropy_dict[name] for name in selected_names), dim=0).sum(dim=0)


def tensor_to_list(tensor: Tensor) -> Any:
    value = tensor.detach().cpu()
    if value.dim() > 0 and value.shape[0] == 1:
        value = value.squeeze(0)
    return value.tolist()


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


def main() -> None:
    args = parse_args()
    config = build_config(args)
    trainer = RecurrentPPOTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
