from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import torch
import pytest

from gold_rl.policy_v1 import PolicyV1Config
from gold_rl.revival import RevivalConfig
from gold_rl.train_recurrent_ppo_v1 import (
    RecurrentPPOConfig,
    RecurrentPPOTrainer,
    build_config,
    load_policy_init_checkpoint,
    parse_args,
    sum_entropies,
    sum_log_probs,
    validate_policy_init_config,
)


def test_joint_ppo_statistics_can_exclude_inert_semantic_heads():
    values = {
        "entry_operational": torch.tensor([1.0]),
        "entry_semantic": torch.tensor([100.0]),
        "management_operational": torch.tensor([2.0]),
        "management_semantic": torch.tensor([200.0]),
    }
    names = ("entry_operational", "management_operational")
    assert sum_log_probs(values, names).item() == pytest.approx(3.0)
    assert sum_entropies(values, names).item() == pytest.approx(3.0)


def test_policy_init_checkpoint_accepts_policy_only_payload(tmp_path):
    config = PolicyV1Config(
        market_features_dim=5,
        position_features_dim=4,
        market_implicit_zero_reference_dim=8,
        market_implicit_zero_keep_indices=(0, 2, 3, 5, 6),
    )
    checkpoint_path = tmp_path / "policy_init.pt"
    torch.save(
        {
            "policy_state_dict": {},
            "optimizer_state_dict": None,
            "policy_config": asdict(config),
            "obs_normalizer_state": {},
            "trainer_state": {"global_step": 123},
        },
        checkpoint_path,
    )

    payload = load_policy_init_checkpoint(checkpoint_path)
    source = validate_policy_init_config(config, payload)

    assert source == config
    assert payload["optimizer_state_dict"] is None


def test_policy_init_checkpoint_rejects_architecture_drift(tmp_path):
    config = PolicyV1Config(market_features_dim=5, position_features_dim=4)
    checkpoint_path = tmp_path / "policy_init.pt"
    torch.save(
        {
            "policy_state_dict": {},
            "policy_config": asdict(config),
            "obs_normalizer_state": {},
        },
        checkpoint_path,
    )
    payload = load_policy_init_checkpoint(checkpoint_path)

    with pytest.raises(ValueError, match="actor_stem_dim"):
        validate_policy_init_config(
            replace(config, actor_stem_dim=config.actor_stem_dim + 1),
            payload,
        )


def test_choice_conditioned_entropy_ignores_forced_single_action_steps():
    entropy = torch.tensor([[0.2, 0.7, 0.4]], requires_grad=True)
    action_mask = torch.tensor(
        [[[False, True, False], [False, True, True], [False, True, False]]],
        dtype=torch.bool,
    )

    conditioned, choice_rate = RecurrentPPOTrainer._choice_conditioned_entropy(
        entropy,
        action_mask,
    )
    conditioned.backward()

    assert conditioned.item() == pytest.approx(0.7)
    assert choice_rate.item() == pytest.approx(1.0 / 3.0)
    assert entropy.grad is not None
    assert entropy.grad.tolist() == [[0.0, 1.0, 0.0]]


def test_confidence_penalty_heads_use_masked_legal_action_logits():
    config = RecurrentPPOConfig(
        semantic_action_heads_enabled=True,
        entry_outcome_enabled=False,
    )
    trainer = SimpleNamespace(config=config)
    output = SimpleNamespace(
        entry_operational_logits=torch.tensor([[1.0, 2.0, -1.0e9]]),
        entry_operational_logits_raw=torch.tensor([[1.0, 2.0, 9.0]]),
        management_operational_logits=torch.tensor([[2.0, -1.0e9, -1.0e9]]),
        management_operational_logits_raw=torch.tensor([[2.0, 8.0, 7.0]]),
        entry_semantic_logits=torch.tensor([[1.0, -1.0e9, 2.0]]),
        entry_semantic_logits_raw=torch.tensor([[1.0, 8.0, 2.0]]),
        management_semantic_logits=torch.tensor([[2.0, -1.0e9, 1.0]]),
        management_semantic_logits_raw=torch.tensor([[2.0, 8.0, 1.0]]),
    )
    batch = {
        "entry_operational_targets": torch.tensor([1]),
        "management_operational_targets": torch.tensor([0]),
        "entry_semantic_targets": torch.tensor([2]),
        "management_semantic_targets": torch.tensor([0]),
    }

    heads = RecurrentPPOTrainer._legal_confidence_penalty_heads(
        trainer,
        output,
        batch,
    )
    entry_heads = RecurrentPPOTrainer._legal_confidence_penalty_heads(
        trainer,
        output,
        batch,
        entry_only=True,
    )

    expected_heads = [
        output.entry_operational_logits,
        output.management_operational_logits,
        output.entry_semantic_logits,
        output.management_semantic_logits,
    ]
    expected_entry_heads = [
        output.entry_operational_logits,
        output.entry_semantic_logits,
    ]
    assert len(heads) == len(expected_heads)
    assert all(actual is expected for (actual, _), expected in zip(heads, expected_heads))
    assert len(entry_heads) == len(expected_entry_heads)
    assert all(
        actual is expected
        for (actual, _), expected in zip(entry_heads, expected_entry_heads)
    )


def test_confidence_penalty_skips_forced_single_action_states():
    config = RecurrentPPOConfig(
        supervised_confidence_penalty_coef=1.0,
        supervised_confidence_penalty_threshold=0.88,
    )
    trainer = SimpleNamespace(config=config, device=torch.device("cpu"))
    forced_logits = torch.tensor([[-1.0e9, 0.0, -1.0e9]])
    choice_logits = torch.tensor([[0.0, 6.0, -1.0e9]])
    targets = torch.tensor([1])

    forced_penalty = RecurrentPPOTrainer._supervised_confidence_penalty(
        trainer,
        [(forced_logits, targets)],
    )
    choice_penalty = RecurrentPPOTrainer._supervised_confidence_penalty(
        trainer,
        [(choice_logits, targets)],
    )

    assert forced_penalty.item() == pytest.approx(0.0)
    assert choice_penalty.item() > 0.0


def test_ppo_decision_mask_uses_frozen_entry_mask_and_management_choices():
    masks = {
        "entry_operational": torch.ones((1, 4, 3), dtype=torch.bool),
        "entry_operational_final": torch.tensor(
            [[
                [False, True, False],
                [False, True, True],
                [False, True, False],
                [False, True, False],
            ]],
            dtype=torch.bool,
        ),
        "management_operational": torch.tensor(
            [[
                [True, False, False],
                [True, False, False],
                [True, True, False],
                [True, False, False],
            ]],
            dtype=torch.bool,
        ),
    }

    decision_mask = RecurrentPPOTrainer._ppo_decision_mask(
        masks,
        ("entry_operational", "management_operational"),
    )

    assert decision_mask.tolist() == [[False, True, True, False]]


def test_active_decision_advantage_normalization_ignores_forced_steps():
    advantages = torch.tensor([[100.0, 1.0, 3.0, -100.0]])
    decision_mask = torch.tensor([[False, True, True, False]])

    normalized = RecurrentPPOTrainer._normalize_policy_advantages(
        advantages,
        decision_mask,
    )

    assert normalized[decision_mask].tolist() == pytest.approx([-1.0, 1.0])


def test_active_ppo_shift_metrics_are_not_diluted_and_kl_is_non_negative():
    log_ratio = torch.tensor([[0.0, 0.2, 0.0, -0.2]])
    ratio = torch.exp(log_ratio)
    decision_mask = torch.tensor([[False, True, False, True]])

    active_kl, active_clip, all_kl, all_clip = (
        RecurrentPPOTrainer._ppo_distribution_shift_metrics(
            log_ratio,
            ratio,
            decision_mask,
            clip_range=0.10,
        )
    )

    assert active_kl.item() > 0.0
    assert active_kl.item() == pytest.approx(all_kl.item() * 2.0)
    assert active_clip.item() == pytest.approx(1.0)
    assert all_clip.item() == pytest.approx(0.5)


def test_mean_metrics_weights_active_ppo_statistics_by_decision_count():
    reduced = RecurrentPPOTrainer._mean_metrics(
        [
            {
                "approx_kl": 0.10,
                "clip_fraction": 0.20,
                "loss_policy": 1.0,
                "entropy": 0.50,
                "approx_kl_all_steps": 0.01,
                "clip_fraction_all_steps": 0.02,
                "loss_policy_all_steps": 0.10,
                "entropy_all_steps": 0.05,
                "ppo_active_decision_count": 1.0,
                "ppo_batch_step_count": 4.0,
            },
            {
                "approx_kl": 0.30,
                "clip_fraction": 0.40,
                "loss_policy": 3.0,
                "entropy": 0.70,
                "approx_kl_all_steps": 0.03,
                "clip_fraction_all_steps": 0.04,
                "loss_policy_all_steps": 0.30,
                "entropy_all_steps": 0.07,
                "ppo_active_decision_count": 3.0,
                "ppo_batch_step_count": 4.0,
            },
        ]
    )

    assert reduced["approx_kl"] == pytest.approx(0.25)
    assert reduced["clip_fraction"] == pytest.approx(0.35)
    assert reduced["loss_policy"] == pytest.approx(2.5)
    assert reduced["entropy"] == pytest.approx(0.65)
    assert reduced["approx_kl_all_steps"] == pytest.approx(0.02)
    assert reduced["ppo_active_decision_rate"] == pytest.approx(0.5)
    assert reduced["ppo_active_decision_count_total"] == pytest.approx(4.0)
    assert reduced["ppo_batch_step_count_total"] == pytest.approx(8.0)


def test_optimizer_partition_is_disjoint_and_covers_policy_parameters():
    class TinyPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.actor_stem = torch.nn.Linear(3, 3)
            self.shared_norm = torch.nn.LayerNorm(3)
            self.critic_stem = torch.nn.Linear(3, 3)
            self.critic_gru = torch.nn.GRU(3, 2, batch_first=True)
            self.value_head = torch.nn.Linear(2, 1)

    policy = TinyPolicy()
    actor_parameters, critic_parameters = (
        RecurrentPPOTrainer._partition_optimizer_parameters(policy)
    )
    actor_ids = {id(parameter) for parameter in actor_parameters}
    critic_ids = {id(parameter) for parameter in critic_parameters}
    all_ids = {id(parameter) for parameter in policy.parameters()}

    assert actor_ids
    assert critic_ids
    assert actor_ids.isdisjoint(critic_ids)
    assert actor_ids | critic_ids == all_ids
    assert {id(parameter) for parameter in policy.critic_stem.parameters()} <= critic_ids
    assert {id(parameter) for parameter in policy.critic_gru.parameters()} <= critic_ids
    assert {id(parameter) for parameter in policy.value_head.parameters()} <= critic_ids


def _fake_trainer_with_optimizer(config: RecurrentPPOConfig):
    param = torch.nn.Parameter(torch.tensor(1.0))
    trainer = SimpleNamespace(
        config=config,
        optimizer=torch.optim.Adam([param], lr=config.learning_rate),
    )
    trainer._current_learning_rate = RecurrentPPOTrainer._current_learning_rate.__get__(trainer)
    trainer._set_learning_rate = RecurrentPPOTrainer._set_learning_rate.__get__(trainer)
    trainer._kl_early_stop_threshold = RecurrentPPOTrainer._kl_early_stop_threshold.__get__(trainer)
    trainer._kl_early_stop_triggered = RecurrentPPOTrainer._kl_early_stop_triggered.__get__(trainer)
    trainer._adapt_learning_rate = RecurrentPPOTrainer._adapt_learning_rate.__get__(trainer)
    trainer._scheduled_value = RecurrentPPOTrainer._scheduled_value.__get__(trainer)
    trainer._entry_outcome_warmup_ratio = RecurrentPPOTrainer._entry_outcome_warmup_ratio.__get__(trainer)
    trainer._entry_supervision_gate_status = (
        RecurrentPPOTrainer._entry_supervision_gate_status.__get__(trainer)
    )
    trainer._update_entry_supervision_competence = (
        RecurrentPPOTrainer._update_entry_supervision_competence.__get__(trainer)
    )
    trainer._effective_auxiliary_coefficients = (
        RecurrentPPOTrainer._effective_auxiliary_coefficients.__get__(trainer)
    )
    trainer._recurrent_minibatches_per_epoch = (
        RecurrentPPOTrainer._recurrent_minibatches_per_epoch.__get__(trainer)
    )
    trainer.state = SimpleNamespace(
        global_step=0,
        entry_candidate_action_rate_ema=0.0,
        entry_advantage_margin_ema=0.0,
        entry_competence_ema_initialized=False,
        entry_zero_rollout_streak=0,
        entry_supervision_competent_streak=0,
        entry_supervision_rescue_released=False,
        entry_supervision_rescue_release_step=-1,
        entry_supervision_rescue_release_reason="",
    )
    return trainer


def test_piecewise_auxiliary_schedule_reaches_anchor_then_zero():
    config = RecurrentPPOConfig(aux_loss_schedule_enabled=True)
    trainer = _fake_trainer_with_optimizer(config)

    trainer.state.global_step = 500_000
    assert trainer._scheduled_value(
        0.12,
        0.0,
        start_step=500_000,
        mid_step=3_000_000,
        mid_value=0.012,
        end_step=5_000_000,
    ) == pytest.approx(0.12)

    trainer.state.global_step = 3_000_000
    assert trainer._scheduled_value(
        0.12,
        0.0,
        start_step=500_000,
        mid_step=3_000_000,
        mid_value=0.012,
        end_step=5_000_000,
    ) == pytest.approx(0.012)

    trainer.state.global_step = 5_000_000
    assert trainer._scheduled_value(
        0.12,
        0.0,
        start_step=500_000,
        mid_step=3_000_000,
        mid_value=0.012,
        end_step=5_000_000,
    ) == pytest.approx(0.0)


def test_timeout_transition_reward_bootstraps_for_gae():
    trainer = SimpleNamespace(config=RecurrentPPOConfig(gamma=0.997))

    adjusted = RecurrentPPOTrainer._gae_reward_for_transition(
        trainer,
        1.25,
        terminated=False,
        truncated=True,
        timeout_bootstrap_value=5.0,
    )

    assert adjusted == pytest.approx(1.25 + 0.997 * 5.0)


def test_terminal_transition_reward_does_not_timeout_bootstrap_for_gae():
    trainer = SimpleNamespace(config=RecurrentPPOConfig(gamma=0.997))

    adjusted = RecurrentPPOTrainer._gae_reward_for_transition(
        trainer,
        1.25,
        terminated=True,
        truncated=True,
        timeout_bootstrap_value=5.0,
    )

    assert adjusted == pytest.approx(1.25)


def test_entry_operational_loss_has_finite_grad_with_gamma_below_one_and_single_valid_action():
    config = RecurrentPPOConfig(entry_operational_focal_gamma=0.85)
    trainer = SimpleNamespace(config=config)
    logits = torch.tensor(
        [[[-1.0e9, 0.0, -1.0e9]]],
        dtype=torch.float32,
        requires_grad=True,
    )
    targets = torch.tensor([[1]], dtype=torch.long)
    entry_mask = torch.tensor([[[False, True, False]]], dtype=torch.bool)

    loss = RecurrentPPOTrainer._entry_operational_loss(trainer, logits, targets, entry_mask)
    loss.backward()

    assert torch.isfinite(loss)
    assert loss.item() < 1.0e-4
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_entry_operational_loss_ignores_negative_targets():
    config = RecurrentPPOConfig(entry_operational_focal_gamma=0.85)
    trainer = SimpleNamespace(config=config)
    logits = torch.tensor(
        [
            [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    targets = torch.tensor([[2, -1]], dtype=torch.long)
    entry_mask = torch.ones(1, 2, 3, dtype=torch.bool)

    loss = RecurrentPPOTrainer._entry_operational_loss(trainer, logits, targets, entry_mask)
    loss.backward()

    assert torch.isfinite(loss)
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert torch.all(logits.grad[0, 1] == 0.0)


def test_entry_operational_loss_returns_zero_when_all_targets_negative():
    config = RecurrentPPOConfig(entry_operational_focal_gamma=0.85)
    trainer = SimpleNamespace(config=config)
    logits = torch.randn(1, 2, 3, dtype=torch.float32, requires_grad=True)
    targets = torch.full((1, 2), -1, dtype=torch.long)
    entry_mask = torch.ones(1, 2, 3, dtype=torch.bool)

    loss = RecurrentPPOTrainer._entry_operational_loss(trainer, logits, targets, entry_mask)
    loss.backward()

    assert loss.item() == 0.0
    assert logits.grad is not None
    assert torch.all(logits.grad == 0.0)


def test_late_continuation_unresolved_can_be_dense_negative():
    n = 8
    bundle = {
        "high": np.full(n, 100.0, dtype=np.float32),
        "low": np.full(n, 100.0, dtype=np.float32),
        "open": np.full(n, 100.0, dtype=np.float32),
        "valid_mask": np.ones(n, dtype=bool),
        "segment_id": np.zeros(n, dtype=np.int32),
    }

    def build_targets(unresolved_is_negative: bool):
        config = RecurrentPPOConfig(
            late_continuation_aux_enabled=True,
            late_continuation_horizon_bars=3,
            late_continuation_unresolved_is_negative=unresolved_is_negative,
        )
        trainer = SimpleNamespace(
            config=config,
            env_config=SimpleNamespace(stop_points=7.0, target_points=16.0),
            env=SimpleNamespace(valid_mask=bundle["valid_mask"], bundle=bundle),
        )
        return RecurrentPPOTrainer._build_late_continuation_targets(trainer)

    sparse = build_targets(False)
    dense = build_targets(True)

    assert np.all(sparse["long"] == -1)
    assert np.all(sparse["short"] == -1)
    assert np.all(dense["long"][:-1] == 0)
    assert np.all(dense["short"][:-1] == 0)
    assert dense["long"][-1] == -1
    assert dense["short"][-1] == -1


def test_run42_entry_split_loss_focuses_action_targets_over_dead_holds():
    config = RecurrentPPOConfig(
        entry_split_supervision_enabled=True,
        entry_gate_action_weight=10.0,
        entry_gate_dead_hold_weight=0.005,
        entry_gate_dead_hold_mass_cap=0.03,
    )
    trainer = SimpleNamespace(config=config)
    logits = torch.zeros(1, 4, 3, dtype=torch.float32, requires_grad=True)
    targets = torch.tensor([[1, 1, 2, 1]], dtype=torch.long)
    entry_mask = torch.tensor(
        [[[False, True, False], [False, True, False], [False, True, True], [False, True, False]]],
        dtype=torch.bool,
    )

    parts = RecurrentPPOTrainer._entry_operational_loss_components(trainer, logits, targets, entry_mask)
    parts["total"].backward()

    assert torch.isfinite(parts["total"])
    assert parts["gate"].item() > 0.0
    assert parts["side"].item() > 0.0
    assert parts["action_target_rate"].item() == pytest.approx(0.25)
    assert parts["candidate_rate"].item() == pytest.approx(0.25)
    assert logits.grad is not None
    action_grad = logits.grad[0, 2].abs().sum()
    dead_hold_grad = logits.grad[0, 0].abs().sum() + logits.grad[0, 1].abs().sum() + logits.grad[0, 3].abs().sum()
    assert action_grad > dead_hold_grad


def test_run42_entry_split_side_uses_outcome_targets_on_candidate_holds():
    config = RecurrentPPOConfig(entry_split_supervision_enabled=True)
    trainer = SimpleNamespace(config=config)
    logits = torch.zeros(1, 2, 3, dtype=torch.float32, requires_grad=True)
    targets = torch.tensor([[1, 1]], dtype=torch.long)
    entry_mask = torch.tensor(
        [[[True, True, True], [True, True, True]]],
        dtype=torch.bool,
    )
    long_targets = torch.tensor([[2, 1]], dtype=torch.long)
    short_targets = torch.tensor([[1, 2]], dtype=torch.long)

    parts = RecurrentPPOTrainer._entry_operational_loss_components(
        trainer,
        logits,
        targets,
        entry_mask,
        entry_outcome_long_targets=long_targets,
        entry_outcome_short_targets=short_targets,
    )
    parts["total"].backward()

    assert torch.isfinite(parts["side"])
    assert parts["side"].item() > 0.0
    assert parts["side_supervision_rate"].item() == pytest.approx(1.0)
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_run42_entry_split_side_uses_dense_outcome_targets_without_entry_mask():
    config = RecurrentPPOConfig(
        entry_split_supervision_enabled=True,
        entry_side_dense_outcome_enabled=True,
        entry_side_dense_outcome_weight=0.35,
    )
    trainer = SimpleNamespace(config=config)
    logits = torch.zeros(1, 2, 3, dtype=torch.float32, requires_grad=True)
    targets = torch.tensor([[1, 1]], dtype=torch.long)
    entry_mask = torch.tensor(
        [[[False, True, False], [False, True, False]]],
        dtype=torch.bool,
    )
    long_targets = torch.tensor([[2, 1]], dtype=torch.long)
    short_targets = torch.tensor([[1, 2]], dtype=torch.long)

    parts = RecurrentPPOTrainer._entry_operational_loss_components(
        trainer,
        logits,
        targets,
        entry_mask,
        entry_outcome_long_targets=long_targets,
        entry_outcome_short_targets=short_targets,
    )
    parts["total"].backward()

    assert parts["candidate_rate"].item() == pytest.approx(0.0)
    assert parts["dense_outcome_side_rate"].item() == pytest.approx(1.0)
    assert parts["side_supervision_rate"].item() == pytest.approx(1.0)
    assert parts["side"].item() > 0.0
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_run75_realized_supervision_downweights_losing_positive_gate_only():
    config = RecurrentPPOConfig(
        entry_split_supervision_enabled=True,
        entry_realized_supervision_enabled=True,
        entry_gate_action_weight=10.0,
        entry_side_action_weight=4.0,
    )
    trainer = SimpleNamespace(config=config)
    logits = torch.tensor(
        [[[0.0, 5.0, 0.0], [0.0, 0.0, 5.0], [0.0, 4.0, 0.0]]],
        dtype=torch.float32,
        requires_grad=True,
    )
    targets = torch.tensor([[2, 2, 1]], dtype=torch.long)
    entry_mask = torch.ones(1, 3, 3, dtype=torch.bool)

    baseline = RecurrentPPOTrainer._entry_operational_loss_components(
        trainer,
        logits,
        targets,
        entry_mask,
        entry_realized_supervision_weights=torch.ones(1, 3, dtype=torch.float32),
    )
    weighted = RecurrentPPOTrainer._entry_operational_loss_components(
        trainer,
        logits,
        targets,
        entry_mask,
        entry_realized_supervision_weights=torch.tensor([[0.2, 1.0, 0.2]], dtype=torch.float32),
    )

    assert weighted["gate"].item() < baseline["gate"].item()
    assert weighted["side"].item() == pytest.approx(baseline["side"].item())
    assert weighted["realized_gate_weight_mean"].item() == pytest.approx(0.6)
    assert weighted["realized_gate_reweighted_rate"].item() == pytest.approx(0.5)


def test_run75_realized_supervision_close_mapping_keeps_unclosed_neutral():
    config = RecurrentPPOConfig(
        entry_realized_supervision_enabled=True,
        entry_realized_loser_weight_floor=0.2,
    )
    trainer = SimpleNamespace(config=config)
    weights = np.ones(4, dtype=np.float32)
    stats = RecurrentPPOTrainer._new_entry_realized_supervision_stats()

    RecurrentPPOTrainer._apply_entry_realized_supervision_closes(
        trainer,
        [
            {"trade_id": 10, "pnl_points": -2.5, "hold_bars": 45},
            {"trade_id": 11, "pnl_points": 1.5, "hold_bars": 520},
            {"trade_id": 99, "pnl_points": -4.0, "hold_bars": 80},
        ],
        open_step_by_trade_id={10: 0, 11: 1, 12: 2},
        weights=weights,
        stats=stats,
    )
    finalized = RecurrentPPOTrainer._finalize_entry_realized_supervision_stats(stats)

    assert weights.tolist() == pytest.approx([0.2, 1.0, 1.0, 1.0])
    assert finalized["entry_realized_supervision_closed"] == 2
    assert finalized["entry_realized_supervision_wins"] == 1
    assert finalized["entry_realized_supervision_losses"] == 1
    assert finalized["entry_realized_supervision_fast_lt64_reweighted_losses"] == 1
    assert finalized["entry_realized_supervision_late_ge480_reweighted_losses"] == 0


def test_mask_aware_label_smoothing_ignores_invalid_logits():
    logits = torch.tensor(
        [
            [-1.0e9, 0.0, -1.0e9],
            [0.2, 0.0, -1.0e9],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    targets = torch.tensor([1, 0], dtype=torch.long)

    loss = RecurrentPPOTrainer._mask_aware_cross_entropy(
        logits,
        targets,
        label_smoothing=0.03,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert loss.item() < 1.0
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize(
    "logits,targets,expected_max",
    [
        (
            torch.tensor([[-1.0e9, 0.0, -1.0e9]], dtype=torch.float32),
            torch.tensor([1], dtype=torch.long),
            1.0e-4,
        ),
        (
            torch.tensor([[0.20, -1.0e9, 0.10]], dtype=torch.float32),
            torch.tensor([0], dtype=torch.long),
            1.0,
        ),
        (
            torch.tensor([[0.20, 0.00, 0.10]], dtype=torch.float32),
            torch.tensor([0], dtype=torch.long),
            2.0,
        ),
    ],
)
def test_mask_aware_label_smoothing_loss_scale_by_valid_class_count(logits, targets, expected_max):
    logits = logits.clone().requires_grad_(True)

    loss = RecurrentPPOTrainer._mask_aware_cross_entropy(
        logits,
        targets,
        label_smoothing=0.05,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert loss.item() < expected_max
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_masked_semantic_cross_entropy_with_smoothing_never_sees_invalid_logits():
    logits = torch.tensor(
        [
            [-1.0e9, 0.0, -1.0e9, -1.0e9, -1.0e9, -1.0e9, -1.0e9],
            [0.1, -1.0e9, 0.2, -1.0e9, -1.0e9, -1.0e9, -1.0e9],
            [0.1, 0.0, 0.2, -0.1, 0.3, -0.2, 0.4],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    targets = torch.tensor([1, 2, 6], dtype=torch.long)

    loss = RecurrentPPOTrainer._masked_cross_entropy(
        logits,
        targets,
        label_smoothing=0.03,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert loss.item() < 3.0
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_management_operational_loss_smoothing_stays_in_plausible_scale_with_masks():
    config = RecurrentPPOConfig(management_operational_label_smoothing=0.02)
    trainer = SimpleNamespace(config=config)
    logits = torch.tensor(
        [
            [0.0, -1.0e9, -1.0e9],
            [0.0, 0.3, -1.0e9],
            [0.0, -1.0e9, 0.4],
            [0.2, 0.1, 0.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    targets = torch.tensor([0, 1, 2, 0], dtype=torch.long)
    management_mask = torch.tensor(
        [
            [True, False, False],
            [True, True, False],
            [True, False, True],
            [True, True, True],
        ],
        dtype=torch.bool,
    )

    loss = RecurrentPPOTrainer._management_operational_loss(trainer, logits, targets, management_mask)
    loss.backward()

    assert torch.isfinite(loss)
    assert loss.item() < 5.0
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_entry_outcome_loss_downweights_non_candidate_centers():
    config = RecurrentPPOConfig(
        event_weighted_supervision_enabled=True,
        entry_outcome_non_candidate_weight=0.05,
        entry_outcome_non_candidate_mass_cap=0.25,
    )
    trainer = SimpleNamespace(config=config)
    logits = torch.tensor(
        [
            [[0.1, 0.0, -0.1], [0.1, 0.0, -0.1], [0.1, 0.0, -0.1]],
            [[0.1, 0.0, -0.1], [0.1, 0.0, -0.1], [0.1, 0.0, -0.1]],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    targets = torch.tensor([[2, 2, 2], [2, 2, 2]], dtype=torch.long)
    candidate_mask = torch.tensor([[False, True, False], [False, False, False]], dtype=torch.bool)
    class_weights = torch.ones(3, dtype=torch.float32)

    loss = RecurrentPPOTrainer._entry_outcome_loss(
        trainer,
        logits,
        targets,
        class_weights,
        candidate_mask=candidate_mask,
    )
    loss.backward()

    assert torch.isfinite(loss)
    candidate_grad = logits.grad[0, 1].abs().sum()
    non_candidate_grad = logits.grad[1, 1].abs().sum()
    assert candidate_grad > non_candidate_grad * 10.0


def test_entry_outcome_full_sequence_loss_trains_non_center_candidates():
    config = RecurrentPPOConfig(
        event_weighted_supervision_enabled=True,
        entry_outcome_full_sequence_loss_enabled=True,
        entry_outcome_non_candidate_weight=0.01,
        entry_outcome_non_candidate_mass_cap=0.10,
    )
    trainer = SimpleNamespace(config=config)
    logits = torch.zeros((1, 5, 3), dtype=torch.float32, requires_grad=True)
    targets = torch.tensor([[1, 2, 1, 0, 1]], dtype=torch.long)
    candidate_mask = torch.tensor([[False, True, False, True, False]], dtype=torch.bool)
    class_weights = torch.ones(3, dtype=torch.float32)

    loss = RecurrentPPOTrainer._entry_outcome_loss(
        trainer,
        logits,
        targets,
        class_weights,
        candidate_mask=candidate_mask,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert logits.grad is not None
    assert logits.grad[0, 1].abs().sum() > 0.0
    assert logits.grad[0, 3].abs().sum() > 0.0


def test_entry_outcome_full_sequence_ranking_uses_non_center_rows():
    config = RecurrentPPOConfig(
        event_weighted_supervision_enabled=True,
        entry_outcome_full_sequence_loss_enabled=True,
        entry_outcome_non_candidate_weight=0.01,
        entry_outcome_non_candidate_mass_cap=0.10,
        entry_outcome_ranking_margin=0.90,
    )
    trainer = SimpleNamespace(config=config)
    long_logits = torch.zeros((1, 5, 3), dtype=torch.float32, requires_grad=True)
    short_logits = torch.zeros((1, 5, 3), dtype=torch.float32, requires_grad=True)
    long_targets = torch.tensor([[2, 1, 1, 1, 1]], dtype=torch.long)
    short_targets = torch.tensor([[0, 1, 1, 1, 1]], dtype=torch.long)
    candidate_mask = torch.tensor([[True, False, False, False, False]], dtype=torch.bool)

    loss = RecurrentPPOTrainer._entry_outcome_ranking_loss(
        trainer,
        long_logits,
        short_logits,
        long_targets,
        short_targets,
        candidate_mask,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert long_logits.grad is not None
    assert short_logits.grad is not None
    assert long_logits.grad[0, 0].abs().sum() > 0.0
    assert short_logits.grad[0, 0].abs().sum() > 0.0


def test_management_operational_event_weighting_focuses_close_rows():
    config = RecurrentPPOConfig(
        event_weighted_supervision_enabled=True,
        management_operational_no_position_hold_weight=0.02,
        management_operational_in_position_hold_weight=0.35,
        management_operational_close_weight=3.0,
    )
    trainer = SimpleNamespace(config=config)
    logits = torch.tensor(
        [
            [0.0, -1.0e9, -1.0e9],
            [0.0, -1.0e9, -1.0e9],
            [0.1, 0.0, -1.0e9],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    targets = torch.tensor([0, 0, 1], dtype=torch.long)
    management_mask = torch.tensor(
        [
            [True, False, False],
            [True, False, False],
            [True, True, False],
        ],
        dtype=torch.bool,
    )

    loss = RecurrentPPOTrainer._management_operational_loss(trainer, logits, targets, management_mask)
    loss.backward()

    assert torch.isfinite(loss)
    assert logits.grad[2].abs().sum() > logits.grad[:2].abs().sum()


def _entry_veto_output(**overrides):
    values = {
        "oracle_disagree_veto_short": torch.tensor([[False]]),
        "oracle_disagree_veto_long": torch.tensor([[False]]),
        "oracle_directional_score": torch.tensor([[0.0]]),
        "oracle_directional_confidence": torch.tensor([[0.0]]),
        "entry_outcome_veto_short": torch.tensor([[False]]),
        "entry_outcome_veto_long": torch.tensor([[False]]),
        "entry_outcome_long_score": torch.tensor([[0.0]]),
        "entry_outcome_short_score": torch.tensor([[0.0]]),
        "entry_outcome_long_logits": torch.zeros(1, 1, 3),
        "entry_outcome_short_logits": torch.zeros(1, 1, 3),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_entry_veto_can_keep_raw_supervised_target_when_requested():
    logged: list[dict[str, object]] = []
    trainer = SimpleNamespace(
        config=RecurrentPPOConfig(oracle_disagree_veto_enabled=True),
        _log_entry_attempt_blocked=lambda **payload: logged.append(payload),
    )
    output = _entry_veto_output(
        oracle_disagree_veto_short=torch.tensor([[True]]),
        oracle_directional_score=torch.tensor([[0.45]]),
        oracle_directional_confidence=torch.tensor([[0.80]]),
    )

    adjusted = RecurrentPPOTrainer._apply_entry_veto_to_target(
        trainer,
        0,
        output,
        bar_index=123,
        return_hold_on_veto=False,
    )

    assert adjusted == 0
    assert logged
    assert logged[0]["blocked_reason"] == "oracle_disagree_veto"


def test_entry_veto_legacy_mode_still_redirects_to_hold():
    logged: list[dict[str, object]] = []
    trainer = SimpleNamespace(
        config=RecurrentPPOConfig(oracle_disagree_veto_enabled=True),
        _log_entry_attempt_blocked=lambda **payload: logged.append(payload),
    )
    output = _entry_veto_output(
        oracle_disagree_veto_short=torch.tensor([[True]]),
        oracle_directional_score=torch.tensor([[0.45]]),
        oracle_directional_confidence=torch.tensor([[0.80]]),
    )

    adjusted = RecurrentPPOTrainer._apply_entry_veto_to_target(
        trainer,
        0,
        output,
        bar_index=123,
        return_hold_on_veto=True,
    )

    assert adjusted == 1
    assert logged


def test_run81_defaults_tight_risk_envelope():
    config = RecurrentPPOConfig()

    assert config.experiment_tag == "RevivalRun81"
    assert config.bundle_path == "data/processed_gold_v1_s7_t16/dataset_bundle.npz"
    assert config.metadata_path == "data/processed_gold_v1_s7_t16/metadata.json"
    assert config.n_steps == 8_192
    assert config.minibatch_size == 4_096
    assert config.actor_sequence_core == "hybrid_retnet_gru_mambagate"
    assert config.actor_stem_dim == 320
    assert config.actor_gru_hidden_dim == 192
    assert config.actor_fusion_dim == 224
    assert config.critic_stem_dim == 192
    assert config.critic_gru_hidden_dim == 128
    assert config.critic_uses_oracle_feature is True
    assert config.management_manual_close_deferral_bars == 0
    assert config.head_hidden_dim == 160
    assert config.actor_retnet_decay == 0.95
    assert config.actor_mamba_decay == 0.95
    assert config.hybrid_gate_min_branch_weight == 0.20
    assert config.hybrid_gate_temperature == 1.75
    assert config.sequence_gate_balance_coef == 0.08
    assert config.sequence_gate_balance_coef_final == 0.08
    assert config.sequence_gate_balance_decay_end_steps == 20_000_000
    assert config.sequence_gate_min_entropy == 0.62
    assert config.sequence_gate_min_retnet_weight == 0.35
    assert config.entry_uses_position_embedding is False
    assert config.decision_fusion_enabled is False
    assert config.decision_fusion_hidden_dim == 224
    assert config.oracle_entry_residual_enabled is False
    assert config.oracle_entry_residual_hidden_dim == 32
    assert config.oracle_entry_residual_cap == 0.25
    assert config.update_epochs == 6
    assert config.gamma == 0.997
    assert config.gae_lambda == 0.95
    assert config.oracle_disagree_veto_enabled is True
    assert config.oracle_disagree_veto_threshold_short == -0.20
    assert config.oracle_disagree_veto_threshold_long == -0.03
    assert config.oracle_short_confirmation_required is False
    assert config.oracle_short_confirmation_max_score == -0.05
    assert config.oracle_short_confirmation_min_prob == 0.0
    assert config.oracle_long_confirmation_required is False
    assert config.oracle_long_confirmation_min_score == 0.03
    assert config.oracle_long_confirmation_min_prob == 0.0
    assert config.oracle_coef == 0.09
    assert config.oracle_class_weight_power == 1.00
    assert config.oracle_class_weight_min == 0.75
    assert config.oracle_class_weight_max == 3.00
    assert config.oracle_no_edge_loss_weight == 0.18
    assert config.oracle_pseudo_label_threshold == 0.50
    assert config.oracle_aux_batch_sequences == 8
    assert config.oracle_aux_loss_mix == 0.25
    assert config.oracle_independent_side_targets_enabled is True
    assert config.oracle_usage_coef == 0.14
    assert config.oracle_agreement_coef == 0.06
    assert config.oracle_prior_strength == 2.00
    assert config.oracle_prior_fast_weight == 0.10
    assert config.oracle_prior_mid_weight == 0.35
    assert config.oracle_prior_slow_weight == 0.55
    assert config.oracle_prior_min_strength == 0.40
    assert config.oracle_prior_min_activeness == 0.35
    assert config.oracle_prior_hold_strength == 2.25
    assert config.oracle_prior_opposite_penalty == 0.60
    assert config.oracle_weak_long_penalty_enabled is False
    assert config.oracle_weak_long_penalty_floor_score == 0.03
    assert config.oracle_weak_long_penalty_target_score == 0.05
    assert config.oracle_weak_long_buy_penalty == 0.45
    assert config.oracle_weak_long_hold_bonus == 0.25
    assert config.oracle_mid_long_penalty_enabled is True
    assert config.oracle_mid_long_penalty_min_score == 0.05
    assert config.oracle_mid_long_penalty_max_score == 0.11
    assert config.oracle_mid_long_buy_penalty == 0.75
    assert config.oracle_mid_long_hold_bonus == 0.45
    assert config.decision_oracle_feature_scale == 0.00
    assert config.entry_outcome_enabled is False
    assert config.entry_outcome_coef == 0.0
    assert config.entry_outcome_warmup_steps == 100_000
    assert config.entry_outcome_class_weight_power == 0.75
    assert config.entry_outcome_class_weight_min == 0.70
    assert config.entry_outcome_class_weight_max == 4.00
    assert config.entry_outcome_prior_strength == 0.35
    assert config.entry_outcome_hold_strength == 0.20
    assert config.entry_outcome_veto_enabled is False
    assert config.entry_outcome_veto_bad_prob == 0.68
    assert config.entry_outcome_veto_good_prob == 0.18
    assert config.entry_outcome_veto_bad_prob_long == -1.0
    assert config.entry_outcome_veto_good_prob_long == -1.0
    assert config.entry_outcome_veto_bad_prob_short == -1.0
    assert config.entry_outcome_veto_good_prob_short == -1.0
    assert config.entry_outcome_veto_min_scale == 0.95
    assert config.entry_outcome_target_mode == "resolution_matched_path_ev"
    assert config.entry_outcome_horizon_bars == 960
    assert config.entry_outcome_neutral_ev_band_points == 0.25
    assert config.entry_long_disabled_semantics == ("trend_pullback", "continuation_momentum")
    assert config.entry_short_breakout_quality_band_filter_enabled is False
    assert config.entry_short_breakout_quality_reject_low_min == 0.42
    assert config.entry_short_breakout_quality_reject_low_max == 0.48
    assert config.entry_short_breakout_quality_reject_mid_min == 0.538
    assert config.entry_short_breakout_quality_reject_mid_max == 0.545
    assert config.entry_short_breakout_quality_reject_high_min == 0.557
    assert config.entry_short_breakout_quality_reject_high_max == 0.5735
    assert config.entry_short_breakout_quality_reject_top_min == 0.582
    assert config.entry_short_breakout_quality_reject_top_max == 0.5925
    assert config.entry_long_breakout_quality_band_filter_enabled is False
    assert config.entry_long_breakout_quality_reject_low_min == 0.0
    assert config.entry_long_breakout_quality_reject_low_max == 0.0
    assert config.entry_long_breakout_quality_reject_mid_min == 0.0
    assert config.entry_long_breakout_quality_reject_mid_max == 0.0
    assert config.entry_long_breakout_quality_reject_high_min == 0.610
    assert config.entry_long_breakout_quality_reject_high_max == 0.655
    assert config.entry_long_breakout_quality_reject_top_min == 0.0
    assert config.entry_long_breakout_quality_reject_top_max == 0.0
    assert config.entry_long_breakout_htf_trend_filter_enabled is False
    assert config.entry_long_breakout_htf_h4_delta_min_points == 0.0
    assert config.entry_long_breakout_htf_d1_delta_min_points == 0.0
    assert config.entry_long_breakout_htf_sma_gap_min_points == 0.0
    assert config.entry_long_breakout_htf_sma_slope_min_points == 0.0
    assert config.entry_long_breakout_htf_breakout240_min == 0.0
    assert config.entry_long_range_quality_band_filter_enabled is False
    assert config.entry_long_range_quality_reject_low_min == 0.160
    assert config.entry_long_range_quality_reject_low_max == 0.16265
    assert config.entry_long_range_quality_reject_mid_min == 0.1684
    assert config.entry_long_range_quality_reject_mid_max == 0.1733
    assert config.sft_late_giveback_enabled is True
    assert config.sft_late_giveback_checkpoint.endswith("sft_late_giveback.pt")
    assert config.sft_late_giveback_device == "cpu"
    assert config.sft_late_giveback_score_threshold == 0.9974
    assert config.sft_late_giveback_operational is False
    assert config.management_take_profit_min_hold_bars == 34
    assert config.management_take_profit_hard_pnl_to_target == 0.92
    assert config.management_take_profit_soft_pnl_to_target == 0.66
    assert config.management_take_profit_soft_mfe_to_target == 0.82
    assert config.management_take_profit_retrace_fraction == 0.64
    assert config.management_time_decay_min_bars == 240
    assert config.management_time_decay_max_abs_pnl_to_stop == 0.12
    assert config.management_time_decay_max_mfe_to_target == 0.22
    assert config.management_long_activity_exit_enabled is True
    assert config.management_long_activity_exit_min_hold_bars == 420
    assert config.management_long_activity_exit_min_mfe_to_target == 0.34
    assert config.management_long_activity_exit_min_pnl_to_target == 0.16
    assert config.management_long_activity_exit_max_pnl_to_mfe == 0.52
    assert config.management_long_activity_exit_adverse_pressure == 0.08
    assert config.management_long_activity_oracle_agree_min_hold_bars == 540
    assert config.management_long_activity_oracle_agree_min_mfe_to_target == 0.42
    assert config.management_long_activity_oracle_agree_min_pnl_to_target == 0.22
    assert config.management_long_activity_oracle_agree_max_pnl_to_mfe == 0.40
    assert config.management_long_activity_oracle_agree_adverse_pressure == 0.11
    assert config.management_tp_extension_enabled is False
    assert config.management_tp_extension_min_hold_bars == 180
    assert config.management_tp_extension_min_mfe_to_target == 0.50
    assert config.management_tp_extension_min_pnl_to_target == 0.25
    assert config.management_tp_extension_min_retained_mfe == 0.60
    assert config.management_tp_extension_max_hold_bars == 960
    assert config.management_regime_flip_min_hold_bars == 34
    assert config.management_regime_flip_min_pnl_to_target == 0.50
    assert config.management_regime_flip_min_mfe_to_target == 0.62
    assert config.management_win_guard_min_mfe_to_target == 0.58
    assert config.management_win_guard_min_pnl_to_target == 0.34
    assert config.management_win_guard_max_pnl_to_mfe == 0.45
    assert config.entry_quality_floor == 0.12
    assert config.entry_long_quality_floor == 0.16
    assert config.entry_short_quality_floor == 0.26
    assert config.entry_quality_margin == 0.03
    assert config.entry_short_quality_margin == 0.08
    assert config.entry_short_regime_penalty_scale == 0.12
    assert config.reward_low_target_capture_penalty_scale == 0.32
    assert config.reward_low_mfe_capture_penalty_scale == 0.25
    assert config.reward_premature_winner_retrace_penalty_scale == 0.22
    assert config.learning_rate == 2.4e-4
    assert config.critic_learning_rate == 2.4e-4
    assert config.target_kl == 0.030
    assert config.kl_early_stop_enabled is True
    assert config.adaptive_lr_enabled is True
    assert config.adaptive_lr_min == 1e-5
    assert config.adaptive_lr_max == 9.6e-4
    assert config.adaptive_lr_up_factor == 1.08
    assert config.adaptive_lr_down_factor == 0.70
    assert config.adaptive_lr_low_clip_fraction == 0.06
    assert config.adaptive_lr_high_clip_fraction == 0.25
    assert config.adaptive_lr_early_stop_min_active_decisions == 128
    assert config.ppo_active_decision_normalization_enabled is True
    assert config.entry_choice_entropy_coef == 0.0
    assert config.critic_max_grad_norm == 0.5
    assert config.management_target_slot_only_mask_enabled is False
    assert config.management_risk_cut_min_hold_bars == 0
    assert config.management_risk_cut_max_pnl_to_stop == pytest.approx(1.0e9)
    assert config.management_risk_cut_min_atr_to_stop == pytest.approx(1.50)
    assert config.aux_loss_schedule_enabled is True
    assert config.entry_operational_coef_final == 0.14
    assert config.entry_operational_hold_weight == 0.30
    assert config.entry_operational_candidate_hold_weight == 0.80
    assert config.entry_operational_action_weight == 2.50
    assert config.entry_operational_label_smoothing == 0.02
    assert config.entry_split_supervision_enabled is True
    assert config.entry_split_use_raw_logits is True
    assert config.entry_gate_action_weight == 10.00
    assert config.entry_gate_candidate_hold_weight == 0.85
    assert config.entry_gate_dead_hold_weight == 0.005
    assert config.entry_gate_dead_hold_mass_cap == 0.03
    assert config.entry_gate_outcome_signal_enabled is True
    assert config.entry_gate_outcome_weight == 2.50
    assert config.entry_side_action_weight == 4.00
    assert config.entry_side_single_candidate_weight == 0.40
    assert config.entry_side_outcome_weight == 0.75
    assert config.entry_side_dense_outcome_enabled is True
    assert config.entry_side_dense_outcome_weight == 0.35
    assert config.entry_side_loss_weight == 0.80
    assert config.entry_side_label_smoothing == 0.02
    assert config.entry_semantic_coef == 0.08
    assert config.entry_semantic_coef_final == 0.04
    assert config.entry_semantic_label_smoothing == 0.05
    assert config.management_operational_coef_final == 0.35
    assert config.management_operational_label_smoothing == 0.02
    assert config.management_semantic_coef_final == 0.06
    assert config.management_semantic_label_smoothing == 0.02
    assert config.entry_outcome_coef_final == 0.0
    assert config.entry_supervision_decay_start_steps == 1_000_000
    assert config.entry_supervision_decay_end_steps == 2_000_000
    assert config.entry_supervision_competence_gate_enabled is False
    assert config.entry_supervision_competence_ema_decay == 0.90
    assert config.entry_supervision_min_candidate_action_rate == 0.02
    assert config.entry_supervision_min_advantage_margin == 0.0
    assert config.entry_supervision_rescue_coef_ratio == 0.025
    assert config.entry_supervision_rescue_max_coef_ratio == -1.0
    assert config.entry_supervision_max_zero_rollouts == 3
    assert config.entry_supervision_release_patience_updates == 0
    assert config.entry_supervision_rescue_end_steps == -1
    assert config.management_supervision_decay_start_steps == 1_000_000
    assert config.management_supervision_decay_end_steps == 3_000_000
    assert config.entry_supervision_apply_advisory_veto_to_targets is True
    assert config.event_weighted_supervision_enabled is True
    assert config.entry_realized_supervision_enabled is False
    assert config.entry_realized_loser_weight_floor == 0.20
    assert config.entry_operational_passive_hold_mass_cap == 0.20
    assert config.semantic_class_balance_power == 0.85
    assert config.semantic_class_weight_min == 0.35
    assert config.semantic_class_weight_max == 4.00
    assert config.management_operational_no_position_hold_weight == 0.02
    assert config.management_operational_in_position_hold_weight == 0.35
    assert config.management_operational_close_weight == 3.00
    assert config.management_semantic_no_exit_weight == 0.08
    assert config.entry_outcome_full_sequence_loss_enabled is True
    assert config.entry_outcome_non_candidate_weight == 0.02
    assert config.entry_outcome_non_candidate_mass_cap == 0.15
    assert config.entry_outcome_ranking_coef == 0.05
    assert config.entry_outcome_ranking_margin == 0.75
    assert config.supervised_confidence_penalty_coef == 0.010
    assert config.supervised_confidence_penalty_threshold == 0.985
    assert config.entry_confidence_penalty_coef == 0.025
    assert config.entry_confidence_penalty_threshold == 0.880
    assert config.obs_norm_oracle_contexts is True
    assert config.obs_norm_clip_oracle_context == 6.0


def test_cli_defaults_match_run81_tight_risk_config(monkeypatch):
    monkeypatch.setattr("sys.argv", ["gold_rl.train_recurrent_ppo_v1.py"])
    args = parse_args()

    assert args.experiment_tag == "RevivalRun81"
    assert args.bundle_path == "data/processed_gold_v1_s7_t16/dataset_bundle.npz"
    assert args.metadata_path == "data/processed_gold_v1_s7_t16/metadata.json"
    assert args.policy_init_checkpoint == ""
    assert args.policy_init_load_normalizer is True
    assert args.critic_stem_dim == 192
    assert args.critic_gru_hidden_dim == 128
    assert args.critic_uses_oracle_feature is True
    assert args.management_manual_close_deferral_bars == 0
    assert args.hybrid_gate_min_branch_weight == 0.20
    assert args.hybrid_gate_temperature == 1.75
    assert args.sequence_gate_balance_coef == 0.08
    assert args.sequence_gate_balance_coef_final == 0.08
    assert args.sequence_gate_min_entropy == 0.62
    assert args.sequence_gate_min_retnet_weight == 0.35
    assert args.entry_uses_position_embedding is False
    assert args.decision_fusion_enabled is False
    assert args.decision_fusion_hidden_dim == 224
    assert args.oracle_entry_residual_enabled is False
    assert args.oracle_entry_residual_hidden_dim == 32
    assert args.oracle_entry_residual_cap == 0.25
    assert args.update_epochs == 6
    assert args.gamma == 0.997
    assert args.gae_lambda == 0.95
    assert args.critic_learning_rate == 2.4e-4
    assert args.critic_max_grad_norm == 0.5
    assert args.management_target_slot_only_mask_enabled is False
    assert args.management_risk_cut_min_hold_bars == 0
    assert args.management_risk_cut_max_pnl_to_stop == pytest.approx(1.0e9)
    assert args.management_risk_cut_min_atr_to_stop == pytest.approx(1.50)
    assert args.ppo_active_decision_normalization_enabled is True
    assert args.entry_choice_entropy_coef == 0.0
    assert args.target_kl == 0.030
    assert args.adaptive_lr_max == 9.6e-4
    assert args.adaptive_lr_up_factor == 1.08
    assert args.adaptive_lr_down_factor == 0.70
    assert args.adaptive_lr_low_clip_fraction == 0.06
    assert args.adaptive_lr_high_clip_fraction == 0.25
    assert args.adaptive_lr_early_stop_min_active_decisions == 128
    assert args.aux_loss_schedule_enabled is True
    assert args.entry_supervision_competence_gate_enabled is False
    assert args.entry_supervision_rescue_max_coef_ratio == -1.0
    assert args.entry_supervision_max_zero_rollouts == 3
    assert args.entry_supervision_release_patience_updates == 0
    assert args.entry_supervision_rescue_end_steps == -1
    assert args.oracle_coef == 0.09
    assert args.oracle_class_weight_power == 1.00
    assert args.oracle_class_weight_min == 0.75
    assert args.oracle_class_weight_max == 3.00
    assert args.oracle_no_edge_loss_weight == 0.18
    assert args.oracle_pseudo_label_threshold == 0.50
    assert args.oracle_aux_batch_sequences == 8
    assert args.oracle_aux_loss_mix == 0.25
    assert args.oracle_independent_side_targets_enabled is True
    assert args.oracle_usage_coef == 0.14
    assert args.oracle_agreement_coef == 0.06
    assert args.oracle_prior_strength == 2.00
    assert args.oracle_prior_fast_weight == 0.10
    assert args.oracle_prior_mid_weight == 0.35
    assert args.oracle_prior_slow_weight == 0.55
    assert args.oracle_prior_min_strength == 0.40
    assert args.oracle_prior_min_activeness == 0.35
    assert args.oracle_prior_hold_strength == 2.25
    assert args.oracle_prior_opposite_penalty == 0.60
    assert args.oracle_weak_long_penalty_enabled is False
    assert args.oracle_weak_long_penalty_floor_score == 0.03
    assert args.oracle_weak_long_penalty_target_score == 0.05
    assert args.oracle_weak_long_buy_penalty == 0.45
    assert args.oracle_weak_long_hold_bonus == 0.25
    assert args.oracle_mid_long_penalty_enabled is True
    assert args.oracle_mid_long_penalty_min_score == 0.05
    assert args.oracle_mid_long_penalty_max_score == 0.11
    assert args.oracle_mid_long_buy_penalty == 0.75
    assert args.oracle_mid_long_hold_bonus == 0.45
    assert args.decision_oracle_feature_scale == 0.00
    assert args.entry_operational_coef_final == 0.14
    assert args.entry_operational_hold_weight == 0.30
    assert args.entry_operational_candidate_hold_weight == 0.80
    assert args.entry_operational_label_smoothing == 0.02
    assert args.entry_split_supervision_enabled is True
    assert args.entry_split_use_raw_logits is True
    assert args.entry_gate_action_weight == 10.00
    assert args.entry_gate_candidate_hold_weight == 0.85
    assert args.entry_gate_dead_hold_weight == 0.005
    assert args.entry_gate_dead_hold_mass_cap == 0.03
    assert args.entry_gate_outcome_signal_enabled is True
    assert args.entry_gate_outcome_weight == 2.50
    assert args.entry_side_action_weight == 4.00
    assert args.entry_side_single_candidate_weight == 0.40
    assert args.entry_side_outcome_weight == 0.75
    assert args.entry_side_dense_outcome_enabled is True
    assert args.entry_side_dense_outcome_weight == 0.35
    assert args.entry_side_loss_weight == 0.80
    assert args.entry_side_label_smoothing == 0.02
    assert args.entry_semantic_coef == 0.08
    assert args.entry_semantic_coef_final == 0.04
    assert args.entry_semantic_label_smoothing == 0.05
    assert args.management_operational_coef_final == 0.35
    assert args.management_operational_label_smoothing == 0.02
    assert args.management_semantic_coef_final == 0.06
    assert args.management_semantic_label_smoothing == 0.02
    assert args.entry_outcome_enabled is False
    assert args.entry_outcome_coef == 0.0
    assert args.entry_outcome_coef_final == 0.0
    assert args.entry_outcome_class_weight_power == 0.75
    assert args.entry_outcome_class_weight_min == 0.70
    assert args.entry_outcome_class_weight_max == 4.00
    assert args.entry_outcome_prior_strength == 0.35
    assert args.entry_outcome_hold_strength == 0.20
    assert args.entry_outcome_veto_enabled is False
    assert args.entry_outcome_veto_bad_prob == 0.68
    assert args.entry_outcome_veto_good_prob == 0.18
    assert args.entry_outcome_veto_bad_prob_long == -1.0
    assert args.entry_outcome_veto_good_prob_long == -1.0
    assert args.entry_outcome_veto_bad_prob_short == -1.0
    assert args.entry_outcome_veto_good_prob_short == -1.0
    assert args.entry_outcome_veto_min_scale == 0.95
    assert args.entry_outcome_target_mode == "resolution_matched_path_ev"
    assert args.entry_outcome_horizon_bars == 960
    assert args.entry_outcome_neutral_ev_band_points == 0.25
    assert args.oracle_disagree_veto_enabled is True
    assert args.oracle_disagree_veto_threshold_short == -0.20
    assert args.oracle_disagree_veto_threshold_long == -0.03
    assert args.oracle_short_confirmation_required is False
    assert args.oracle_short_confirmation_max_score == -0.05
    assert args.oracle_short_confirmation_min_prob == 0.0
    assert args.oracle_long_confirmation_required is False
    assert args.oracle_long_confirmation_min_score == 0.03
    assert args.oracle_long_confirmation_min_prob == 0.0
    assert args.entry_confidence_penalty_coef == 0.025
    assert args.entry_confidence_penalty_threshold == 0.880
    assert args.sft_late_giveback_score_threshold == 0.9974
    assert args.sft_late_giveback_operational is False
    assert args.management_time_decay_min_bars == 240
    assert args.management_time_decay_max_abs_pnl_to_stop == 0.12
    assert args.management_time_decay_max_mfe_to_target == 0.22
    assert args.management_long_activity_exit_enabled is True
    assert args.management_long_activity_exit_min_hold_bars == 420
    assert args.management_long_activity_exit_min_mfe_to_target == 0.34
    assert args.management_long_activity_exit_min_pnl_to_target == 0.16
    assert args.management_long_activity_exit_max_pnl_to_mfe == 0.52
    assert args.management_long_activity_exit_adverse_pressure == 0.08
    assert args.management_long_activity_oracle_agree_min_hold_bars == 540
    assert args.management_long_activity_oracle_agree_min_mfe_to_target == 0.42
    assert args.management_long_activity_oracle_agree_min_pnl_to_target == 0.22
    assert args.management_long_activity_oracle_agree_max_pnl_to_mfe == 0.40
    assert args.management_long_activity_oracle_agree_adverse_pressure == 0.11
    assert args.management_tp_extension_enabled is False
    assert args.management_tp_extension_min_hold_bars == 180
    assert args.management_tp_extension_min_mfe_to_target == 0.50
    assert args.management_tp_extension_min_pnl_to_target == 0.25
    assert args.management_tp_extension_min_retained_mfe == 0.60
    assert args.management_tp_extension_max_hold_bars == 960
    assert args.obs_norm_oracle_contexts is True
    assert args.obs_norm_clip_oracle_context == 6.0
    assert args.entry_quality_floor == 0.12
    assert args.entry_long_quality_floor == 0.16
    assert args.entry_short_quality_floor == 0.26
    assert tuple(args.entry_long_disabled_semantics) == ("trend_pullback", "continuation_momentum")
    assert args.entry_long_breakout_quality_reject_low_min == 0.0
    assert args.entry_long_breakout_quality_reject_low_max == 0.0
    assert args.entry_long_breakout_quality_reject_mid_min == 0.0
    assert args.entry_long_breakout_quality_reject_mid_max == 0.0
    assert args.entry_long_breakout_quality_reject_top_min == 0.0
    assert args.entry_long_breakout_quality_reject_top_max == 0.0
    assert args.entry_short_breakout_quality_band_filter_enabled is False
    assert args.entry_short_breakout_quality_reject_low_min == 0.42
    assert args.entry_short_breakout_quality_reject_low_max == 0.48
    assert args.entry_short_breakout_quality_reject_mid_min == 0.538
    assert args.entry_short_breakout_quality_reject_mid_max == 0.545
    assert args.entry_short_breakout_quality_reject_high_min == 0.557
    assert args.entry_short_breakout_quality_reject_high_max == 0.5735
    assert args.entry_short_breakout_quality_reject_top_min == 0.582
    assert args.entry_short_breakout_quality_reject_top_max == 0.5925
    assert args.entry_long_breakout_quality_band_filter_enabled is False
    assert args.entry_long_breakout_quality_reject_high_min == 0.610
    assert args.entry_long_breakout_quality_reject_high_max == 0.655
    assert args.entry_long_breakout_htf_trend_filter_enabled is False
    assert args.entry_long_breakout_htf_h4_delta_min_points == 0.0
    assert args.entry_long_breakout_htf_d1_delta_min_points == 0.0
    assert args.entry_long_breakout_htf_sma_gap_min_points == 0.0
    assert args.entry_long_breakout_htf_sma_slope_min_points == 0.0
    assert args.entry_long_breakout_htf_breakout240_min == 0.0
    assert args.entry_long_range_quality_band_filter_enabled is False
    assert args.entry_long_range_quality_reject_low_min == 0.160
    assert args.entry_long_range_quality_reject_low_max == 0.16265
    assert args.entry_long_range_quality_reject_mid_min == 0.1684
    assert args.entry_long_range_quality_reject_mid_max == 0.1733
    assert args.entry_quality_margin == 0.03
    assert args.entry_short_quality_margin == 0.08
    assert args.entry_short_regime_penalty_scale == 0.12
    assert args.event_weighted_supervision_enabled is True
    assert args.entry_realized_supervision_enabled is False
    assert args.entry_realized_loser_weight_floor == 0.20
    assert args.entry_supervision_apply_advisory_veto_to_targets is True
    assert args.semantic_class_balance_power == 0.85
    assert args.semantic_class_weight_min == 0.35
    assert args.semantic_class_weight_max == 4.00
    assert args.management_operational_close_weight == 3.00
    assert args.entry_outcome_full_sequence_loss_enabled is True
    assert args.entry_outcome_non_candidate_weight == 0.02
    assert args.entry_outcome_non_candidate_mass_cap == 0.15
    assert args.entry_outcome_ranking_coef == 0.05
    assert args.entry_outcome_ranking_margin == 0.75
    assert args.late_continuation_unresolved_is_negative is False
    assert args.supervised_confidence_penalty_threshold == 0.985
    assert args.reward_low_target_capture_penalty_scale == 0.32
    assert args.reward_low_mfe_capture_penalty_scale == 0.25
    assert args.reward_premature_winner_retrace_penalty_scale == 0.22


def test_policy_init_can_reset_normalizer_to_current_metadata(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["gold_rl.train_recurrent_ppo_v1.py", "--policy-init-reset-normalizer"],
    )

    args = parse_args()
    config = build_config(args)

    assert args.policy_init_load_normalizer is False
    assert config.policy_init_load_normalizer is False


def test_rollout_diagnostics_include_entry_credit_assignment():
    trainer = RecurrentPPOTrainer.__new__(RecurrentPPOTrainer)

    diagnostics = RecurrentPPOTrainer._build_rollout_diagnostics(
        trainer,
        actions={
            "entry_operational": np.asarray([1, 0, 1, 2], dtype=np.int64),
            "management_operational": np.asarray([0, 0, 1, 0], dtype=np.int64),
        },
        start_snapshot={
            "entry_count_global": 10,
            "trade_count_global": 20,
            "manual_close_count_global": 18,
            "auto_tp_count_global": 1,
            "auto_stop_count_global": 1,
            "invalid_action_count_global": 0,
        },
        end_snapshot={
            "entry_count_global": 12,
            "trade_count_global": 21,
            "manual_close_count_global": 19,
            "auto_tp_count_global": 1,
            "auto_stop_count_global": 1,
            "invalid_action_count_global": 0,
            "open_positions_current": 1,
        },
        management_targets=[0, 0, 1, 0],
        values=np.asarray([0.10, 0.20, 0.15, 0.25], dtype=np.float32),
        advantages=np.asarray([-0.20, 0.40, -0.10, 0.60], dtype=np.float32),
        returns=np.asarray([-0.10, 0.60, 0.05, 0.85], dtype=np.float32),
        rewards=np.asarray([0.00, 0.10, -0.02, 0.05], dtype=np.float32),
        oracle_directional_scores=np.asarray([0.00, -0.20, 0.02, 0.15], dtype=np.float32),
    )

    assert diagnostics["entry_event_count"] == 2
    assert diagnostics["short_entry_count"] == 1
    assert diagnostics["long_entry_count"] == 1
    assert diagnostics["entry_event_advantage_mean"] == pytest.approx(0.50)
    assert diagnostics["short_entry_advantage_mean"] == pytest.approx(0.40)
    assert diagnostics["long_entry_advantage_mean"] == pytest.approx(0.60)
    assert diagnostics["entry_hold_advantage_mean"] == pytest.approx(-0.15)
    assert diagnostics["entry_event_value_next_delta_mean"] == pytest.approx(-0.05)
    assert diagnostics["entry_event_oracle_score_mean"] == pytest.approx(-0.025)
    assert diagnostics["advantage_raw_mean"] == pytest.approx(0.175)
    assert diagnostics["advantage_raw_std"] == pytest.approx(np.asarray([-0.20, 0.40, -0.10, 0.60], dtype=np.float32).std())
    assert diagnostics["return_std"] == pytest.approx(np.asarray([-0.10, 0.60, 0.05, 0.85], dtype=np.float32).std())


def test_log_entry_credit_events_writes_raw_and_normalized_advantage():
    records: list[tuple[str, dict]] = []
    trainer = RecurrentPPOTrainer.__new__(RecurrentPPOTrainer)
    trainer.config = SimpleNamespace(gamma=0.99, gae_lambda=0.95)
    trainer.logger = SimpleNamespace(log=lambda event, payload: records.append((event, payload)))

    RecurrentPPOTrainer._log_entry_credit_events(
        trainer,
        entry_credit_refs=[
            {
                "step_idx": 1,
                "run_id": "runA",
                "episode_id": 1,
                "episode_step": 10,
                "slot_id": 1,
                "trade_id": 42,
                "bar_index": 100,
                "side": 1,
                "side_label": "long",
            }
        ],
        values=np.asarray([0.10, 0.20, 0.30], dtype=np.float32),
        advantages=np.asarray([-0.20, 0.40, 0.60], dtype=np.float32),
        returns=np.asarray([-0.10, 0.60, 0.90], dtype=np.float32),
        rewards=np.asarray([0.00, 0.10, 0.05], dtype=np.float32),
        dones=np.asarray([0.0, 0.0, 0.0], dtype=np.float32),
        oracle_directional_scores=np.asarray([0.0, 0.12, 0.2], dtype=np.float32),
    )

    assert len(records) == 1
    event, payload = records[0]
    assert event == "entry_credit"
    assert payload["trade_id"] == 42
    assert payload["advantage_raw"] == pytest.approx(0.40)
    assert payload["value_next_delta"] == pytest.approx(0.10)
    assert payload["rollout_adv_std"] > 0.0
    assert payload["advantage_normalized"] == pytest.approx(
        (0.40 - payload["rollout_adv_mean"]) / (payload["rollout_adv_std"] + 1e-8)
    )


def test_run63_oracle_loss_accepts_explicit_independent_side_targets():
    config = RecurrentPPOConfig(oracle_no_edge_loss_weight=0.25)
    trainer = SimpleNamespace(config=config)
    logits = torch.tensor(
        [[3.0, -3.0], [-2.0, -2.0], [-3.0, 3.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    targets = torch.tensor([0, 1, 2], dtype=torch.long)
    side_targets = torch.tensor([[1.0, 0.0], [0.0, 0.0], [1.0, 1.0]], dtype=torch.float32)
    pos_weight = torch.ones(2, dtype=torch.float32)

    loss = RecurrentPPOTrainer._oracle_loss(trainer, logits, targets, pos_weight, side_targets=side_targets)
    loss.backward()

    assert torch.isfinite(loss)
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[1].abs().sum() < logits.grad[0].abs().sum()
    assert logits.grad[2, 0] < 0.0
    assert logits.grad[2, 1] < 0.0


def test_run63_oracle_side_targets_are_independent_not_mutually_exclusive():
    n = 8
    bundle = {
        "high": np.full(n, 20.0, dtype=np.float32),
        "low": np.zeros(n, dtype=np.float32),
        "close": np.full(n, 10.0, dtype=np.float32),
        "valid_mask": np.ones(n, dtype=bool),
        "oracle_target_fast": np.ones(n, dtype=np.int8),
        "oracle_target_mid": np.ones(n, dtype=np.int8),
        "oracle_target_slow": np.ones(n, dtype=np.int8),
    }
    metadata = {
        "labels": {"oracle": ["short_edge", "no_edge", "long_edge"]},
        "notes": {
            "oracle_target_horizons": {
                "fast": {"bars": 2},
                "mid": {"bars": 2},
                "slow": {"bars": 2},
            },
            "oracle_edge_thresholds": {
                name: {"mfe_to_target": 0.5, "max_mae_to_stop": 2.0, "min_edge_score": -1.0}
                for name in ("fast", "mid", "slow")
            },
            "oracle_target_economics": {
                "stop_points": 10.0,
                "target_points": 10.0,
                "adverse_weight": 0.0,
            },
        },
    }
    trainer = SimpleNamespace(
        config=RecurrentPPOConfig(oracle_independent_side_targets_enabled=True),
        env=SimpleNamespace(bundle=bundle, metadata=metadata),
        env_config=SimpleNamespace(point_size=1.0, stop_points=10.0, target_points=10.0),
    )

    targets = RecurrentPPOTrainer._build_oracle_side_targets_by_horizon(trainer)

    np.testing.assert_array_equal(targets["fast"][0], np.array([1.0, 1.0], dtype=np.float32))
    np.testing.assert_array_equal(targets["mid"][0], np.array([1.0, 1.0], dtype=np.float32))
    np.testing.assert_array_equal(targets["slow"][-1], np.array([0.0, 0.0], dtype=np.float32))


def test_entry_semantic_metrics_separate_raw_learning_from_masked_execution():
    labels = (
        "breakout_expansion",
        "trend_pullback",
        "continuation_momentum",
        "reversal_rejection",
        "range_reversion",
        "hedge_probe",
        "no_edge",
    )
    trainer = SimpleNamespace(env=SimpleNamespace(metadata={"labels": {"entry_semantic": labels}}))
    trainer._entry_semantic_head_metrics = RecurrentPPOTrainer._entry_semantic_head_metrics.__get__(trainer)
    trainer._rate = RecurrentPPOTrainer._rate
    trainer._safe_mean = RecurrentPPOTrainer._safe_mean
    trainer._action_counts = RecurrentPPOTrainer._action_counts
    trainer._confusion_counts = RecurrentPPOTrainer._confusion_counts

    masks = torch.zeros(1, 4, 7, dtype=torch.bool)
    masks[0, 0, 6] = True
    masks[0, 1, :6] = True
    masks[0, 2, 6] = True
    masks[0, 3, 6] = True
    rollout = SimpleNamespace(
        actions={
            "entry_operational": torch.tensor([[1, 2, 1, 1]]),
            "entry_semantic": torch.tensor([[6, 4, 6, 6]]),
        },
        entry_semantic_targets=torch.tensor([[0, 4, 3, -1]]),
        entry_selected_quality=torch.tensor([[0.4, 0.5, 0.6, 0.0]], dtype=torch.float32),
        action_masks={"entry_semantic": masks},
    )
    evaluation = {
        "entry_semantic": {
            "predictions": [6, 4, 6, 6],
            "raw_predictions": [0, 4, 4, 6],
            "entropy_mean": 0.01,
            "confidence_mean": 0.99,
            "raw_entropy_mean": 0.9,
            "raw_confidence_mean": 0.7,
        }
    }

    metrics = trainer._entry_semantic_head_metrics(
        rollout,
        evaluation,
        {"loss_entry_semantic": 0.25, "entry_semantic_coef_effective": 0.06},
        {},
    )

    assert metrics["opportunity_relevant_steps"] == 3
    assert metrics["executable_relevant_steps"] == 1
    assert metrics["masked_target_steps"] == 2
    assert metrics["target_enabled_rate"] == pytest.approx(1 / 3)
    assert metrics["masked_target_rate"] == pytest.approx(2 / 3)
    assert metrics["mask_forced_no_edge_rate"] == pytest.approx(2 / 3)
    assert metrics["accuracy_pred"] == pytest.approx(1 / 3)
    assert metrics["raw_accuracy_pred"] == pytest.approx(2 / 3)
    assert metrics["accuracy_pred_executable"] == pytest.approx(1.0)
    assert metrics["raw_accuracy_pred_executable"] == pytest.approx(1.0)
    assert metrics["raw_confusion_pred_vs_target"]["breakout_expansion"]["breakout_expansion"] == 1
    assert metrics["confusion_pred_vs_target"]["breakout_expansion"]["no_edge"] == 1


def test_cli_build_config_and_env_activity_defaults_stay_in_sync(monkeypatch):
    monkeypatch.setattr("sys.argv", ["gold_rl.train_recurrent_ppo_v1.py"])
    args = parse_args()
    config = build_config(args)
    env_config = RevivalConfig()

    fields = (
        "entry_quality_floor",
        "entry_long_quality_floor",
        "entry_short_quality_floor",
        "entry_quality_margin",
        "entry_short_quality_margin",
        "entry_long_trend_pullback_quality_floor",
        "entry_long_disabled_semantics",
        "entry_short_disabled_semantics",
        "entry_side_filter",
        "entry_short_breakout_quality_band_filter_enabled",
        "entry_short_breakout_quality_reject_low_min",
        "entry_short_breakout_quality_reject_low_max",
        "entry_short_breakout_quality_reject_mid_min",
        "entry_short_breakout_quality_reject_mid_max",
        "entry_short_breakout_quality_reject_high_min",
        "entry_short_breakout_quality_reject_high_max",
        "entry_long_breakout_htf_trend_filter_enabled",
        "entry_long_breakout_htf_h4_delta_min_points",
        "entry_long_breakout_htf_d1_delta_min_points",
        "entry_long_breakout_htf_sma_gap_min_points",
        "entry_long_breakout_htf_sma_slope_min_points",
        "entry_long_breakout_htf_breakout240_min",
        "session_breakdown_discovery_enabled",
        "session_breakdown_discovery_start_minute",
        "session_breakdown_discovery_end_minute",
        "session_breakdown_discovery_impulse_bars",
        "session_breakdown_discovery_impulse_atr_multiple",
        "session_breakdown_discovery_breakout_lookback_bars",
        "session_breakdown_discovery_armed_bars",
        "session_breakdown_discovery_max_close_location",
        "session_breakdown_discovery_stop_atr_multiple",
        "session_breakdown_discovery_max_hold_bars",
        "session_breakdown_discovery_max_entries_per_day",
        "session_breakdown_discovery_min_entry_gap_bars",
        "session_breakdown_max_concurrent_positions",
        "session_breakdown_source_slot_routing_enabled",
        "management_target_slot_only_mask_enabled",
        "management_manual_close_deferral_bars",
        "management_risk_cut_min_hold_bars",
        "management_risk_cut_max_pnl_to_stop",
        "management_risk_cut_min_atr_to_stop",
        "management_time_decay_min_bars",
        "management_time_decay_max_abs_pnl_to_stop",
        "management_time_decay_max_mfe_to_target",
        "management_long_activity_exit_min_hold_bars",
        "management_long_activity_exit_min_mfe_to_target",
        "management_long_activity_exit_min_pnl_to_target",
        "management_long_activity_exit_max_pnl_to_mfe",
        "management_long_activity_exit_adverse_pressure",
        "management_long_activity_oracle_agree_min_hold_bars",
        "management_long_activity_oracle_agree_min_mfe_to_target",
        "management_long_activity_oracle_agree_min_pnl_to_target",
        "management_long_activity_oracle_agree_max_pnl_to_mfe",
        "management_long_activity_oracle_agree_adverse_pressure",
        "management_tp_extension_enabled",
        "management_tp_extension_min_hold_bars",
        "management_tp_extension_min_mfe_to_target",
        "management_tp_extension_min_pnl_to_target",
        "management_tp_extension_min_retained_mfe",
        "management_tp_extension_max_hold_bars",
        "reward_shift_execution_cost_to_entry",
    )
    for field in fields:
        assert getattr(args, field) == getattr(config, field)
        assert getattr(config, field) == getattr(env_config, field)
    assert (
        config.adaptive_lr_early_stop_min_active_decisions
        == args.adaptive_lr_early_stop_min_active_decisions
    )
    assert (
        config.entry_supervision_release_patience_updates
        == args.entry_supervision_release_patience_updates
    )
    assert (
        config.entry_supervision_rescue_end_steps
        == args.entry_supervision_rescue_end_steps
    )


@pytest.mark.parametrize(
    ("field", "invalid"),
    (
        ("adaptive_lr_early_stop_min_active_decisions", -1),
        ("entry_supervision_release_patience_updates", -1),
        ("entry_supervision_rescue_end_steps", -2),
    ),
)
def test_build_config_rejects_invalid_trainer_control_bounds(
    monkeypatch,
    field,
    invalid,
):
    monkeypatch.setattr("sys.argv", ["gold_rl.train_recurrent_ppo_v1.py"])
    args = parse_args()
    setattr(args, field, invalid)

    with pytest.raises(ValueError):
        build_config(args)


def test_auxiliary_coefficients_decay_supervision_and_grow_enabled_outcome():
    config = RecurrentPPOConfig(
        entry_outcome_enabled=True,
        entry_outcome_coef=0.16,
        entry_outcome_coef_final=0.30,
        entry_outcome_warmup_steps=0,
    )
    trainer = _fake_trainer_with_optimizer(config)

    trainer.state.global_step = 0
    start = trainer._effective_auxiliary_coefficients()
    assert start["entry_operational"] == config.entry_operational_coef
    assert start["entry_semantic"] == config.entry_semantic_coef
    assert start["management_operational"] == config.management_operational_coef
    assert start["management_semantic"] == config.management_semantic_coef
    assert start["entry_outcome"] == config.entry_outcome_coef

    trainer.state.global_step = 1_500_000
    mid = trainer._effective_auxiliary_coefficients()
    assert config.entry_operational_coef_final < mid["entry_operational"] < config.entry_operational_coef
    assert config.entry_semantic_coef_final < mid["entry_semantic"] < config.entry_semantic_coef
    assert config.management_operational_coef_final < mid["management_operational"] < config.management_operational_coef
    assert config.management_semantic_coef_final < mid["management_semantic"] < config.management_semantic_coef
    assert config.entry_outcome_coef < mid["entry_outcome"] < config.entry_outcome_coef_final

    trainer.state.global_step = 3_000_000
    end = trainer._effective_auxiliary_coefficients()
    assert end["entry_operational"] == pytest.approx(config.entry_operational_coef_final)
    assert end["entry_semantic"] == pytest.approx(config.entry_semantic_coef_final)
    assert end["management_operational"] == pytest.approx(config.management_operational_coef_final)
    assert end["management_semantic"] == pytest.approx(config.management_semantic_coef_final)
    assert end["entry_outcome"] == pytest.approx(config.entry_outcome_coef_final)


def test_entry_supervision_competence_gate_rescues_and_releases_teacher():
    config = RecurrentPPOConfig(
        entry_operational_coef=0.04,
        entry_operational_coef_final=0.0,
        entry_supervision_decay_start_steps=100,
        entry_supervision_decay_end_steps=200,
        entry_supervision_competence_gate_enabled=True,
        entry_supervision_min_candidate_action_rate=0.02,
        entry_supervision_min_advantage_margin=0.0,
        entry_supervision_rescue_coef_ratio=0.025,
        entry_supervision_max_zero_rollouts=3,
    )
    trainer = _fake_trainer_with_optimizer(config)
    trainer.state.global_step = 300
    trainer.state.entry_competence_ema_initialized = True
    trainer.state.entry_candidate_action_rate_ema = 0.0
    trainer.state.entry_advantage_margin_ema = -0.01
    trainer.state.entry_zero_rollout_streak = 3

    rescued = trainer._effective_auxiliary_coefficients()
    assert rescued["entry_operational_scheduled"] == 0.0
    assert rescued["entry_operational"] == pytest.approx(0.001)
    assert rescued["entry_supervision_competence_gate_active"] == 1.0

    trainer.state.entry_candidate_action_rate_ema = 0.10
    trainer.state.entry_advantage_margin_ema = 0.001
    trainer.state.entry_zero_rollout_streak = 0
    released = trainer._effective_auxiliary_coefficients()
    assert released["entry_operational"] == 0.0
    assert released["entry_supervision_competence_gate_active"] == 0.0


def test_entry_supervision_rescue_scales_with_action_rate_deficit():
    config = RecurrentPPOConfig(
        entry_operational_coef=0.04,
        entry_operational_coef_final=0.0,
        entry_supervision_decay_start_steps=100,
        entry_supervision_decay_end_steps=200,
        entry_supervision_competence_gate_enabled=True,
        entry_supervision_min_candidate_action_rate=0.12,
        entry_supervision_min_advantage_margin=0.0,
        entry_supervision_rescue_coef_ratio=0.05,
        entry_supervision_rescue_max_coef_ratio=0.15,
        entry_supervision_max_zero_rollouts=3,
    )
    trainer = _fake_trainer_with_optimizer(config)
    trainer.state.global_step = 300
    trainer.state.entry_competence_ema_initialized = True
    trainer.state.entry_candidate_action_rate_ema = 0.09
    trainer.state.entry_advantage_margin_ema = 0.001
    trainer.state.entry_zero_rollout_streak = 0

    proportional = trainer._effective_auxiliary_coefficients()
    assert proportional["entry_operational_scheduled"] == 0.0
    assert proportional["entry_supervision_rescue_base_coef"] == pytest.approx(0.002)
    assert proportional["entry_supervision_rescue_max_coef"] == pytest.approx(0.006)
    assert proportional["entry_supervision_rescue_deficit_ratio"] == pytest.approx(0.25)
    assert proportional["entry_supervision_rescue_applied_coef"] == pytest.approx(0.003)
    assert proportional["entry_operational"] == pytest.approx(0.003)

    trainer.state.entry_candidate_action_rate_ema = 0.0
    trainer.state.entry_zero_rollout_streak = 3
    emergency = trainer._effective_auxiliary_coefficients()
    assert emergency["entry_operational"] == pytest.approx(0.006)

    trainer.state.entry_candidate_action_rate_ema = 0.12
    trainer.state.entry_zero_rollout_streak = 0
    released = trainer._effective_auxiliary_coefficients()
    assert released["entry_operational"] == 0.0
    assert released["entry_supervision_competence_gate_active"] == 0.0
    assert released["entry_supervision_rescue_applied_coef"] == 0.0


def test_entry_supervision_rescue_releases_permanently_after_competence_hysteresis():
    config = RecurrentPPOConfig(
        entry_operational_coef=0.04,
        entry_operational_coef_final=0.0,
        entry_supervision_decay_start_steps=100,
        entry_supervision_decay_end_steps=200,
        entry_supervision_competence_gate_enabled=True,
        entry_supervision_competence_ema_decay=0.0,
        entry_supervision_min_candidate_action_rate=0.02,
        entry_supervision_min_advantage_margin=0.0,
        entry_supervision_rescue_coef_ratio=0.025,
        entry_supervision_release_patience_updates=3,
        entry_supervision_rescue_end_steps=1_000,
    )
    trainer = _fake_trainer_with_optimizer(config)
    trainer.state.global_step = 300
    competent_metrics = {
        "entry_split_candidate_rate": 0.10,
        "rollout_entries_opened": 1.0,
        "entry_event_count": 1.0,
        "entry_event_advantage_mean": 0.01,
        "entry_hold_advantage_mean": 0.0,
    }

    first = trainer._update_entry_supervision_competence(
        competent_metrics,
        rollout_steps=100,
    )
    second = trainer._update_entry_supervision_competence(
        competent_metrics,
        rollout_steps=100,
    )
    third = trainer._update_entry_supervision_competence(
        competent_metrics,
        rollout_steps=100,
    )

    assert first["entry_supervision_rescue_released"] == 0.0
    assert second["entry_supervision_rescue_released"] == 0.0
    assert third["entry_supervision_rescue_released"] == 1.0
    assert trainer.state.entry_supervision_rescue_release_reason == "competence_hysteresis"

    trainer._update_entry_supervision_competence(
        {
            "entry_split_candidate_rate": 0.10,
            "rollout_entries_opened": 0.0,
            "entry_event_count": 0.0,
        },
        rollout_steps=100,
    )
    after_regression = trainer._effective_auxiliary_coefficients()
    assert after_regression["entry_supervision_rescue_released"] == 1.0
    assert after_regression["entry_supervision_rescue_available"] == 0.0
    assert after_regression["entry_operational"] == 0.0


def test_entry_supervision_rescue_hard_deadline_is_irrevocable():
    config = RecurrentPPOConfig(
        entry_operational_coef=0.04,
        entry_operational_coef_final=0.0,
        entry_supervision_decay_start_steps=100,
        entry_supervision_decay_end_steps=200,
        entry_supervision_competence_gate_enabled=True,
        entry_supervision_release_patience_updates=8,
        entry_supervision_rescue_end_steps=300,
    )
    trainer = _fake_trainer_with_optimizer(config)
    trainer.state.global_step = 300

    result = trainer._update_entry_supervision_competence(
        {
            "entry_split_candidate_rate": 0.10,
            "rollout_entries_opened": 0.0,
            "entry_event_count": 0.0,
        },
        rollout_steps=100,
    )

    assert result["entry_supervision_rescue_released"] == 1.0
    assert result["entry_supervision_rescue_available"] == 0.0
    assert result["entry_supervision_rescue_release_reason"] == "hard_end_step"
    assert trainer._effective_auxiliary_coefficients()["entry_operational"] == 0.0


def test_kl_early_stop_uses_target_multiplier():
    config = RecurrentPPOConfig(target_kl=0.03, kl_early_stop_multiplier=2.0)
    trainer = _fake_trainer_with_optimizer(config)

    assert trainer._kl_early_stop_threshold() == 0.06
    assert trainer._kl_early_stop_triggered(0.061) is True
    assert trainer._kl_early_stop_triggered(0.059) is False


def test_adaptive_lr_increases_when_kl_and_clip_are_low():
    config = RecurrentPPOConfig(learning_rate=1.0e-4, adaptive_lr_max=2.4e-4)
    trainer = _fake_trainer_with_optimizer(config)

    result = trainer._adapt_learning_rate(
        approx_kl=0.001,
        clip_fraction=0.01,
        early_stopped=False,
    )

    assert result["learning_rate_action"] == "up"
    assert trainer._current_learning_rate() > 1.0e-4
    assert trainer._current_learning_rate() <= config.adaptive_lr_max


def test_adaptive_lr_decreases_on_high_kl_or_early_stop():
    config = RecurrentPPOConfig(learning_rate=2.4e-4, adaptive_lr_min=1.0e-5)
    trainer = _fake_trainer_with_optimizer(config)

    result = trainer._adapt_learning_rate(
        approx_kl=0.2,
        clip_fraction=0.01,
        early_stopped=True,
    )

    assert result["learning_rate_action"] == "down"
    assert trainer._current_learning_rate() < 2.4e-4
    assert trainer._current_learning_rate() >= config.adaptive_lr_min


def test_adaptive_lr_holds_after_low_sample_kl_early_stop():
    config = RecurrentPPOConfig(
        learning_rate=2.4e-4,
        target_kl=0.03,
        adaptive_lr_early_stop_min_active_decisions=128,
    )
    trainer = _fake_trainer_with_optimizer(config)

    result = trainer._adapt_learning_rate(
        approx_kl=0.02,
        clip_fraction=0.10,
        early_stopped=True,
        early_stop_active_decisions=54,
    )

    assert result["learning_rate_action"] == "hold_low_sample_early_stop"
    assert result["learning_rate_early_stop_eligible"] == 0.0
    assert trainer._current_learning_rate() == pytest.approx(2.4e-4)


def test_adaptive_lr_decreases_after_sufficient_sample_kl_early_stop():
    config = RecurrentPPOConfig(
        learning_rate=2.4e-4,
        target_kl=0.03,
        adaptive_lr_early_stop_min_active_decisions=128,
    )
    trainer = _fake_trainer_with_optimizer(config)

    result = trainer._adapt_learning_rate(
        approx_kl=0.02,
        clip_fraction=0.10,
        early_stopped=True,
        early_stop_active_decisions=128,
    )

    assert result["learning_rate_action"] == "down"
    assert result["learning_rate_early_stop_eligible"] == 1.0
    assert trainer._current_learning_rate() < 2.4e-4


def test_adaptive_lr_still_decreases_on_high_aggregate_shift_with_low_trigger_sample():
    config = RecurrentPPOConfig(
        learning_rate=2.4e-4,
        target_kl=0.03,
        adaptive_lr_early_stop_min_active_decisions=128,
    )
    trainer = _fake_trainer_with_optimizer(config)

    result = trainer._adapt_learning_rate(
        approx_kl=0.031,
        clip_fraction=0.10,
        early_stopped=True,
        early_stop_active_decisions=54,
    )

    assert result["learning_rate_action"] == "down"
    assert result["learning_rate_early_stop_eligible"] == 0.0
    assert result["learning_rate_distribution_too_far"] == 1.0


def test_recurrent_minibatch_plan_counts_unexecuted_work():
    config = RecurrentPPOConfig(
        minibatch_size=4096,
        sequence_length=256,
    )
    trainer = _fake_trainer_with_optimizer(config)

    uniform = SimpleNamespace(
        chunk_lengths=torch.tensor([256] * 32, dtype=torch.long)
    )
    ragged = SimpleNamespace(
        chunk_lengths=torch.tensor([256, 128], dtype=torch.long)
    )

    assert trainer._recurrent_minibatches_per_epoch(uniform) == 2
    assert trainer._recurrent_minibatches_per_epoch(ragged) == 1


def test_adaptive_lr_changes_actor_group_without_changing_critic_group():
    config = RecurrentPPOConfig(
        learning_rate=1.0e-4,
        critic_learning_rate=2.4e-4,
        adaptive_lr_max=2.4e-4,
    )
    actor_param = torch.nn.Parameter(torch.tensor(1.0))
    critic_param = torch.nn.Parameter(torch.tensor(2.0))
    trainer = SimpleNamespace(
        config=config,
        optimizer=torch.optim.Adam(
            [
                {
                    "params": [actor_param],
                    "lr": config.learning_rate,
                    "optimizer_role": "actor_shared",
                    "adaptive_lr": True,
                },
                {
                    "params": [critic_param],
                    "lr": config.critic_learning_rate,
                    "optimizer_role": "critic",
                    "adaptive_lr": False,
                },
            ]
        ),
    )
    trainer._current_learning_rate = RecurrentPPOTrainer._current_learning_rate.__get__(trainer)
    trainer._current_critic_learning_rate = (
        RecurrentPPOTrainer._current_critic_learning_rate.__get__(trainer)
    )
    trainer._set_learning_rate = RecurrentPPOTrainer._set_learning_rate.__get__(trainer)
    trainer._adapt_learning_rate = RecurrentPPOTrainer._adapt_learning_rate.__get__(trainer)

    result = trainer._adapt_learning_rate(
        approx_kl=0.001,
        clip_fraction=0.01,
        early_stopped=False,
    )

    assert result["learning_rate_action"] == "up"
    assert trainer._current_learning_rate() > config.learning_rate
    assert trainer._current_critic_learning_rate() == pytest.approx(
        config.critic_learning_rate
    )
