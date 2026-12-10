"""Comprehensive test suite for PolicyV1 neural network module."""

import dataclasses
import math

import pytest
import torch
from torch import nn
from torch.distributions import Categorical

from gold_rl.policy_v1 import (
    PolicyV1,
    PolicyV1Config,
    PolicyOutput,
    PolicyState,
    XLSTMCore,
    MambaFullLocalCore,
    HybridRetNetGruMambaGateCore,
    ENTRY_OPERATIONAL_DIM,
    ENTRY_OUTCOME_DIM,
    ENTRY_SEMANTIC_DIM,
    HALF_INVALID_LOGIT,
    INVALID_LOGIT,
    MANAGEMENT_OPERATIONAL_DIM,
    MANAGEMENT_SEMANTIC_DIM,
    ORACLE_DIM,
    ORACLE_FEATURE_DIM,
    ORACLE_HORIZON_NAMES,
    ORACLE_NUM_HORIZONS,
    oracle_side_probs_from_logits,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def small_config():
    return PolicyV1Config(
        market_features_dim=16,
        position_features_dim=8,
        bypass_features_dim=4,
        actor_stem_dim=32,
        actor_lstm_hidden_dim=24,
        actor_gru_hidden_dim=16,
        actor_fusion_dim=24,
        critic_stem_dim=16,
        critic_gru_hidden_dim=8,
        bypass_hidden_dim=8,
        position_hidden_dim=8,
        head_hidden_dim=16,
        dropout=0.0,
    )


@pytest.fixture
def policy(small_config):
    torch.manual_seed(42)
    return PolicyV1(small_config).eval()


def _make_inputs(batch, time, config, *, with_time=True):
    """Helper to create random input tensors."""
    if with_time:
        market = torch.randn(batch, time, config.market_features_dim)
        position = torch.randn(batch, time, config.position_features_dim)
        bypass = torch.randn(batch, time, config.bypass_features_dim)
    else:
        market = torch.randn(batch, config.market_features_dim)
        position = torch.randn(batch, config.position_features_dim)
        bypass = torch.randn(batch, config.bypass_features_dim)
    return market, position, bypass


# ===========================================================================
# 1. Construction & Config  (10+ tests)
# ===========================================================================

class TestConstructionAndConfig:
    def test_config_required_fields_only(self):
        cfg = PolicyV1Config(market_features_dim=32, position_features_dim=16)
        assert cfg.market_features_dim == 32
        assert cfg.position_features_dim == 16
        assert cfg.bypass_features_dim == 11  # default
        assert cfg.actor_stem_dim == 256  # default

    def test_config_all_fields_overridden(self):
        cfg = PolicyV1Config(
            market_features_dim=16, position_features_dim=8,
            bypass_features_dim=4, actor_stem_dim=32,
            actor_lstm_hidden_dim=24, actor_gru_hidden_dim=16,
            actor_fusion_dim=24, critic_stem_dim=16,
            critic_gru_hidden_dim=8, bypass_hidden_dim=8,
            position_hidden_dim=8, head_hidden_dim=16,
            dropout=0.1,
            entry_operational_dim=3, management_operational_dim=3,
            entry_semantic_dim=7, management_semantic_dim=7,
            oracle_dim=2,
        )
        assert cfg.dropout == 0.1
        assert cfg.oracle_dim == 2
        assert cfg.entry_semantic_dim == 7

    def test_config_is_frozen(self):
        cfg = PolicyV1Config(market_features_dim=16, position_features_dim=8)
        with pytest.raises(AttributeError):
            cfg.market_features_dim = 99

    def test_oracle_side_probs_supports_run62_and_legacy_logits(self):
        run62_logits = torch.tensor([[0.0, 2.0]])
        run62_probs = oracle_side_probs_from_logits(run62_logits)
        torch.testing.assert_close(run62_probs, torch.sigmoid(run62_logits))

        legacy_logits = torch.tensor([[1.0, 4.0, 2.0]])
        legacy_softmax = torch.softmax(legacy_logits, dim=-1)
        legacy_probs = oracle_side_probs_from_logits(legacy_logits)
        expected = torch.stack((legacy_softmax[..., 0], legacy_softmax[..., 2]), dim=-1)
        torch.testing.assert_close(legacy_probs, expected)

    def test_policy_instantiation_succeeds(self, small_config):
        torch.manual_seed(42)
        model = PolicyV1(small_config)
        assert model is not None

    def test_decision_fusion_instantiation_succeeds(self, small_config):
        cfg = PolicyV1Config(
            **{
                **small_config.__dict__,
                "decision_fusion_enabled": True,
                "decision_fusion_hidden_dim": 16,
            }
        )
        model = PolicyV1(cfg)
        assert model.entry_decision_fusion is not None
        assert model.management_decision_fusion is not None
        assert model.decision_aux_dim == ORACLE_FEATURE_DIM + 2 + 2 + (2 * ENTRY_OUTCOME_DIM)

    def test_decision_fusion_forward_shapes(self, small_config):
        cfg = PolicyV1Config(
            **{
                **small_config.__dict__,
                "decision_fusion_enabled": True,
                "decision_fusion_hidden_dim": 16,
                "entry_outcome_enabled": True,
            }
        )
        torch.manual_seed(42)
        model = PolicyV1(cfg).eval()
        m, p, b = _make_inputs(2, 4, cfg)
        with torch.no_grad():
            out = model(m, p, b)
        assert out.entry_operational_logits.shape == (2, 4, ENTRY_OPERATIONAL_DIM)
        assert out.management_operational_logits.shape == (2, 4, MANAGEMENT_OPERATIONAL_DIM)
        assert out.entry_outcome_long_logits.shape == (2, 4, ENTRY_OUTCOME_DIM)

    def test_purpose_action_heads_forward_shapes(self, small_config):
        cfg = dataclasses.replace(small_config, purpose_action_heads_enabled=True)
        torch.manual_seed(42)
        model = PolicyV1(cfg).eval()
        m, p, b = _make_inputs(2, 4, cfg)

        with torch.no_grad():
            out = model(m, p, b)

        assert out.entry_operational_logits.shape == (2, 4, ENTRY_OPERATIONAL_DIM)
        assert out.management_operational_logits.shape == (2, 4, MANAGEMENT_OPERATIONAL_DIM)
        assert torch.isfinite(out.entry_operational_logits).all()
        assert torch.isfinite(out.management_operational_logits).all()

    def test_semantic_action_heads_can_be_removed_with_neutral_output_contract(self, small_config):
        cfg = dataclasses.replace(small_config, semantic_action_heads_enabled=False)
        model = PolicyV1(cfg).eval()
        market, position, bypass = _make_inputs(2, 4, cfg)

        with torch.no_grad():
            output = model(market, position, bypass)

        assert model.entry_semantic_head is None
        assert model.management_semantic_head is None
        assert output.entry_semantic_logits_raw.shape == (2, 4, ENTRY_SEMANTIC_DIM)
        assert output.management_semantic_logits_raw.shape == (2, 4, MANAGEMENT_SEMANTIC_DIM)
        assert torch.isfinite(output.entry_semantic_logits_raw).all()
        assert torch.isfinite(output.management_semantic_logits_raw).all()
        assert torch.all(output.entry_semantic_logits_raw[..., -1] == 0.0)
        assert torch.all(output.management_semantic_logits_raw[..., -1] == 0.0)
        assert torch.all(torch.argmax(output.entry_semantic_logits, dim=-1) == ENTRY_SEMANTIC_DIM - 1)
        assert torch.all(
            torch.argmax(output.management_semantic_logits, dim=-1) == MANAGEMENT_SEMANTIC_DIM - 1
        )

        actions, _, _ = model.sample_actions(output, deterministic=False)
        assert torch.all(actions["entry_semantic"] == ENTRY_SEMANTIC_DIM - 1)
        assert torch.all(actions["management_semantic"] == MANAGEMENT_SEMANTIC_DIM - 1)

    def test_disabled_auxiliary_heads_are_frozen(self, small_config):
        cfg = dataclasses.replace(
            small_config,
            oracle_heads_enabled=False,
            entry_outcome_enabled=False,
        )
        model = PolicyV1(cfg)

        frozen_prefixes = (
            "oracle_fast_head.",
            "oracle_mid_head.",
            "oracle_slow_head.",
            "oracle_actor_adapter.",
            "entry_outcome_long_head.",
            "entry_outcome_short_head.",
        )
        frozen = [
            parameter.requires_grad
            for name, parameter in model.named_parameters()
            if name.startswith(frozen_prefixes)
        ]
        assert frozen
        assert not any(frozen)

    def test_decision_oracle_feature_scale_gates_only_oracle_context(self, small_config):
        base_kwargs = {
            **small_config.__dict__,
            "decision_fusion_enabled": True,
            "entry_outcome_enabled": True,
        }
        cfg_full = PolicyV1Config(**{**base_kwargs, "decision_oracle_feature_scale": 1.0})
        cfg_scaled = PolicyV1Config(**{**base_kwargs, "decision_oracle_feature_scale": 0.25})
        model_full = PolicyV1(cfg_full)
        model_scaled = PolicyV1(cfg_scaled)

        batch, seq = 2, 3
        oracle_feature = torch.ones(batch, seq, ORACLE_FEATURE_DIM)
        oracle_score = torch.full((batch, seq), 0.4)
        oracle_conf = torch.full((batch, seq), 0.8)
        long_logits = torch.tensor([[[0.0, 0.5, 1.0]]], dtype=torch.float32).expand(batch, seq, -1)
        short_logits = torch.tensor([[[1.0, 0.5, 0.0]]], dtype=torch.float32).expand(batch, seq, -1)
        long_score = torch.full((batch, seq), 0.2)
        short_score = torch.full((batch, seq), -0.2)

        aux_full = model_full._build_decision_aux_feature(
            oracle_feature,
            oracle_score,
            oracle_conf,
            long_logits,
            short_logits,
            long_score,
            short_score,
        )
        aux_scaled = model_scaled._build_decision_aux_feature(
            oracle_feature,
            oracle_score,
            oracle_conf,
            long_logits,
            short_logits,
            long_score,
            short_score,
        )

        oracle_end = ORACLE_FEATURE_DIM + 2
        torch.testing.assert_close(aux_scaled[..., :oracle_end], aux_full[..., :oracle_end] * 0.25)
        torch.testing.assert_close(aux_scaled[..., oracle_end:], aux_full[..., oracle_end:])

    def test_retnet_tiny_policy_instantiation_succeeds(self, small_config):
        cfg = PolicyV1Config(
            **{
                **small_config.__dict__,
                "actor_sequence_core": "retnet_tiny",
            }
        )
        model = PolicyV1(cfg)
        assert model.actor_retnet is not None
        assert model.actor_mamba is None
        assert model.actor_lstm is None
        assert model.actor_gru is None

    def test_retnet_wide_policy_instantiation_succeeds(self, small_config):
        cfg = PolicyV1Config(
            **{
                **small_config.__dict__,
                "actor_sequence_core": "retnet_wide",
            }
        )
        model = PolicyV1(cfg)
        assert model.actor_retnet is not None
        assert model.actor_mamba is None
        assert model.actor_lstm is None
        assert model.actor_gru is None

    def test_mamba_tiny_policy_instantiation_succeeds(self, small_config):
        cfg = PolicyV1Config(
            **{
                **small_config.__dict__,
                "actor_sequence_core": "mamba_tiny",
            }
        )
        model = PolicyV1(cfg)
        assert model.actor_mamba is not None
        assert model.actor_retnet is None
        assert model.actor_lstm is None
        assert model.actor_gru is None

    def test_xlstm_policy_forward_succeeds(self, small_config):
        cfg = PolicyV1Config(
            **{
                **small_config.__dict__,
                "actor_sequence_core": "xlstm",
                "actor_xlstm_layers": 2,
                "actor_xlstm_expansion": 2,
            }
        )
        model = PolicyV1(cfg)
        assert model.actor_xlstm is not None
        assert model.actor_retnet is None
        assert model.actor_mamba is None
        assert model.actor_lstm is None
        assert model.actor_gru is None
        assert model.actor_recurrent_state_dim == 2 * 2 * cfg.actor_gru_hidden_dim

        batch_size = 2
        seq_len = 3
        output = model(
            torch.randn(batch_size, seq_len, cfg.market_features_dim),
            torch.randn(batch_size, seq_len, cfg.position_features_dim),
            torch.randn(batch_size, seq_len, cfg.bypass_features_dim),
            oracle_context_fast=torch.zeros(batch_size, seq_len, cfg.oracle_fast_context_dim),
            oracle_context_mid=torch.zeros(batch_size, seq_len, cfg.oracle_mid_context_dim),
            oracle_context_slow=torch.zeros(batch_size, seq_len, cfg.oracle_slow_context_dim),
        )

        assert output.entry_operational_logits.shape == (batch_size, seq_len, cfg.entry_operational_dim)
        assert output.management_operational_logits.shape == (
            batch_size,
            seq_len,
            cfg.management_operational_dim,
        )
        assert output.state.actor_gru_h.shape[-1] == model.actor_recurrent_state_dim

    def test_oracle_heads_can_be_disabled(self, small_config):
        cfg = PolicyV1Config(
            **{
                **small_config.__dict__,
                "oracle_heads_enabled": False,
                "oracle_disagree_veto_enabled": True,
                "oracle_prior_strength": 2.0,
                "oracle_prior_hold_strength": 2.0,
                "oracle_prior_opposite_penalty": 1.0,
            }
        )
        model = PolicyV1(cfg)
        batch_size = 2
        seq_len = 3
        output = model(
            torch.randn(batch_size, seq_len, cfg.market_features_dim),
            torch.randn(batch_size, seq_len, cfg.position_features_dim),
            torch.randn(batch_size, seq_len, cfg.bypass_features_dim),
            oracle_context_fast=torch.randn(batch_size, seq_len, cfg.oracle_fast_context_dim),
            oracle_context_mid=torch.randn(batch_size, seq_len, cfg.oracle_mid_context_dim),
            oracle_context_slow=torch.randn(batch_size, seq_len, cfg.oracle_slow_context_dim),
        )

        assert torch.count_nonzero(output.oracle_fast_logits).item() == 0
        assert torch.count_nonzero(output.oracle_mid_logits).item() == 0
        assert torch.count_nonzero(output.oracle_slow_logits).item() == 0
        assert torch.count_nonzero(output.oracle_feature).item() == 0
        assert torch.count_nonzero(output.oracle_entry_bias).item() == 0
        assert torch.count_nonzero(output.oracle_entry_residual).item() == 0
        assert not output.oracle_disagree_veto_short.any()
        assert not output.oracle_disagree_veto_long.any()

    def test_initial_head_biases_are_configurable(self, small_config):
        cfg = PolicyV1Config(
            **{
                **small_config.__dict__,
                "entry_initial_short_bias": -0.55,
                "entry_initial_hold_bias": 0.85,
                "entry_initial_buy_bias": -0.45,
                "management_initial_hold_bias": 0.40,
                "management_initial_close1_bias": -0.10,
                "management_initial_close2_bias": -0.20,
            }
        )
        model = PolicyV1(cfg)

        torch.testing.assert_close(
            model.entry_operational_head.net[-1].bias,
            torch.tensor([-0.55, 0.85, -0.45], dtype=model.entry_operational_head.net[-1].bias.dtype),
        )
        torch.testing.assert_close(
            model.management_operational_head.net[-1].bias,
            torch.tensor([0.40, -0.10, -0.20], dtype=model.management_operational_head.net[-1].bias.dtype),
        )

    def test_invalid_actor_sequence_core_fails_fast(self, small_config):
        cfg = PolicyV1Config(
            **{
                **small_config.__dict__,
                "actor_sequence_core": "bad_core",
            }
        )
        with pytest.raises(ValueError, match="actor_sequence_core"):
            PolicyV1(cfg)

    def test_policy_is_nn_module(self, policy):
        assert isinstance(policy, nn.Module)

    def test_parameter_count_positive(self, policy):
        total = sum(p.numel() for p in policy.parameters())
        assert total > 0

    def test_all_expected_submodules_exist(self, policy):
        expected = [
            "market_norm", "position_norm", "bypass_norm",
            "actor_stem", "actor_lstm", "actor_gru",
            "bypass_projector", "bypass_gate", "position_projector",
            "actor_fusion", "oracle_actor_adapter",
            "entry_operational_head", "entry_semantic_head",
            "management_operational_head", "management_semantic_head",
            "oracle_fast_head", "oracle_mid_head", "oracle_slow_head",
            "critic_stem", "critic_gru", "value_head",
        ]
        for name in expected:
            assert hasattr(policy, name), f"Missing submodule: {name}"

    def test_actor_lstm_input_size(self, policy, small_config):
        assert policy.actor_lstm.input_size == small_config.actor_stem_dim

    def test_actor_lstm_hidden_size(self, policy, small_config):
        assert policy.actor_lstm.hidden_size == small_config.actor_lstm_hidden_dim

    def test_actor_gru_input_size(self, policy, small_config):
        assert policy.actor_gru.input_size == small_config.actor_lstm_hidden_dim

    def test_actor_gru_hidden_size(self, policy, small_config):
        assert policy.actor_gru.hidden_size == small_config.actor_gru_hidden_dim

    def test_critic_gru_hidden_size(self, policy, small_config):
        assert policy.critic_gru.hidden_size == small_config.critic_gru_hidden_dim

    def test_mask_fallback_keys(self, policy):
        expected_keys = {"entry_operational", "management_operational",
                         "entry_semantic", "management_semantic"}
        assert set(policy._mask_fallback.keys()) == expected_keys

    def test_mask_fallback_values(self, policy):
        assert policy._mask_fallback["entry_operational"] == 1
        assert policy._mask_fallback["management_operational"] == 0
        assert policy._mask_fallback["entry_semantic"] == 6
        assert policy._mask_fallback["management_semantic"] == 6

    def test_market_norm_dimension(self, policy, small_config):
        assert policy.market_norm.normalized_shape == (small_config.market_features_dim,)

    def test_position_norm_dimension(self, policy, small_config):
        assert policy.position_norm.normalized_shape == (small_config.position_features_dim,)

    def test_bypass_norm_dimension(self, policy, small_config):
        assert policy.bypass_norm.normalized_shape == (small_config.bypass_features_dim,)


# ===========================================================================
# 2. Initial biases  (5+ tests)
# ===========================================================================

class TestInitialBiases:
    def test_entry_operational_bias(self, policy):
        bias = policy.entry_operational_head.net[-1].bias.data
        expected = torch.tensor([-0.85, 1.35, -0.85])
        assert torch.allclose(bias, expected, atol=1e-6)

    def test_management_operational_bias(self, policy):
        bias = policy.management_operational_head.net[-1].bias.data
        expected = torch.tensor([0.65, -0.25, -0.25])
        assert torch.allclose(bias, expected, atol=1e-6)

    def test_entry_semantic_bias_last_element(self, policy):
        bias = policy.entry_semantic_head.net[-1].bias.data
        assert bias[-1].item() == pytest.approx(0.60, abs=1e-6)

    def test_entry_semantic_bias_rest_zero(self, policy):
        bias = policy.entry_semantic_head.net[-1].bias.data
        assert torch.allclose(bias[:-1], torch.zeros(6), atol=1e-6)

    def test_management_semantic_bias_last_element(self, policy):
        bias = policy.management_semantic_head.net[-1].bias.data
        assert bias[-1].item() == pytest.approx(0.35, abs=1e-6)

    def test_management_semantic_bias_rest_zero(self, policy):
        bias = policy.management_semantic_head.net[-1].bias.data
        assert torch.allclose(bias[:-1], torch.zeros(6), atol=1e-6)

    def test_biases_survive_eval_mode(self, small_config):
        torch.manual_seed(42)
        model = PolicyV1(small_config)
        model.eval()
        bias = model.entry_operational_head.net[-1].bias.data
        expected = torch.tensor([-0.85, 1.35, -0.85])
        assert torch.allclose(bias, expected, atol=1e-6)

    def test_biases_have_correct_length(self, policy, small_config):
        assert policy.entry_operational_head.net[-1].bias.shape == (small_config.entry_operational_dim,)
        assert policy.entry_semantic_head.net[-1].bias.shape == (small_config.entry_semantic_dim,)
        assert policy.management_operational_head.net[-1].bias.shape == (small_config.management_operational_dim,)
        assert policy.management_semantic_head.net[-1].bias.shape == (small_config.management_semantic_dim,)


# ===========================================================================
# 3. initial_state  (8+ tests)
# ===========================================================================

class TestInitialState:
    def test_returns_policy_state(self, policy):
        state = policy.initial_state(1)
        assert isinstance(state, PolicyState)

    def test_correct_lstm_h_shape(self, policy, small_config):
        state = policy.initial_state(4)
        assert state.actor_lstm_h.shape == (1, 4, small_config.actor_lstm_hidden_dim)

    def test_correct_lstm_c_shape(self, policy, small_config):
        state = policy.initial_state(4)
        assert state.actor_lstm_c.shape == (1, 4, small_config.actor_lstm_hidden_dim)

    def test_correct_actor_gru_h_shape(self, policy, small_config):
        state = policy.initial_state(4)
        assert state.actor_gru_h.shape == (1, 4, small_config.actor_gru_hidden_dim)

    def test_correct_critic_gru_h_shape(self, policy, small_config):
        state = policy.initial_state(4)
        assert state.critic_gru_h.shape == (1, 4, small_config.critic_gru_hidden_dim)

    def test_all_zeros(self, policy):
        state = policy.initial_state(2)
        assert torch.all(state.actor_lstm_h == 0)
        assert torch.all(state.actor_lstm_c == 0)
        assert torch.all(state.actor_gru_h == 0)
        assert torch.all(state.critic_gru_h == 0)

    def test_batch_size_1(self, policy, small_config):
        state = policy.initial_state(1)
        assert state.actor_lstm_h.shape[1] == 1

    def test_batch_size_4(self, policy, small_config):
        state = policy.initial_state(4)
        assert state.actor_lstm_h.shape[1] == 4

    def test_batch_size_32(self, policy, small_config):
        state = policy.initial_state(32)
        assert state.actor_lstm_h.shape[1] == 32

    def test_respects_dtype_float32(self, policy):
        state = policy.initial_state(1, dtype=torch.float32)
        assert state.actor_lstm_h.dtype == torch.float32

    def test_respects_dtype_float64(self, policy):
        state = policy.initial_state(1, dtype=torch.float64)
        assert state.actor_lstm_h.dtype == torch.float64
        assert state.critic_gru_h.dtype == torch.float64

    def test_default_device_from_model(self, policy):
        state = policy.initial_state(1)
        model_device = next(policy.parameters()).device
        assert state.actor_lstm_h.device == model_device

    def test_default_dtype_from_model(self, policy):
        state = policy.initial_state(1)
        model_dtype = next(policy.parameters()).dtype
        assert state.actor_lstm_h.dtype == model_dtype


# ===========================================================================
# 4. forward() output shapes  (15+ tests)
# ===========================================================================

class TestForwardOutputShapes:
    def test_3d_batch1_time1_entry_op_logits(self, policy, small_config):
        m, p, b = _make_inputs(1, 1, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.entry_operational_logits.shape == (1, 1, small_config.entry_operational_dim)

    def test_3d_batch1_time1_entry_sem_logits(self, policy, small_config):
        m, p, b = _make_inputs(1, 1, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.entry_semantic_logits.shape == (1, 1, small_config.entry_semantic_dim)

    def test_3d_batch1_time10(self, policy, small_config):
        m, p, b = _make_inputs(1, 10, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.entry_operational_logits.shape == (1, 10, 3)
        assert out.entry_semantic_logits.shape == (1, 10, 7)
        assert out.management_operational_logits.shape == (1, 10, 3)
        assert out.management_semantic_logits.shape == (1, 10, 7)
        assert out.oracle_fast_logits.shape == (1, 10, ORACLE_DIM)
        assert out.oracle_mid_logits.shape == (1, 10, ORACLE_DIM)
        assert out.oracle_slow_logits.shape == (1, 10, ORACLE_DIM)
        assert out.oracle_feature.shape == (1, 10, ORACLE_FEATURE_DIM)
        assert out.entry_outcome_long_logits.shape == (1, 10, ENTRY_OUTCOME_DIM)
        assert out.entry_outcome_short_logits.shape == (1, 10, ENTRY_OUTCOME_DIM)
        assert out.entry_outcome_long_score.shape == (1, 10)
        assert out.entry_outcome_short_score.shape == (1, 10)

    def test_3d_batch4_time10(self, policy, small_config):
        m, p, b = _make_inputs(4, 10, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.entry_operational_logits.shape == (4, 10, 3)
        assert out.value.shape == (4, 10, 1)

    def test_2d_batch1_time_squeezed(self, policy, small_config):
        m, p, b = _make_inputs(1, 1, small_config, with_time=False)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.entry_operational_logits.dim() == 2
        assert out.entry_operational_logits.shape == (1, 3)

    def test_2d_batch4_time_squeezed(self, policy, small_config):
        m, p, b = _make_inputs(4, 1, small_config, with_time=False)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.entry_operational_logits.shape == (4, 3)
        assert out.entry_semantic_logits.shape == (4, 7)
        assert out.management_operational_logits.shape == (4, 3)
        assert out.management_semantic_logits.shape == (4, 7)
        assert out.oracle_fast_logits.shape == (4, ORACLE_DIM)
        assert out.oracle_mid_logits.shape == (4, ORACLE_DIM)
        assert out.oracle_slow_logits.shape == (4, ORACLE_DIM)
        assert out.oracle_feature.shape == (4, ORACLE_FEATURE_DIM)
        assert out.entry_outcome_long_logits.shape == (4, ENTRY_OUTCOME_DIM)
        assert out.entry_outcome_short_logits.shape == (4, ENTRY_OUTCOME_DIM)

    def test_2d_value_shape(self, policy, small_config):
        m, p, b = _make_inputs(4, 1, small_config, with_time=False)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.value.shape == (4, 1)

    def test_3d_value_shape(self, policy, small_config):
        m, p, b = _make_inputs(4, 10, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.value.shape == (4, 10, 1)

    def test_all_output_fields_present(self, policy, small_config):
        m, p, b = _make_inputs(1, 1, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
        assert hasattr(out, "entry_operational_logits")
        assert hasattr(out, "entry_operational_logits_raw")
        assert hasattr(out, "entry_semantic_logits")
        assert hasattr(out, "management_operational_logits")
        assert hasattr(out, "management_semantic_logits")
        assert hasattr(out, "oracle_fast_logits")
        assert hasattr(out, "oracle_mid_logits")
        assert hasattr(out, "oracle_slow_logits")
        assert hasattr(out, "oracle_feature")
        assert hasattr(out, "oracle_entry_bias_logits")
        assert hasattr(out, "oracle_entry_bias")
        assert hasattr(out, "value")
        assert hasattr(out, "state")
        assert hasattr(out, "actor_features")
        assert hasattr(out, "critic_features")
        assert hasattr(out, "bypass_embedding")
        assert hasattr(out, "position_embedding")

    def test_output_is_policy_output(self, policy, small_config):
        m, p, b = _make_inputs(1, 1, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
        assert isinstance(out, PolicyOutput)

    def test_state_in_output_shapes(self, policy, small_config):
        m, p, b = _make_inputs(4, 10, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.state.actor_lstm_h.shape == (1, 4, small_config.actor_lstm_hidden_dim)
        assert out.state.actor_lstm_c.shape == (1, 4, small_config.actor_lstm_hidden_dim)
        assert out.state.actor_gru_h.shape == (1, 4, small_config.actor_gru_hidden_dim)
        assert out.state.critic_gru_h.shape == (1, 4, small_config.critic_gru_hidden_dim)

    def test_logit_dims_match_config(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.entry_operational_logits.shape[-1] == small_config.entry_operational_dim
        assert out.entry_semantic_logits.shape[-1] == small_config.entry_semantic_dim
        assert out.management_operational_logits.shape[-1] == small_config.management_operational_dim
        assert out.management_semantic_logits.shape[-1] == small_config.management_semantic_dim
        assert out.oracle_fast_logits.shape[-1] == small_config.oracle_dim
        assert out.oracle_mid_logits.shape[-1] == small_config.oracle_dim
        assert out.oracle_slow_logits.shape[-1] == small_config.oracle_dim

    def test_actor_features_shape_3d(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.actor_features.shape == (2, 5, small_config.actor_fusion_dim)

    def test_critic_features_shape_3d(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.critic_features.shape == (2, 5, small_config.critic_gru_hidden_dim + small_config.position_hidden_dim)

    def test_bypass_embedding_shape_3d(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.bypass_embedding.shape == (2, 5, small_config.bypass_hidden_dim)

    def test_position_embedding_shape_3d(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.position_embedding.shape == (2, 5, small_config.position_hidden_dim)

    def test_entry_position_embedding_expands_entry_heads(self, small_config):
        cfg = dataclasses.replace(small_config, entry_uses_position_embedding=True)
        policy = PolicyV1(cfg)
        m, p, b = _make_inputs(2, 5, cfg)

        with torch.no_grad():
            out = policy(m, p, b)

        expected_input_dim = cfg.actor_fusion_dim + cfg.position_hidden_dim
        assert policy.entry_operational_head.net[0].in_features == expected_input_dim
        assert policy.entry_semantic_head.net[0].in_features == expected_input_dim
        assert policy.entry_outcome_long_head.net[0].in_features == expected_input_dim
        assert policy.entry_outcome_short_head.net[0].in_features == expected_input_dim
        assert out.entry_operational_logits.shape == (2, 5, cfg.entry_operational_dim)
        assert out.entry_semantic_logits.shape == (2, 5, cfg.entry_semantic_dim)
        assert out.entry_outcome_long_logits.shape == (2, 5, cfg.entry_outcome_dim)
        assert out.entry_outcome_short_logits.shape == (2, 5, cfg.entry_outcome_dim)

    def test_actor_features_shape_2d(self, policy, small_config):
        m, p, b = _make_inputs(2, 1, small_config, with_time=False)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.actor_features.shape == (2, small_config.actor_fusion_dim)

    def test_bypass_embedding_shape_2d(self, policy, small_config):
        m, p, b = _make_inputs(2, 1, small_config, with_time=False)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.bypass_embedding.shape == (2, small_config.bypass_hidden_dim)


class TestRetNetTinyActorCore:
    def _config(self, small_config):
        return PolicyV1Config(
            **{
                **small_config.__dict__,
                "actor_sequence_core": "retnet_tiny",
                "actor_retnet_decay": 0.90,
            }
        )

    def test_retnet_tiny_forward_3d_shapes(self, small_config):
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        m, p, b = _make_inputs(3, 7, cfg)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.actor_features.shape == (3, 7, cfg.actor_fusion_dim)
        assert out.entry_operational_logits.shape == (3, 7, cfg.entry_operational_dim)
        assert out.state.actor_gru_h.shape == (1, 3, cfg.actor_gru_hidden_dim)
        assert out.state.actor_lstm_h.shape == (1, 3, cfg.actor_lstm_hidden_dim)

    def test_retnet_tiny_forward_2d_shapes(self, small_config):
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        m, p, b = _make_inputs(3, 1, cfg, with_time=False)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.actor_features.shape == (3, cfg.actor_fusion_dim)
        assert out.entry_operational_logits.shape == (3, cfg.entry_operational_dim)
        assert out.state.actor_gru_h.shape == (1, 3, cfg.actor_gru_hidden_dim)

    def test_retnet_tiny_sequence_matches_stepwise_recurrence(self, small_config):
        torch.manual_seed(123)
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        m, p, b = _make_inputs(2, 6, cfg)
        episode_starts = torch.zeros(2, 6, dtype=torch.bool)
        episode_starts[1, 3] = True
        with torch.no_grad():
            full = policy(m, p, b, episode_starts=episode_starts)
            state = policy.initial_state(2)
            features = []
            for step in range(6):
                out = policy(
                    m[:, step, :],
                    p[:, step, :],
                    b[:, step, :],
                    state=state,
                    episode_starts=episode_starts[:, step],
                )
                features.append(out.actor_features.unsqueeze(1))
                state = out.state
            stepwise_features = torch.cat(features, dim=1)
        assert torch.allclose(full.actor_features, stepwise_features, atol=1e-5, rtol=1e-5)
        assert torch.allclose(full.state.actor_gru_h, state.actor_gru_h, atol=1e-5, rtol=1e-5)


class TestRetNetWideActorCore(TestRetNetTinyActorCore):
    def _config(self, small_config):
        return PolicyV1Config(
            **{
                **small_config.__dict__,
                "actor_sequence_core": "retnet_wide",
                "actor_retnet_decay": 0.90,
            }
        )


class TestLegacyXLSTMCoreParity:
    def test_forward_sequence_matches_repeated_step_exactly(self):
        torch.manual_seed(20260725)
        core = XLSTMCore(
            input_dim=7,
            hidden_dim=5,
            num_layers=2,
            expansion=2,
            dropout=0.0,
        ).eval()
        inputs = torch.randn(3, 11, 7)
        initial_state = torch.randn(3, core.state_size)

        with torch.no_grad():
            sequence_output, sequence_state = core.forward_sequence(
                inputs,
                initial_state,
            )
            step_state = initial_state
            step_outputs = []
            for step_index in range(inputs.shape[1]):
                step_output, step_state = core.step(
                    inputs[:, step_index, :],
                    step_state,
                )
                step_outputs.append(step_output.unsqueeze(1))
            stepwise_output = torch.cat(step_outputs, dim=1)

        torch.testing.assert_close(sequence_output, stepwise_output, rtol=0.0, atol=0.0)
        torch.testing.assert_close(sequence_state, step_state, rtol=0.0, atol=0.0)

    def test_policy_segmented_sequence_matches_step_and_resets_state(self, small_config):
        torch.manual_seed(20260725)
        config = dataclasses.replace(
            small_config,
            actor_sequence_core="xlstm",
            actor_xlstm_layers=2,
            actor_xlstm_expansion=2,
        )
        policy = PolicyV1(config).eval()
        batch_size, sequence_length = 3, 9
        inputs = torch.randn(batch_size, sequence_length, config.actor_stem_dim)
        initial_state = torch.randn(
            1,
            batch_size,
            policy.actor_recurrent_state_dim,
        )
        episode_starts = torch.zeros(batch_size, sequence_length, dtype=torch.bool)
        episode_starts[0, 0] = True
        episode_starts[1, 3] = True
        episode_starts[2, 5] = True

        with torch.no_grad():
            sequence_output, sequence_state = policy._run_xlstm(
                inputs,
                initial_state,
                episode_starts,
            )
            step_state = initial_state
            step_outputs = []
            for step_index in range(sequence_length):
                step_output, step_state = policy._run_single_step_xlstm(
                    inputs[:, step_index : step_index + 1, :],
                    step_state,
                    episode_starts[:, step_index],
                )
                step_outputs.append(step_output)
            stepwise_output = torch.cat(step_outputs, dim=1)

            reset_at_start = torch.zeros_like(episode_starts)
            reset_at_start[:, 0] = True
            reset_output, reset_state = policy._run_xlstm(
                inputs,
                initial_state,
                reset_at_start,
            )
            zero_output, zero_state = policy._run_xlstm(
                inputs,
                torch.zeros_like(initial_state),
                reset_at_start,
            )

        torch.testing.assert_close(sequence_output, stepwise_output, rtol=0.0, atol=0.0)
        torch.testing.assert_close(sequence_state, step_state, rtol=0.0, atol=0.0)
        torch.testing.assert_close(reset_output, zero_output, rtol=0.0, atol=0.0)
        torch.testing.assert_close(reset_state, zero_state, rtol=0.0, atol=0.0)


class TestRetNetTinyForwardSequence:
    """Phase 2 perf patch: closed-form scalar-decay scan parity."""

    def test_retnet_tiny_forward_sequence_matches_step_loop(self):
        from gold_rl.policy_v1 import RetNetTinyCore

        torch.manual_seed(2026)
        core = RetNetTinyCore(input_dim=12, hidden_dim=10, dropout=0.0, decay=0.95).eval()
        batch, seq_len = 4, 17
        x = torch.randn(batch, seq_len, 12)
        s0 = torch.randn(batch, 10)
        with torch.no_grad():
            seq_out, seq_state = core.forward_sequence(x, s0)
            s = s0
            outs = []
            for t in range(seq_len):
                o_t, s = core.step(x[:, t], s)
                outs.append(o_t.unsqueeze(1))
            step_out = torch.cat(outs, dim=1)
            step_state = s
        assert torch.allclose(seq_out, step_out, atol=1e-5, rtol=1e-5)
        assert torch.allclose(seq_state, step_state, atol=1e-5, rtol=1e-5)

    def test_retnet_tiny_forward_sequence_finite(self):
        from gold_rl.policy_v1 import RetNetTinyCore

        torch.manual_seed(0)
        core = RetNetTinyCore(input_dim=12, hidden_dim=10, dropout=0.0, decay=0.95).eval()
        x = torch.randn(2, 13, 12) * 5.0
        s0 = torch.randn(2, 10) * 5.0
        with torch.no_grad():
            out, state = core.forward_sequence(x, s0)
        assert torch.isfinite(out).all()
        assert torch.isfinite(state).all()

    def test_retnet_tiny_forward_sequence_seq_len_one(self):
        from gold_rl.policy_v1 import RetNetTinyCore

        torch.manual_seed(0)
        core = RetNetTinyCore(input_dim=8, hidden_dim=6, dropout=0.0, decay=0.95).eval()
        x = torch.randn(3, 1, 8)
        s0 = torch.randn(3, 6)
        with torch.no_grad():
            seq_out, seq_state = core.forward_sequence(x, s0)
            step_out, step_state = core.step(x[:, 0], s0)
        assert torch.allclose(seq_out.squeeze(1), step_out, atol=1e-5)
        assert torch.allclose(seq_state, step_state, atol=1e-5)


class TestGruSequenceWithCell:
    """Phase 2 perf patch: torch._VF.gru wrapper vs GRUCell loop."""

    def test_gru_sequence_matches_cell_loop(self):
        from gold_rl.policy_v1 import _gru_sequence_with_cell

        torch.manual_seed(7)
        cell = nn.GRUCell(input_size=8, hidden_size=6).eval()
        batch, seq_len = 5, 11
        x = torch.randn(batch, seq_len, 8)
        h0 = torch.randn(batch, 6)
        with torch.no_grad():
            seq_out, seq_state = _gru_sequence_with_cell(cell, x, h0, training=False)
            h = h0
            outs = []
            for t in range(seq_len):
                h = cell(x[:, t], h)
                outs.append(h)
            loop_out = torch.stack(outs, dim=1)
            loop_state = h
        assert torch.allclose(seq_out, loop_out, atol=1e-5, rtol=1e-5)
        assert torch.allclose(seq_state, loop_state, atol=1e-5, rtol=1e-5)


class TestMambaTinyActorCore:
    def _config(self, small_config):
        return PolicyV1Config(
            **{
                **small_config.__dict__,
                "actor_sequence_core": "mamba_tiny",
                "actor_mamba_decay": 0.90,
            }
        )

    def test_mamba_tiny_forward_3d_shapes(self, small_config):
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        m, p, b = _make_inputs(3, 7, cfg)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.actor_features.shape == (3, 7, cfg.actor_fusion_dim)
        assert out.entry_operational_logits.shape == (3, 7, cfg.entry_operational_dim)
        assert out.state.actor_gru_h.shape == (1, 3, cfg.actor_gru_hidden_dim)
        assert out.state.actor_lstm_h.shape == (1, 3, cfg.actor_lstm_hidden_dim)

    def test_mamba_tiny_forward_2d_shapes(self, small_config):
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        m, p, b = _make_inputs(3, 1, cfg, with_time=False)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.actor_features.shape == (3, cfg.actor_fusion_dim)
        assert out.entry_operational_logits.shape == (3, cfg.entry_operational_dim)
        assert out.state.actor_gru_h.shape == (1, 3, cfg.actor_gru_hidden_dim)

    def test_mamba_tiny_sequence_matches_stepwise_recurrence(self, small_config):
        torch.manual_seed(123)
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        m, p, b = _make_inputs(2, 6, cfg)
        episode_starts = torch.zeros(2, 6, dtype=torch.bool)
        episode_starts[1, 3] = True
        with torch.no_grad():
            full = policy(m, p, b, episode_starts=episode_starts)
            state = policy.initial_state(2)
            features = []
            for step in range(6):
                out = policy(
                    m[:, step, :],
                    p[:, step, :],
                    b[:, step, :],
                    state=state,
                    episode_starts=episode_starts[:, step],
                )
                features.append(out.actor_features.unsqueeze(1))
                state = out.state
            stepwise_features = torch.cat(features, dim=1)
        assert torch.allclose(full.actor_features, stepwise_features, atol=1e-5, rtol=1e-5)
        assert torch.allclose(full.state.actor_gru_h, state.actor_gru_h, atol=1e-5, rtol=1e-5)


class TestMambaFullLocalActorCore:
    """Tests for the local PyTorch full Mamba core (mamba_full_local).

    Verifies wiring (instantiation, dispatch, state sizing), forward shape
    contract, stepwise vs sequence parity in eval mode, initial state shape,
    and absence of NaN/Inf under non-trivial input.
    """

    def _config(self, small_config, **overrides):
        base = {
            **small_config.__dict__,
            "actor_sequence_core": "mamba_full_local",
            "actor_mamba_d_state": 16,
            "actor_mamba_expand": 2,
            "actor_mamba_conv_kernel": 4,
            "actor_mamba_dt_min": 0.001,
            "actor_mamba_dt_max": 0.1,
            "actor_mamba_dt_init_floor": 1e-4,
        }
        base.update(overrides)
        return PolicyV1Config(**base)

    def test_mamba_full_local_policy_instantiation(self, small_config):
        cfg = self._config(small_config)
        model = PolicyV1(cfg)
        assert model.actor_mamba_full is not None
        assert model.actor_mamba is None
        assert model.actor_retnet is None
        assert model.actor_lstm is None
        assert model.actor_gru is None

    def test_mamba_full_local_state_size_matches_core(self, small_config):
        cfg = self._config(small_config)
        model = PolicyV1(cfg).eval()
        core = model.actor_mamba_full
        expected = core.d_inner * core.d_state + core.d_inner * (core.conv_kernel - 1)
        assert model.actor_recurrent_state_dim == expected
        state = model.initial_state(3)
        assert state.actor_gru_h.shape == (1, 3, expected)
        assert state.actor_lstm_h.shape == (1, 3, cfg.actor_lstm_hidden_dim)
        assert state.actor_lstm_c.shape == (1, 3, cfg.actor_lstm_hidden_dim)
        assert state.critic_gru_h.shape == (1, 3, cfg.critic_gru_hidden_dim)

    def test_mamba_full_local_migrates_legacy_projection_state_dict(self, small_config):
        cfg = self._config(small_config)
        core = MambaFullLocalCore(
            input_dim=cfg.actor_stem_dim,
            hidden_dim=cfg.actor_gru_hidden_dim,
            d_state=cfg.actor_mamba_d_state,
            expand=cfg.actor_mamba_expand,
            conv_kernel=cfg.actor_mamba_conv_kernel,
            dt_min=cfg.actor_mamba_dt_min,
            dt_max=cfg.actor_mamba_dt_max,
            dt_init_floor=cfg.actor_mamba_dt_init_floor,
            dropout=cfg.dropout,
        )
        state = core.state_dict()
        fused_weight = state.pop("xbc_proj.weight")
        dt_bias = state.pop("dt_bias")
        d_inner = core.d_inner
        d_state = core.d_state
        legacy_state = dict(state)
        legacy_state["dt_proj.weight"] = fused_weight[:d_inner].clone()
        legacy_state["dt_proj.bias"] = dt_bias.clone()
        legacy_state["b_proj.weight"] = fused_weight[d_inner : d_inner + d_state].clone()
        legacy_state["c_proj.weight"] = fused_weight[d_inner + d_state :].clone()

        migrated = MambaFullLocalCore(
            input_dim=cfg.actor_stem_dim,
            hidden_dim=cfg.actor_gru_hidden_dim,
            d_state=cfg.actor_mamba_d_state,
            expand=cfg.actor_mamba_expand,
            conv_kernel=cfg.actor_mamba_conv_kernel,
            dt_min=cfg.actor_mamba_dt_min,
            dt_max=cfg.actor_mamba_dt_max,
            dt_init_floor=cfg.actor_mamba_dt_init_floor,
            dropout=cfg.dropout,
        )
        migrated.load_state_dict(legacy_state)

        assert torch.equal(migrated.xbc_proj.weight, fused_weight)
        assert torch.equal(migrated.dt_bias, dt_bias)

    def test_mamba_full_local_forward_3d_shapes(self, small_config):
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        m, p, b = _make_inputs(3, 7, cfg)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.actor_features.shape == (3, 7, cfg.actor_fusion_dim)
        assert out.entry_operational_logits.shape == (3, 7, cfg.entry_operational_dim)
        assert out.management_operational_logits.shape == (3, 7, cfg.management_operational_dim)
        assert out.value.shape == (3, 7, 1)
        assert out.state.actor_gru_h.shape == (1, 3, policy.actor_recurrent_state_dim)

    def test_mamba_full_local_forward_2d_shapes(self, small_config):
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        m, p, b = _make_inputs(3, 1, cfg, with_time=False)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.actor_features.shape == (3, cfg.actor_fusion_dim)
        assert out.entry_operational_logits.shape == (3, cfg.entry_operational_dim)
        assert out.state.actor_gru_h.shape == (1, 3, policy.actor_recurrent_state_dim)

    def test_mamba_full_local_sequence_matches_stepwise(self, small_config):
        torch.manual_seed(321)
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        m, p, b = _make_inputs(2, 6, cfg)
        episode_starts = torch.zeros(2, 6, dtype=torch.bool)
        episode_starts[1, 3] = True
        with torch.no_grad():
            full = policy(m, p, b, episode_starts=episode_starts)
            state = policy.initial_state(2)
            features = []
            for step in range(6):
                out = policy(
                    m[:, step, :],
                    p[:, step, :],
                    b[:, step, :],
                    state=state,
                    episode_starts=episode_starts[:, step],
                )
                features.append(out.actor_features.unsqueeze(1))
                state = out.state
            stepwise_features = torch.cat(features, dim=1)
        assert torch.allclose(full.actor_features, stepwise_features, atol=1e-5, rtol=1e-5)
        assert torch.allclose(full.state.actor_gru_h, state.actor_gru_h, atol=1e-5, rtol=1e-5)

    def test_mamba_full_local_no_nan_or_inf(self, small_config):
        torch.manual_seed(7)
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        # Non-trivial inputs including extremes to stress softplus / SSM dynamics.
        m = torch.randn(4, 12, cfg.market_features_dim) * 3.0
        p = torch.randn(4, 12, cfg.position_features_dim) * 3.0
        b = torch.randn(4, 12, cfg.bypass_features_dim) * 3.0
        with torch.no_grad():
            out = policy(m, p, b)
        for name in (
            "entry_operational_logits",
            "entry_semantic_logits",
            "management_operational_logits",
            "management_semantic_logits",
            "value",
        ):
            tensor = getattr(out, name)
            assert not torch.isnan(tensor).any(), f"NaN in {name}"
            assert not torch.isinf(tensor).any(), f"Inf in {name}"
        assert not torch.isnan(out.state.actor_gru_h).any()
        assert not torch.isinf(out.state.actor_gru_h).any()

    def test_mamba_full_local_fast_path_matches_stepwise(self, small_config):
        torch.manual_seed(900)
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        core = policy.actor_mamba_full
        batch = 3
        state0 = torch.zeros(batch, core.state_size)
        x = torch.randn(batch, 11, cfg.actor_stem_dim)
        with torch.no_grad():
            seq_out, seq_state = core.forward_sequence(x, state0)
            s = state0
            outs = []
            for t in range(x.shape[1]):
                o_t, s = core.step(x[:, t], s)
                outs.append(o_t.unsqueeze(1))
            step_out = torch.cat(outs, dim=1)
            step_state = s
        assert torch.allclose(seq_out, step_out, atol=1e-5, rtol=1e-5)
        assert torch.allclose(seq_state, step_state, atol=1e-5, rtol=1e-5)

    def test_mamba_full_local_grad_path_matches_stepwise(self, small_config):
        torch.manual_seed(901)
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).train()
        core = policy.actor_mamba_full
        batch = 2
        state0 = torch.zeros(batch, core.state_size)
        x = torch.randn(batch, 7, cfg.actor_stem_dim, requires_grad=True)

        seq_out, seq_state = core.forward_sequence(x, state0)
        s = state0
        outs = []
        for t in range(x.shape[1]):
            o_t, s = core.step(x[:, t], s)
            outs.append(o_t.unsqueeze(1))
        step_out = torch.cat(outs, dim=1)
        step_state = s

        assert torch.allclose(seq_out, step_out, atol=1e-5, rtol=1e-5)
        assert torch.allclose(seq_state, step_state, atol=1e-5, rtol=1e-5)
        loss = seq_out.square().mean() + seq_state.square().mean()
        loss.backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()

    def test_mamba_full_local_fast_path_finite_under_extreme_inputs(self, small_config):
        torch.manual_seed(1000)
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        core = policy.actor_mamba_full
        x = torch.randn(2, 12, cfg.actor_stem_dim) * 5.0
        with torch.no_grad():
            out, state = core.forward_sequence(x, torch.zeros(2, core.state_size))
        assert torch.isfinite(out).all()
        assert torch.isfinite(state).all()

    def test_mamba_full_local_fast_path_handles_mid_sequence_reset(self, small_config):
        torch.manual_seed(1100)
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        m, p, b = _make_inputs(2, 9, cfg)
        episode_starts = torch.zeros(2, 9, dtype=torch.bool)
        episode_starts[0, 4] = True
        episode_starts[1, 6] = True
        with torch.no_grad():
            full = policy(m, p, b, episode_starts=episode_starts)
            state = policy.initial_state(2)
            features = []
            for step in range(9):
                out = policy(
                    m[:, step, :],
                    p[:, step, :],
                    b[:, step, :],
                    state=state,
                    episode_starts=episode_starts[:, step],
                )
                features.append(out.actor_features.unsqueeze(1))
                state = out.state
            stepwise = torch.cat(features, dim=1)
        assert torch.allclose(full.actor_features, stepwise, atol=1e-5, rtol=1e-5)
        assert torch.allclose(full.state.actor_gru_h, state.actor_gru_h, atol=1e-5, rtol=1e-5)

    def test_mamba_full_local_step_conv1d_matches_manual_conv(self):
        torch.manual_seed(1200)
        core = MambaFullLocalCore(
            input_dim=32,
            hidden_dim=192,
            d_state=8,
            expand=2,
            conv_kernel=4,
        ).eval()
        x = torch.randn(2, core.d_inner)
        conv_state = torch.randn(2, core.d_inner, core.conv_kernel - 1)

        conv_out, conv_state_next = core._step_causal_conv(x, conv_state)
        core.step_conv1d_min_d_inner = 10_000
        manual_out, manual_state_next = core._step_causal_conv(x, conv_state)

        assert torch.allclose(conv_out, manual_out, atol=1e-6, rtol=1e-6)
        assert torch.equal(conv_state_next, manual_state_next)

    def test_mamba_full_local_a_matrix_cache_is_versioned_and_grad_safe(self):
        torch.manual_seed(1300)
        core = MambaFullLocalCore(
            input_dim=32,
            hidden_dim=64,
            d_state=4,
            expand=2,
            conv_kernel=4,
        ).eval()
        reference = torch.randn(1, 32)

        with torch.no_grad():
            first = core._negative_a_matrix(reference)
            second = core._negative_a_matrix(reference)
            assert first.data_ptr() == second.data_ptr()
            old_value = first.clone()
            core.A_log.add_(0.1)
            third = core._negative_a_matrix(reference)
            assert third.data_ptr() != first.data_ptr()
            assert not torch.allclose(old_value, third)

        grad_value = core._negative_a_matrix(reference)
        assert grad_value.requires_grad

    def test_mamba_full_local_invalid_config_rejected(self, small_config):
        with pytest.raises(ValueError):
            PolicyV1(self._config(small_config, actor_mamba_d_state=0))
        with pytest.raises(ValueError):
            PolicyV1(self._config(small_config, actor_mamba_expand=0))
        with pytest.raises(ValueError):
            PolicyV1(self._config(small_config, actor_mamba_conv_kernel=0))
        with pytest.raises(ValueError):
            PolicyV1(self._config(small_config, actor_mamba_dt_min=0.1, actor_mamba_dt_max=0.01))


class TestHybridMambaRetNetGruActorCore:
    """Tests for the hybrid GRU + RetNet + reduced Mamba actor core.

    Verifies wiring, state sizing for the flattened ``[gru | retnet | mamba]``
    layout, forward shape contract, sequence-vs-stepwise parity in eval mode,
    finiteness under extreme inputs, state split/merge roundtrip, and that
    invalid hybrid config is rejected fast.
    """

    def _config(self, small_config, **overrides):
        base = {
            **small_config.__dict__,
            "actor_sequence_core": "hybrid_mamba_retnet_gru",
            "hybrid_branch_hidden_dim": 24,
            "hybrid_fusion_hidden_dim": 32,
            "hybrid_mamba_d_state": 8,
            "hybrid_mamba_expand": 1,
            "hybrid_mamba_conv_kernel": 4,
            "hybrid_retnet_decay": 0.95,
        }
        base.update(overrides)
        return PolicyV1Config(**base)

    def test_hybrid_policy_instantiation(self, small_config):
        cfg = self._config(small_config)
        model = PolicyV1(cfg)
        assert model.actor_hybrid is not None
        assert model.actor_mamba_full is None
        assert model.actor_mamba is None
        assert model.actor_retnet is None
        assert model.actor_lstm is None
        assert model.actor_gru is None

    def test_hybrid_state_size_matches_core(self, small_config):
        cfg = self._config(small_config)
        model = PolicyV1(cfg).eval()
        core = model.actor_hybrid
        expected = core.gru_state_size + core.retnet_state_size + core.mamba_state_size
        assert model.actor_recurrent_state_dim == expected
        state = model.initial_state(3)
        assert state.actor_gru_h.shape == (1, 3, expected)
        assert state.actor_lstm_h.shape == (1, 3, cfg.actor_lstm_hidden_dim)
        assert state.actor_lstm_c.shape == (1, 3, cfg.actor_lstm_hidden_dim)
        assert state.critic_gru_h.shape == (1, 3, cfg.critic_gru_hidden_dim)

    def test_hybrid_forward_3d_shapes(self, small_config):
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        m, p, b = _make_inputs(3, 7, cfg)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.actor_features.shape == (3, 7, cfg.actor_fusion_dim)
        assert out.entry_operational_logits.shape == (3, 7, cfg.entry_operational_dim)
        assert out.management_operational_logits.shape == (3, 7, cfg.management_operational_dim)
        assert out.value.shape == (3, 7, 1)
        assert out.state.actor_gru_h.shape == (1, 3, policy.actor_recurrent_state_dim)

    def test_hybrid_forward_2d_shapes(self, small_config):
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        m, p, b = _make_inputs(3, 1, cfg, with_time=False)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.actor_features.shape == (3, cfg.actor_fusion_dim)
        assert out.entry_operational_logits.shape == (3, cfg.entry_operational_dim)
        assert out.state.actor_gru_h.shape == (1, 3, policy.actor_recurrent_state_dim)

    def test_hybrid_sequence_matches_stepwise(self, small_config):
        torch.manual_seed(555)
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        m, p, b = _make_inputs(2, 6, cfg)
        episode_starts = torch.zeros(2, 6, dtype=torch.bool)
        episode_starts[1, 3] = True
        with torch.no_grad():
            full = policy(m, p, b, episode_starts=episode_starts)
            state = policy.initial_state(2)
            features = []
            for step in range(6):
                out = policy(
                    m[:, step, :],
                    p[:, step, :],
                    b[:, step, :],
                    state=state,
                    episode_starts=episode_starts[:, step],
                )
                features.append(out.actor_features.unsqueeze(1))
                state = out.state
            stepwise_features = torch.cat(features, dim=1)
        assert torch.allclose(full.actor_features, stepwise_features, atol=1e-5, rtol=1e-5)
        assert torch.allclose(full.state.actor_gru_h, state.actor_gru_h, atol=1e-5, rtol=1e-5)

    def test_hybrid_no_nan_or_inf(self, small_config):
        torch.manual_seed(11)
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        m = torch.randn(4, 10, cfg.market_features_dim) * 3.0
        p = torch.randn(4, 10, cfg.position_features_dim) * 3.0
        b = torch.randn(4, 10, cfg.bypass_features_dim) * 3.0
        with torch.no_grad():
            out = policy(m, p, b)
        for name in (
            "entry_operational_logits",
            "entry_semantic_logits",
            "management_operational_logits",
            "management_semantic_logits",
            "value",
        ):
            tensor = getattr(out, name)
            assert torch.isfinite(tensor).all(), f"non-finite values in {name}"
        assert torch.isfinite(out.state.actor_gru_h).all()

    def test_hybrid_state_split_merge_roundtrip(self, small_config):
        torch.manual_seed(0)
        cfg = self._config(small_config)
        model = PolicyV1(cfg).eval()
        core = model.actor_hybrid
        state = torch.randn(5, core.state_size)
        gru, retnet, mamba = core.split_state(state)
        assert gru.shape == (5, core.gru_state_size)
        assert retnet.shape == (5, core.retnet_state_size)
        assert mamba.shape == (5, core.mamba_state_size)
        merged = core.merge_state(gru, retnet, mamba)
        assert merged.shape == state.shape
        assert torch.equal(merged, state)

    def test_hybrid_zero_state_shape(self, small_config):
        cfg = self._config(small_config)
        model = PolicyV1(cfg).eval()
        core = model.actor_hybrid
        zero = core.zero_state(7)
        assert zero.shape == (7, core.state_size)
        assert torch.all(zero == 0.0)

    def test_hybrid_invalid_config_rejected(self, small_config):
        with pytest.raises(ValueError):
            PolicyV1(self._config(small_config, hybrid_branch_hidden_dim=0))
        with pytest.raises(ValueError):
            PolicyV1(self._config(small_config, hybrid_fusion_hidden_dim=0))
        with pytest.raises(ValueError):
            PolicyV1(self._config(small_config, hybrid_mamba_d_state=0))
        with pytest.raises(ValueError):
            PolicyV1(self._config(small_config, hybrid_mamba_expand=0))
        with pytest.raises(ValueError):
            PolicyV1(self._config(small_config, hybrid_mamba_conv_kernel=0))

    def test_hybrid_fast_path_matches_stepwise(self, small_config):
        torch.manual_seed(700)
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        core = policy.actor_hybrid
        state0 = core.zero_state(3)
        x = torch.randn(3, 9, cfg.actor_stem_dim)
        with torch.no_grad():
            seq_out, seq_state = core.forward_sequence(x, state0)
            s = state0
            outs = []
            for t in range(x.shape[1]):
                o_t, s = core.step(x[:, t], s)
                outs.append(o_t.unsqueeze(1))
            step_out = torch.cat(outs, dim=1)
            step_state = s
        assert torch.allclose(seq_out, step_out, atol=1e-5, rtol=1e-5)
        assert torch.allclose(seq_state, step_state, atol=1e-5, rtol=1e-5)

    def test_hybrid_fast_path_handles_mid_sequence_reset(self, small_config):
        torch.manual_seed(800)
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        m, p, b = _make_inputs(2, 8, cfg)
        episode_starts = torch.zeros(2, 8, dtype=torch.bool)
        episode_starts[0, 4] = True
        episode_starts[1, 2] = True
        with torch.no_grad():
            full = policy(m, p, b, episode_starts=episode_starts)
            state = policy.initial_state(2)
            features = []
            for step in range(8):
                out = policy(
                    m[:, step, :],
                    p[:, step, :],
                    b[:, step, :],
                    state=state,
                    episode_starts=episode_starts[:, step],
                )
                features.append(out.actor_features.unsqueeze(1))
                state = out.state
            stepwise = torch.cat(features, dim=1)
        assert torch.allclose(full.actor_features, stepwise, atol=1e-5, rtol=1e-5)
        assert torch.allclose(full.state.actor_gru_h, state.actor_gru_h, atol=1e-5, rtol=1e-5)

    def test_hybrid_branch_weights_diagnostic(self, small_config):
        """Branch-attention diagnostic is populated after forward and sums to ~1."""
        torch.manual_seed(2026)
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        core = policy.actor_hybrid
        # Empty before any step.
        core.reset_diagnostics()
        assert core.last_branch_weights_mean is None
        assert core.last_branch_weights_entropy is None
        m, p, b = _make_inputs(3, 8, cfg)
        with torch.no_grad():
            policy(m, p, b)
        mean = core.last_branch_weights_mean
        assert mean is not None
        assert mean.shape == (3,)
        assert torch.isfinite(mean).all()
        assert abs(float(mean.sum().item()) - 1.0) < 1e-5
        entropy = core.last_branch_weights_entropy
        assert entropy is not None
        # 3-branch entropy upper bound ln(3) ~= 1.0986; uniform => ~ln(3), collapsed => ~0.
        assert 0.0 <= entropy <= math.log(3.0) + 1e-6
        # Reset clears diagnostic.
        core.reset_diagnostics()
        assert core.last_branch_weights_mean is None

    def test_hybrid_diagnostic_does_not_break_grad(self, small_config):
        """Diagnostic accumulation must not pollute or break autograd."""
        torch.manual_seed(0)
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).train()
        policy.actor_hybrid.reset_diagnostics()
        m, p, b = _make_inputs(2, 4, cfg)
        out = policy(m, p, b)
        loss = out.value.mean() + out.entry_operational_logits.mean()
        loss.backward()
        # Some grad should appear on the hybrid's parameters.
        any_grad = any(
            param.grad is not None and torch.isfinite(param.grad).any()
            for param in policy.actor_hybrid.parameters()
        )
        assert any_grad


class TestHybridRetNetGruMambaGateActorCore:
    """Tests for the cheap mamba-gate hybrid actor core."""

    def _config(self, small_config, **overrides):
        base = {
            **small_config.__dict__,
            "actor_sequence_core": "hybrid_retnet_gru_mambagate",
            "hybrid_branch_hidden_dim": 24,
            "hybrid_fusion_hidden_dim": 32,
            "hybrid_gate_hidden_dim": 24,
            "hybrid_gate_state_dim": 24,
            "hybrid_gate_dt_min": 0.001,
            "hybrid_gate_dt_max": 0.1,
            "hybrid_gate_residual_scale": 0.25,
            "hybrid_retnet_decay": 0.95,
        }
        base.update(overrides)
        return PolicyV1Config(**base)

    def test_mambagate_policy_instantiation(self, small_config):
        cfg = self._config(small_config)
        model = PolicyV1(cfg)
        assert model.actor_mambagate is not None
        assert model.actor_hybrid is None
        assert model.actor_mamba_full is None
        assert model.actor_mamba is None
        assert model.actor_retnet is None
        assert model.actor_lstm is None
        assert model.actor_gru is None

    def test_mambagate_state_size_matches_core(self, small_config):
        cfg = self._config(small_config)
        model = PolicyV1(cfg).eval()
        core = model.actor_mambagate
        expected = core.gru_state_size + core.retnet_state_size + core.gate_state_total
        assert model.actor_recurrent_state_dim == expected
        state = model.initial_state(3)
        assert state.actor_gru_h.shape == (1, 3, expected)
        assert state.actor_lstm_h.shape == (1, 3, cfg.actor_lstm_hidden_dim)

    def test_mambagate_forward_3d_shapes(self, small_config):
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        m, p, b = _make_inputs(3, 7, cfg)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.actor_features.shape == (3, 7, cfg.actor_fusion_dim)
        assert out.entry_operational_logits.shape == (3, 7, cfg.entry_operational_dim)
        assert out.value.shape == (3, 7, 1)
        assert out.state.actor_gru_h.shape == (1, 3, policy.actor_recurrent_state_dim)
        assert out.sequence_gate_raw_weights is not None
        assert out.sequence_gate_effective_weights is not None
        assert out.sequence_gate_raw_weights.shape == (3, 7, 2)
        assert out.sequence_gate_effective_weights.shape == (3, 7, 2)

    def test_mambagate_forward_2d_shapes(self, small_config):
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        m, p, b = _make_inputs(3, 1, cfg, with_time=False)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.actor_features.shape == (3, cfg.actor_fusion_dim)
        assert out.state.actor_gru_h.shape == (1, 3, policy.actor_recurrent_state_dim)
        assert out.sequence_gate_raw_weights is not None
        assert out.sequence_gate_raw_weights.shape == (3, 2)

    def test_mambagate_branch_floor_keeps_retnet_alive(self, small_config):
        torch.manual_seed(4300)
        cfg = self._config(small_config, hybrid_gate_min_branch_weight=0.15)
        policy = PolicyV1(cfg).eval()
        m, p, b = _make_inputs(4, 8, cfg)
        with torch.no_grad():
            out = policy(m, p, b)
        raw = out.sequence_gate_raw_weights
        effective = out.sequence_gate_effective_weights
        assert raw is not None
        assert effective is not None
        assert torch.allclose(raw.sum(dim=-1), torch.ones_like(raw[..., 0]), atol=1e-6)
        assert torch.allclose(effective.sum(dim=-1), torch.ones_like(effective[..., 0]), atol=1e-6)
        assert float(effective.min().item()) >= 0.15 - 1e-6
        assert torch.allclose(effective, raw * 0.70 + 0.15, atol=1e-6, rtol=1e-6)

    def test_mambagate_sequence_matches_stepwise(self, small_config):
        torch.manual_seed(909)
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        m, p, b = _make_inputs(2, 6, cfg)
        episode_starts = torch.zeros(2, 6, dtype=torch.bool)
        episode_starts[1, 3] = True
        with torch.no_grad():
            full = policy(m, p, b, episode_starts=episode_starts)
            state = policy.initial_state(2)
            features = []
            for step in range(6):
                out = policy(
                    m[:, step, :],
                    p[:, step, :],
                    b[:, step, :],
                    state=state,
                    episode_starts=episode_starts[:, step],
                )
                features.append(out.actor_features.unsqueeze(1))
                state = out.state
            stepwise_features = torch.cat(features, dim=1)
        assert torch.allclose(full.actor_features, stepwise_features, atol=1e-5, rtol=1e-5)
        assert torch.allclose(full.state.actor_gru_h, state.actor_gru_h, atol=1e-5, rtol=1e-5)

    def test_mambagate_no_nan_or_inf(self, small_config):
        torch.manual_seed(13)
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        m = torch.randn(4, 10, cfg.market_features_dim) * 3.0
        p = torch.randn(4, 10, cfg.position_features_dim) * 3.0
        b = torch.randn(4, 10, cfg.bypass_features_dim) * 3.0
        with torch.no_grad():
            out = policy(m, p, b)
        for name in (
            "entry_operational_logits",
            "entry_semantic_logits",
            "management_operational_logits",
            "management_semantic_logits",
            "value",
        ):
            tensor = getattr(out, name)
            assert torch.isfinite(tensor).all(), f"non-finite values in {name}"
        assert torch.isfinite(out.state.actor_gru_h).all()

    def test_mambagate_state_split_merge_roundtrip(self, small_config):
        torch.manual_seed(0)
        cfg = self._config(small_config)
        model = PolicyV1(cfg).eval()
        core = model.actor_mambagate
        state = torch.randn(5, core.state_size)
        gru, retnet, gate = core.split_state(state)
        assert gru.shape == (5, core.gru_state_size)
        assert retnet.shape == (5, core.retnet_state_size)
        assert gate.shape == (5, core.gate_hidden_dim, core.d_state_per_channel)
        merged = core.merge_state(gru, retnet, gate)
        assert merged.shape == state.shape
        assert torch.equal(merged, state)

    def test_mambagate_migrates_legacy_gate_projection_state_dict(self, small_config):
        cfg = self._config(small_config)
        core = HybridRetNetGruMambaGateCore(
            input_dim=cfg.actor_stem_dim,
            output_dim=cfg.actor_gru_hidden_dim,
            branch_hidden=cfg.hybrid_branch_hidden_dim,
            fusion_hidden=cfg.hybrid_fusion_hidden_dim,
            gate_hidden_dim=cfg.hybrid_gate_hidden_dim,
            gate_state_dim=cfg.hybrid_gate_state_dim,
            gate_dt_min=cfg.hybrid_gate_dt_min,
            gate_dt_max=cfg.hybrid_gate_dt_max,
            gate_dt_init_floor=cfg.actor_mamba_dt_init_floor,
            gate_residual_scale=cfg.hybrid_gate_residual_scale,
            retnet_decay=cfg.hybrid_retnet_decay,
            dropout=cfg.dropout,
        )
        state = core.state_dict()
        fused_weight = state.pop("gate_xbc_proj.weight")
        dt_bias = state.pop("gate_dt_bias")
        hidden = core.gate_hidden_dim
        d_state = core.d_state_per_channel
        legacy_state = dict(state)
        legacy_state["gate_dt_proj.weight"] = fused_weight[:hidden].clone()
        legacy_state["gate_dt_proj.bias"] = dt_bias.clone()
        legacy_state["gate_b_proj.weight"] = fused_weight[hidden : hidden + d_state].clone()
        legacy_state["gate_c_proj.weight"] = fused_weight[hidden + d_state :].clone()

        migrated = HybridRetNetGruMambaGateCore(
            input_dim=cfg.actor_stem_dim,
            output_dim=cfg.actor_gru_hidden_dim,
            branch_hidden=cfg.hybrid_branch_hidden_dim,
            fusion_hidden=cfg.hybrid_fusion_hidden_dim,
            gate_hidden_dim=cfg.hybrid_gate_hidden_dim,
            gate_state_dim=cfg.hybrid_gate_state_dim,
            gate_dt_min=cfg.hybrid_gate_dt_min,
            gate_dt_max=cfg.hybrid_gate_dt_max,
            gate_dt_init_floor=cfg.actor_mamba_dt_init_floor,
            gate_residual_scale=cfg.hybrid_gate_residual_scale,
            retnet_decay=cfg.hybrid_retnet_decay,
            dropout=cfg.dropout,
        )
        migrated.load_state_dict(legacy_state)

        assert torch.equal(migrated.gate_xbc_proj.weight, fused_weight)
        assert torch.equal(migrated.gate_dt_bias, dt_bias)

    def test_mambagate_a_matrix_cache_is_versioned_and_grad_safe(self, small_config):
        torch.manual_seed(1700)
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        core = policy.actor_mambagate
        reference = torch.randn(1, cfg.actor_stem_dim)

        with torch.no_grad():
            first = core._negative_gate_a_matrix(reference)
            second = core._negative_gate_a_matrix(reference)
            assert first.data_ptr() == second.data_ptr()
            old_value = first.clone()
            core.gate_A_log.add_(0.1)
            third = core._negative_gate_a_matrix(reference)
            assert third.data_ptr() != first.data_ptr()
            assert not torch.allclose(old_value, third)

        grad_value = core._negative_gate_a_matrix(reference)
        assert grad_value.requires_grad

    def test_mambagate_gate_weights_diagnostic(self, small_config):
        torch.manual_seed(17)
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        core = policy.actor_mambagate
        core.reset_diagnostics()
        assert core.last_gate_weights_mean is None
        m, p, b = _make_inputs(3, 5, cfg)
        with torch.no_grad():
            policy(m, p, b)
        mean = core.last_gate_weights_mean
        assert mean is not None
        assert mean.shape == (2,)
        assert torch.isfinite(mean).all()
        assert abs(float(mean.sum().item()) - 1.0) < 1e-5
        raw_mean = core.last_gate_raw_weights_mean
        assert raw_mean is not None
        assert raw_mean.shape == (2,)
        assert torch.isfinite(raw_mean).all()
        assert abs(float(raw_mean.sum().item()) - 1.0) < 1e-5
        entropy = core.last_gate_weights_entropy
        assert entropy is not None
        assert 0.0 <= entropy <= math.log(2.0) + 1e-6
        raw_entropy = core.last_gate_raw_weights_entropy
        assert raw_entropy is not None
        assert 0.0 <= raw_entropy <= math.log(2.0) + 1e-6

    def test_mambagate_zero_state_shape(self, small_config):
        cfg = self._config(small_config)
        model = PolicyV1(cfg).eval()
        core = model.actor_mambagate
        zero = core.zero_state(7)
        assert zero.shape == (7, core.state_size)
        assert torch.all(zero == 0.0)

    def test_mambagate_fast_path_matches_stepwise(self, small_config):
        """Direct forward_sequence vs iterated step() on the core."""
        torch.manual_seed(404)
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        core = policy.actor_mambagate
        state0 = core.zero_state(3)
        x = torch.randn(3, 9, cfg.actor_stem_dim)
        with torch.no_grad():
            seq_out, seq_state = core.forward_sequence(x, state0)
            s = state0
            outs = []
            for t in range(x.shape[1]):
                o_t, s = core.step(x[:, t], s)
                outs.append(o_t.unsqueeze(1))
            step_out = torch.cat(outs, dim=1)
            step_state = s
        assert torch.allclose(seq_out, step_out, atol=1e-5, rtol=1e-5)
        assert torch.allclose(seq_state, step_state, atol=1e-5, rtol=1e-5)

    def test_mambagate_fast_path_handles_mid_sequence_reset(self, small_config):
        """Reset inside the rollout window through PolicyV1.forward."""
        torch.manual_seed(606)
        cfg = self._config(small_config)
        policy = PolicyV1(cfg).eval()
        m, p, b = _make_inputs(2, 8, cfg)
        episode_starts = torch.zeros(2, 8, dtype=torch.bool)
        episode_starts[0, 3] = True
        episode_starts[1, 5] = True
        with torch.no_grad():
            full = policy(m, p, b, episode_starts=episode_starts)
            state = policy.initial_state(2)
            features = []
            for step in range(8):
                out = policy(
                    m[:, step, :],
                    p[:, step, :],
                    b[:, step, :],
                    state=state,
                    episode_starts=episode_starts[:, step],
                )
                features.append(out.actor_features.unsqueeze(1))
                state = out.state
            stepwise = torch.cat(features, dim=1)
        assert torch.allclose(full.actor_features, stepwise, atol=1e-5, rtol=1e-5)
        assert torch.allclose(full.state.actor_gru_h, state.actor_gru_h, atol=1e-5, rtol=1e-5)

    def test_mambagate_invalid_config_rejected(self, small_config):
        with pytest.raises(ValueError):
            PolicyV1(self._config(small_config, hybrid_gate_hidden_dim=0))
        with pytest.raises(ValueError):
            PolicyV1(self._config(small_config, hybrid_gate_state_dim=0))
        with pytest.raises(ValueError):
            PolicyV1(self._config(small_config, hybrid_gate_residual_scale=-0.1))
        with pytest.raises(ValueError):
            PolicyV1(self._config(small_config, hybrid_gate_residual_scale=1.5))
        with pytest.raises(ValueError):
            PolicyV1(self._config(small_config, hybrid_gate_min_branch_weight=-0.1))
        with pytest.raises(ValueError):
            PolicyV1(self._config(small_config, hybrid_gate_min_branch_weight=0.5))
        with pytest.raises(ValueError):
            PolicyV1(
                self._config(small_config, hybrid_gate_dt_min=0.2, hybrid_gate_dt_max=0.1)
            )
        with pytest.raises(ValueError):
            # gate_state_dim not a multiple of gate_hidden_dim
            PolicyV1(
                self._config(small_config, hybrid_gate_hidden_dim=24, hybrid_gate_state_dim=25)
            )


# ===========================================================================
# 5. forward() with state  (5+ tests)
# ===========================================================================

class TestForwardWithState:
    def test_forward_state_none(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out = policy(m, p, b, state=None)
        assert out.state is not None

    def test_forward_explicit_state(self, policy, small_config):
        state = policy.initial_state(2)
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out = policy(m, p, b, state=state)
        assert out.state is not None

    def test_state_changes_after_forward(self, policy, small_config):
        state = policy.initial_state(2)
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out = policy(m, p, b, state=state)
        assert not torch.allclose(out.state.actor_lstm_h, state.actor_lstm_h, atol=1e-8)

    def test_state_propagation_two_calls(self, policy, small_config):
        m1, p1, b1 = _make_inputs(2, 5, small_config)
        m2, p2, b2 = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out1 = policy(m1, p1, b1)
            out2 = policy(m2, p2, b2, state=out1.state)
        # Second call's output state should differ from first call's
        assert not torch.allclose(out1.state.actor_lstm_h, out2.state.actor_lstm_h, atol=1e-8)

    def test_explicit_vs_none_state_differ(self, policy, small_config):
        torch.manual_seed(99)
        m, p, b = _make_inputs(2, 5, small_config)
        # Create a strongly non-zero state so outputs clearly differ
        state = policy.initial_state(2)
        state.actor_lstm_h.fill_(5.0)
        state.actor_lstm_c.fill_(5.0)
        state.actor_gru_h.fill_(5.0)
        state.critic_gru_h.fill_(5.0)
        with torch.no_grad():
            out_none = policy(m, p, b, state=None)
            out_explicit = policy(m, p, b, state=state)
        # At least one output tensor should differ
        differs = (
            not torch.allclose(out_none.value, out_explicit.value, atol=1e-4)
            or not torch.allclose(out_none.entry_operational_logits,
                                  out_explicit.entry_operational_logits, atol=1e-4)
        )
        assert differs, "Outputs should differ when initial states differ"

    def test_state_output_batch_matches_input(self, policy, small_config):
        batch = 3
        m, p, b = _make_inputs(batch, 5, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.state.actor_lstm_h.shape[1] == batch


# ===========================================================================
# 6. forward() with episode_starts  (8+ tests)
# ===========================================================================

class TestForwardWithEpisodeStarts:
    def test_episode_starts_none(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out = policy(m, p, b, episode_starts=None)
        assert out is not None

    def test_episode_starts_all_false(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        ep = torch.zeros(2, 5, dtype=torch.bool)
        with torch.no_grad():
            out = policy(m, p, b, episode_starts=ep)
        assert out is not None

    def test_episode_starts_first_step_true(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        ep = torch.zeros(2, 5, dtype=torch.bool)
        ep[:, 0] = True
        with torch.no_grad():
            out = policy(m, p, b, episode_starts=ep)
        assert out.value.shape == (2, 5, 1)

    def test_episode_starts_mid_sequence(self, policy, small_config):
        m, p, b = _make_inputs(2, 10, small_config)
        ep = torch.zeros(2, 10, dtype=torch.bool)
        ep[:, 5] = True
        with torch.no_grad():
            out = policy(m, p, b, episode_starts=ep)
        assert out.entry_operational_logits.shape == (2, 10, 3)

    def test_episode_starts_all_true(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        ep = torch.ones(2, 5, dtype=torch.bool)
        with torch.no_grad():
            out = policy(m, p, b, episode_starts=ep)
        assert out.value.shape == (2, 5, 1)

    def test_episode_starts_1d_gets_unsqueezed(self, policy, small_config):
        # 1D tensor of length seq_len gets unsqueezed to (seq_len, 1).
        # So we need batch_size=seq_len, time=1 to match (seq_len, 1).
        m, p, b = _make_inputs(5, 1, small_config)
        ep = torch.zeros(5, dtype=torch.bool)
        # _prepare_episode_starts unsqueezes 1D (5,) -> (5, 1) matching (batch=5, seq=1)
        with torch.no_grad():
            out = policy(m, p, b, episode_starts=ep)
        assert out is not None

    def test_episode_starts_wrong_shape_raises(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        ep = torch.zeros(3, 7, dtype=torch.bool)  # wrong shape
        with pytest.raises(ValueError, match="episode_starts must have shape"):
            policy(m, p, b, episode_starts=ep)

    def test_state_reset_when_episode_starts_true(self, policy, small_config):
        """When episode_starts is True at step 0, the initial state should be
        zeroed out, yielding the same result as zero initial state."""
        m, p, b = _make_inputs(2, 5, small_config)

        # Non-zero initial state with episode_starts True at step 0
        state = policy.initial_state(2)
        state.actor_lstm_h.fill_(1.0)
        state.actor_lstm_c.fill_(1.0)
        state.actor_gru_h.fill_(1.0)
        state.critic_gru_h.fill_(1.0)
        ep = torch.zeros(2, 5, dtype=torch.bool)
        ep[:, 0] = True

        # Zero initial state with no episode starts
        state_zero = policy.initial_state(2)
        ep_zero = torch.zeros(2, 5, dtype=torch.bool)

        with torch.no_grad():
            out_reset = policy(m, p, b, state=state, episode_starts=ep)
            out_zero = policy(m, p, b, state=state_zero, episode_starts=ep_zero)

        assert torch.allclose(out_reset.value, out_zero.value, atol=1e-5)

    def test_episode_starts_affects_output(self, policy, small_config):
        """Different episode_starts patterns should produce different outputs."""
        torch.manual_seed(10)
        m, p, b = _make_inputs(2, 10, small_config)
        state = policy.initial_state(2)
        state.actor_lstm_h.fill_(0.5)
        state.actor_gru_h.fill_(0.5)

        ep_none = torch.zeros(2, 10, dtype=torch.bool)
        ep_mid = torch.zeros(2, 10, dtype=torch.bool)
        ep_mid[:, 5] = True

        with torch.no_grad():
            out_none = policy(m, p, b, state=state, episode_starts=ep_none)
            out_mid = policy(m, p, b, state=state, episode_starts=ep_mid)

        # After step 5, outputs should differ due to state reset
        assert not torch.allclose(
            out_none.entry_operational_logits[:, 5:, :],
            out_mid.entry_operational_logits[:, 5:, :],
            atol=1e-5,
        )


# ===========================================================================
# 7. Action masking  (15+ tests)
# ===========================================================================

class TestActionMasking:
    def test_no_masks(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out_nomask = policy(m, p, b, action_masks=None)
        assert out_nomask.entry_operational_logits.shape == (2, 5, 3)

    def test_all_true_mask_unchanged(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        masks = {
            "entry_operational": torch.ones(2, 5, 3, dtype=torch.bool),
            "management_operational": torch.ones(2, 5, 3, dtype=torch.bool),
            "entry_semantic": torch.ones(2, 5, 7, dtype=torch.bool),
            "management_semantic": torch.ones(2, 5, 7, dtype=torch.bool),
        }
        with torch.no_grad():
            out_nomask = policy(m, p, b, action_masks=None)
            out_masked = policy(m, p, b, action_masks=masks)
        assert torch.allclose(out_nomask.entry_operational_logits,
                              out_masked.entry_operational_logits, atol=1e-6)

    def test_mask_one_action_disabled(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        mask = torch.ones(2, 5, 3, dtype=torch.bool)
        mask[:, :, 0] = False  # disable action 0
        masks = {"entry_operational": mask}
        with torch.no_grad():
            out = policy(m, p, b, action_masks=masks)
        assert torch.all(out.entry_operational_logits[:, :, 0] == INVALID_LOGIT)

    def test_mask_all_disabled_fallback(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        mask = torch.zeros(2, 5, 3, dtype=torch.bool)  # all disabled
        masks = {"entry_operational": mask}
        with torch.no_grad():
            out = policy(m, p, b, action_masks=masks)
        # fallback_index for entry_operational is 1
        assert torch.all(out.entry_operational_logits[:, :, 1] == 0.0)
        assert torch.all(out.entry_operational_logits[:, :, 0] == INVALID_LOGIT)
        assert torch.all(out.entry_operational_logits[:, :, 2] == INVALID_LOGIT)

    def test_entry_operational_fallback_index_1(self, policy, small_config):
        m, p, b = _make_inputs(1, 1, small_config)
        mask = torch.zeros(1, 1, 3, dtype=torch.bool)
        masks = {"entry_operational": mask}
        with torch.no_grad():
            out = policy(m, p, b, action_masks=masks)
        assert out.entry_operational_logits[0, 0, 1].item() == pytest.approx(0.0)

    def test_management_operational_fallback_index_0(self, policy, small_config):
        m, p, b = _make_inputs(1, 1, small_config)
        mask = torch.zeros(1, 1, 3, dtype=torch.bool)
        masks = {"management_operational": mask}
        with torch.no_grad():
            out = policy(m, p, b, action_masks=masks)
        assert out.management_operational_logits[0, 0, 0].item() == pytest.approx(0.0)

    def test_entry_semantic_fallback_index_6(self, policy, small_config):
        m, p, b = _make_inputs(1, 1, small_config)
        mask = torch.zeros(1, 1, 7, dtype=torch.bool)
        masks = {"entry_semantic": mask}
        with torch.no_grad():
            out = policy(m, p, b, action_masks=masks)
        assert out.entry_semantic_logits[0, 0, 6].item() == pytest.approx(0.0)

    def test_management_semantic_fallback_index_6(self, policy, small_config):
        m, p, b = _make_inputs(1, 1, small_config)
        mask = torch.zeros(1, 1, 7, dtype=torch.bool)
        masks = {"management_semantic": mask}
        with torch.no_grad():
            out = policy(m, p, b, action_masks=masks)
        assert out.management_semantic_logits[0, 0, 6].item() == pytest.approx(0.0)

    def test_mask_broadcast_2d_to_3d(self, policy, small_config):
        """A (batch, dim) mask should broadcast over the time axis for (batch, time, dim) logits."""
        m, p, b = _make_inputs(2, 5, small_config)
        mask = torch.ones(2, 3, dtype=torch.bool)
        mask[:, 2] = False
        masks = {"entry_operational": mask}
        with torch.no_grad():
            out = policy(m, p, b, action_masks=masks)
        # action 2 should be masked across all timesteps
        assert torch.all(out.entry_operational_logits[:, :, 2] == INVALID_LOGIT)

    def test_entry_operational_final_mask_overrides_base_mask(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        base_mask = torch.zeros(2, 5, 3, dtype=torch.bool)
        final_mask = torch.zeros(2, 5, 3, dtype=torch.bool)
        final_mask[:, :, 2] = True
        masks = {
            "entry_operational": base_mask,
            "entry_operational_final": final_mask,
        }

        with torch.no_grad():
            out = policy(m, p, b, action_masks=masks)

        assert torch.all(out.effective_entry_operational_mask == final_mask)
        assert torch.all(out.entry_operational_logits[:, :, 0] == INVALID_LOGIT)
        assert torch.all(out.entry_operational_logits[:, :, 1] == INVALID_LOGIT)
        assert torch.all(out.entry_operational_logits[:, :, 2] != INVALID_LOGIT)

    def test_mask_as_float_tensor(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        mask = torch.ones(2, 5, 3, dtype=torch.float32)
        mask[:, :, 0] = 0.0  # disabled (not > 0)
        masks = {"entry_operational": mask}
        with torch.no_grad():
            out = policy(m, p, b, action_masks=masks)
        assert torch.all(out.entry_operational_logits[:, :, 0] == INVALID_LOGIT)

    def test_mask_as_int_tensor(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        mask = torch.ones(2, 5, 3, dtype=torch.int32)
        mask[:, :, 0] = 0
        masks = {"entry_operational": mask}
        with torch.no_grad():
            out = policy(m, p, b, action_masks=masks)
        assert torch.all(out.entry_operational_logits[:, :, 0] == INVALID_LOGIT)

    def test_mask_as_bool_tensor(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        mask = torch.ones(2, 5, 3, dtype=torch.bool)
        mask[:, :, 0] = False
        masks = {"entry_operational": mask}
        with torch.no_grad():
            out = policy(m, p, b, action_masks=masks)
        assert torch.all(out.entry_operational_logits[:, :, 0] == INVALID_LOGIT)

    def test_all_zero_mask_only_fallback_valid(self, policy, small_config):
        m, p, b = _make_inputs(1, 1, small_config)
        mask = torch.zeros(1, 1, 7, dtype=torch.bool)
        masks = {"entry_semantic": mask}
        with torch.no_grad():
            out = policy(m, p, b, action_masks=masks)
        logits = out.entry_semantic_logits[0, 0]
        # fallback index 6 should be 0.0, all others INVALID_LOGIT
        for i in range(6):
            assert logits[i].item() == pytest.approx(INVALID_LOGIT)
        assert logits[6].item() == pytest.approx(0.0)

    def test_partial_mask_correct_logits(self, policy, small_config):
        m, p, b = _make_inputs(1, 1, small_config)
        mask = torch.tensor([[[True, False, True]]])  # action 1 disabled
        masks = {"entry_operational": mask}
        with torch.no_grad():
            out = policy(m, p, b, action_masks=masks)
        logits = out.entry_operational_logits[0, 0]
        assert logits[1].item() == pytest.approx(INVALID_LOGIT)
        assert logits[0].item() != INVALID_LOGIT
        assert logits[2].item() != INVALID_LOGIT

    def test_apply_mask_none_returns_unchanged(self, policy):
        logits = torch.randn(2, 5, 3)
        result = policy._apply_mask(logits, None, fallback_index=0)
        assert torch.equal(logits, result)


# ===========================================================================
# 8. sample_actions  (8+ tests)
# ===========================================================================

class TestSampleActions:
    def test_returns_correct_keys(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
            actions, log_probs, entropies = policy.sample_actions(out)
        expected_keys = {"entry_operational", "entry_semantic",
                         "management_operational", "management_semantic"}
        assert set(actions.keys()) == expected_keys

    def test_deterministic_returns_argmax(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
            actions, _, _ = policy.sample_actions(out, deterministic=True)
        # Verify each action matches argmax of logits
        assert torch.equal(
            actions["entry_operational"],
            out.entry_operational_logits.argmax(dim=-1),
        )
        assert torch.equal(
            actions["entry_semantic"],
            out.entry_semantic_logits.argmax(dim=-1),
        )

    def test_stochastic_returns_valid_indices(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
            actions, _, _ = policy.sample_actions(out, deterministic=False)
        assert torch.all(actions["entry_operational"] >= 0)
        assert torch.all(actions["entry_operational"] < 3)
        assert torch.all(actions["entry_semantic"] >= 0)
        assert torch.all(actions["entry_semantic"] < 7)
        assert torch.all(actions["management_operational"] >= 0)
        assert torch.all(actions["management_operational"] < 3)
        assert torch.all(actions["management_semantic"] >= 0)
        assert torch.all(actions["management_semantic"] < 7)

    def test_log_probs_are_negative(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
            _, log_probs, _ = policy.sample_actions(out)
        for name, lp in log_probs.items():
            assert torch.all(lp <= 0.0), f"log_probs[{name}] has positive values"

    def test_entropies_are_non_negative(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
            _, _, entropies = policy.sample_actions(out)
        for name, ent in entropies.items():
            assert torch.all(ent >= 0.0), f"entropies[{name}] has negative values"

    def test_masked_action_not_sampled_deterministic(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        mask = torch.ones(2, 5, 3, dtype=torch.bool)
        mask[:, :, 0] = False  # disable action 0
        masks = {"entry_operational": mask}
        with torch.no_grad():
            out = policy(m, p, b, action_masks=masks)
            actions, _, _ = policy.sample_actions(out, deterministic=True)
        # action 0 should never be picked
        assert torch.all(actions["entry_operational"] != 0)

    def test_repeated_deterministic_same_result(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
            a1, _, _ = policy.sample_actions(out, deterministic=True)
            a2, _, _ = policy.sample_actions(out, deterministic=True)
        for key in a1:
            assert torch.equal(a1[key], a2[key])

    def test_sample_actions_2d_input(self, policy, small_config):
        m, p, b = _make_inputs(4, 1, small_config, with_time=False)
        with torch.no_grad():
            out = policy(m, p, b)
            actions, log_probs, entropies = policy.sample_actions(out)
        assert actions["entry_operational"].shape == (4,)
        assert log_probs["entry_operational"].shape == (4,)
        assert entropies["entry_operational"].shape == (4,)


# ===========================================================================
# 9. evaluate_actions  (5+ tests)
# ===========================================================================

class TestEvaluateActions:
    def test_returns_log_probs_and_entropies(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
            actions, _, _ = policy.sample_actions(out)
            log_probs, entropies = policy.evaluate_actions(out, actions)
        assert isinstance(log_probs, dict)
        assert isinstance(entropies, dict)

    def test_same_keys_as_sample(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
            actions, sample_lp, sample_ent = policy.sample_actions(out)
            eval_lp, eval_ent = policy.evaluate_actions(out, actions)
        assert set(eval_lp.keys()) == set(sample_lp.keys())
        assert set(eval_ent.keys()) == set(sample_ent.keys())

    def test_log_prob_matches_sample(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
            actions, sample_lp, _ = policy.sample_actions(out, deterministic=True)
            eval_lp, _ = policy.evaluate_actions(out, actions)
        for key in sample_lp:
            assert torch.allclose(sample_lp[key], eval_lp[key], atol=1e-6)

    def test_entropy_matches_sample(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
            actions, _, sample_ent = policy.sample_actions(out)
            _, eval_ent = policy.evaluate_actions(out, actions)
        for key in sample_ent:
            assert torch.allclose(sample_ent[key], eval_ent[key], atol=1e-6)

    def test_evaluate_different_actions(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
            actions_a = {
                "entry_operational": torch.zeros(2, 5, dtype=torch.long),
                "entry_semantic": torch.zeros(2, 5, dtype=torch.long),
                "management_operational": torch.zeros(2, 5, dtype=torch.long),
                "management_semantic": torch.zeros(2, 5, dtype=torch.long),
            }
            actions_b = {
                "entry_operational": torch.ones(2, 5, dtype=torch.long),
                "entry_semantic": torch.ones(2, 5, dtype=torch.long),
                "management_operational": torch.ones(2, 5, dtype=torch.long),
                "management_semantic": torch.ones(2, 5, dtype=torch.long),
            }
            lp_a, _ = policy.evaluate_actions(out, actions_a)
            lp_b, _ = policy.evaluate_actions(out, actions_b)
        # Different actions should have different log probs
        for key in lp_a:
            assert not torch.allclose(lp_a[key], lp_b[key])


# ===========================================================================
# 10. build_distributions  (3+ tests)
# ===========================================================================

class TestBuildDistributions:
    def test_returns_dict_of_categorical(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
            dists = policy.build_distributions(out)
        for name, dist in dists.items():
            assert isinstance(dist, Categorical), f"{name} is not Categorical"

    def test_correct_keys(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
            dists = policy.build_distributions(out)
        expected = {"entry_operational", "entry_semantic",
                    "management_operational", "management_semantic"}
        assert set(dists.keys()) == expected

    def test_logits_match_output(self, policy, small_config):
        """Categorical normalizes logits (subtracts log-partition), so we compare
        the resulting probabilities which must match softmax of the raw logits."""
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
            dists = policy.build_distributions(out)
        # Probabilities from Categorical should match softmax of raw logits
        assert torch.allclose(dists["entry_operational"].probs,
                              torch.softmax(out.entry_operational_logits, dim=-1), atol=1e-5)
        assert torch.allclose(dists["entry_semantic"].probs,
                              torch.softmax(out.entry_semantic_logits, dim=-1), atol=1e-5)
        assert torch.allclose(dists["management_operational"].probs,
                              torch.softmax(out.management_operational_logits, dim=-1), atol=1e-5)
        assert torch.allclose(dists["management_semantic"].probs,
                              torch.softmax(out.management_semantic_logits, dim=-1), atol=1e-5)

    def test_probs_sum_to_one(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
            dists = policy.build_distributions(out)
        for name, dist in dists.items():
            prob_sums = dist.probs.sum(dim=-1)
            assert torch.allclose(prob_sums, torch.ones_like(prob_sums), atol=1e-5), \
                f"{name} probs don't sum to 1"


# ===========================================================================
# 11. _recurrent_segments  (8+ tests)
# ===========================================================================

class TestRecurrentSegments:
    def test_no_episode_starts_single_segment(self):
        ep = torch.zeros(2, 10, dtype=torch.bool)
        segments = PolicyV1._recurrent_segments(ep)
        assert segments == [(0, 10)]

    def test_start_at_step_0_single_segment(self):
        ep = torch.zeros(2, 10, dtype=torch.bool)
        ep[:, 0] = True  # step 0 boundary is NOT in episode_starts[:, 1:]
        segments = PolicyV1._recurrent_segments(ep)
        assert segments == [(0, 10)]

    def test_start_at_step_5(self):
        ep = torch.zeros(2, 10, dtype=torch.bool)
        ep[:, 5] = True
        segments = PolicyV1._recurrent_segments(ep)
        assert segments == [(0, 5), (5, 10)]

    def test_multiple_starts(self):
        ep = torch.zeros(2, 10, dtype=torch.bool)
        ep[:, 3] = True
        ep[:, 7] = True
        segments = PolicyV1._recurrent_segments(ep)
        assert segments == [(0, 3), (3, 7), (7, 10)]

    def test_every_step_is_start(self):
        ep = torch.ones(1, 10, dtype=torch.bool)
        segments = PolicyV1._recurrent_segments(ep)
        # step 0 is NOT counted in [:, 1:], so steps 1-9 are boundaries
        expected = [(0, 1)] + [(i, i + 1) for i in range(1, 10)]
        assert segments == expected

    def test_seq_len_1(self):
        ep = torch.zeros(1, 1, dtype=torch.bool)
        segments = PolicyV1._recurrent_segments(ep)
        assert segments == [(0, 1)]

    def test_batch_different_starts_any_triggers(self):
        """If any batch element has True at a step, it's a boundary."""
        ep = torch.zeros(2, 10, dtype=torch.bool)
        ep[0, 3] = True  # only batch 0
        ep[1, 7] = True  # only batch 1
        segments = PolicyV1._recurrent_segments(ep)
        assert segments == [(0, 3), (3, 7), (7, 10)]

    def test_start_at_last_step(self):
        ep = torch.zeros(1, 5, dtype=torch.bool)
        ep[:, 4] = True
        segments = PolicyV1._recurrent_segments(ep)
        assert segments == [(0, 4), (4, 5)]


# ===========================================================================
# 12. _ensure_time_axis  (4+ tests)
# ===========================================================================

class TestEnsureTimeAxis:
    def test_2d_unsqueeze(self):
        t = torch.randn(4, 16)
        result, squeeze = PolicyV1._ensure_time_axis(t)
        assert result.shape == (4, 1, 16)
        assert squeeze is True

    def test_3d_no_change(self):
        t = torch.randn(4, 10, 16)
        result, squeeze = PolicyV1._ensure_time_axis(t)
        assert result.shape == (4, 10, 16)
        assert squeeze is False

    def test_1d_raises(self):
        t = torch.randn(16)
        with pytest.raises(ValueError, match="Expected tensor"):
            PolicyV1._ensure_time_axis(t)

    def test_4d_raises(self):
        t = torch.randn(2, 3, 4, 5)
        with pytest.raises(ValueError, match="Expected tensor"):
            PolicyV1._ensure_time_axis(t)

    def test_2d_values_preserved(self):
        t = torch.tensor([[1.0, 2.0, 3.0]])
        result, _ = PolicyV1._ensure_time_axis(t)
        assert torch.equal(result, t.unsqueeze(1))


# ===========================================================================
# 13. _prepare_episode_starts  (5+ tests)
# ===========================================================================

class TestPrepareEpisodeStarts:
    def test_none_returns_zeros(self):
        result = PolicyV1._prepare_episode_starts(
            None, batch_size=2, seq_len=5, device=torch.device("cpu")
        )
        assert result.shape == (2, 5)
        assert result.dtype == torch.bool
        assert not result.any()

    def test_1d_unsqueezed(self):
        # unsqueeze(1) on shape (3,) gives (3, 1), so batch_size=3, seq_len=1
        ep = torch.tensor([True, False, True])
        result = PolicyV1._prepare_episode_starts(
            ep, batch_size=3, seq_len=1, device=torch.device("cpu")
        )
        assert result.shape == (3, 1)
        assert result[0, 0].item() is True
        assert result[1, 0].item() is False
        assert result[2, 0].item() is True

    def test_correct_shape_passthrough(self):
        ep = torch.zeros(3, 8, dtype=torch.bool)
        ep[0, 2] = True
        result = PolicyV1._prepare_episode_starts(
            ep, batch_size=3, seq_len=8, device=torch.device("cpu")
        )
        assert result.shape == (3, 8)
        assert result[0, 2].item() is True

    def test_wrong_shape_raises(self):
        ep = torch.zeros(4, 10, dtype=torch.bool)
        with pytest.raises(ValueError, match="episode_starts must have shape"):
            PolicyV1._prepare_episode_starts(
                ep, batch_size=2, seq_len=5, device=torch.device("cpu")
            )

    def test_converts_to_bool(self):
        ep = torch.tensor([[1.0, 0.0, 0.0, 1.0, 0.0]])
        result = PolicyV1._prepare_episode_starts(
            ep, batch_size=1, seq_len=5, device=torch.device("cpu")
        )
        assert result.dtype == torch.bool
        assert result[0, 0].item() is True
        assert result[0, 1].item() is False

    def test_int_tensor_converts_to_bool(self):
        ep = torch.tensor([[1, 0, 1]], dtype=torch.int64)
        result = PolicyV1._prepare_episode_starts(
            ep, batch_size=1, seq_len=3, device=torch.device("cpu")
        )
        assert result.dtype == torch.bool
        assert result[0, 0].item() is True
        assert result[0, 2].item() is True


# ===========================================================================
# 14. PolicyState.detach  (3+ tests)
# ===========================================================================

class TestPolicyStateDetach:
    def test_all_tensors_detached(self):
        state = PolicyState(
            actor_lstm_h=torch.randn(1, 2, 24, requires_grad=True),
            actor_lstm_c=torch.randn(1, 2, 24, requires_grad=True),
            actor_gru_h=torch.randn(1, 2, 16, requires_grad=True),
            critic_gru_h=torch.randn(1, 2, 8, requires_grad=True),
        )
        detached = state.detach()
        assert not detached.actor_lstm_h.requires_grad
        assert not detached.actor_lstm_c.requires_grad
        assert not detached.actor_gru_h.requires_grad
        assert not detached.critic_gru_h.requires_grad

    def test_values_preserved(self):
        h = torch.randn(1, 2, 24)
        c = torch.randn(1, 2, 24)
        g = torch.randn(1, 2, 16)
        cg = torch.randn(1, 2, 8)
        state = PolicyState(
            actor_lstm_h=h.clone().requires_grad_(True),
            actor_lstm_c=c.clone().requires_grad_(True),
            actor_gru_h=g.clone().requires_grad_(True),
            critic_gru_h=cg.clone().requires_grad_(True),
        )
        detached = state.detach()
        assert torch.equal(detached.actor_lstm_h, h)
        assert torch.equal(detached.actor_lstm_c, c)
        assert torch.equal(detached.actor_gru_h, g)
        assert torch.equal(detached.critic_gru_h, cg)

    def test_original_unchanged(self):
        state = PolicyState(
            actor_lstm_h=torch.randn(1, 2, 24, requires_grad=True),
            actor_lstm_c=torch.randn(1, 2, 24, requires_grad=True),
            actor_gru_h=torch.randn(1, 2, 16, requires_grad=True),
            critic_gru_h=torch.randn(1, 2, 8, requires_grad=True),
        )
        _ = state.detach()
        assert state.actor_lstm_h.requires_grad
        assert state.actor_lstm_c.requires_grad
        assert state.actor_gru_h.requires_grad
        assert state.critic_gru_h.requires_grad

    def test_detach_returns_policy_state(self):
        state = PolicyState(
            actor_lstm_h=torch.zeros(1, 1, 10),
            actor_lstm_c=torch.zeros(1, 1, 10),
            actor_gru_h=torch.zeros(1, 1, 8),
            critic_gru_h=torch.zeros(1, 1, 4),
        )
        detached = state.detach()
        assert isinstance(detached, PolicyState)


# ===========================================================================
# 15. Gradient flow  (5+ tests)
# ===========================================================================

class TestGradientFlow:
    def test_forward_backward_no_error(self, small_config):
        torch.manual_seed(42)
        model = PolicyV1(small_config)
        m, p, b = _make_inputs(2, 5, small_config)
        out = model(m, p, b)
        loss = out.value.sum()
        loss.backward()
        # Should not raise

    def test_gradients_flow_to_all_parameter_groups(self, small_config):
        torch.manual_seed(42)
        model = PolicyV1(small_config)
        m, p, b = _make_inputs(2, 5, small_config)
        out = model(m, p, b)
        # Use a loss that touches all heads
        loss = (
            out.value.sum()
            + out.entry_operational_logits.sum()
            + out.entry_semantic_logits.sum()
            + out.management_operational_logits.sum()
            + out.management_semantic_logits.sum()
            + out.oracle_fast_logits.sum()
            + out.oracle_mid_logits.sum()
            + out.oracle_slow_logits.sum()
        )
        loss.backward()
        named_groups = [
            "market_norm", "position_norm", "bypass_norm",
            "actor_stem", "actor_lstm", "actor_gru",
            "bypass_projector", "bypass_gate", "position_projector",
            "actor_fusion",
            "entry_operational_head", "entry_semantic_head",
            "management_operational_head", "management_semantic_head",
            "oracle_fast_head", "oracle_mid_head", "oracle_slow_head",
            "critic_stem", "critic_gru", "value_head",
        ]
        for group_name in named_groups:
            module = getattr(model, group_name)
            has_grad = any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in module.parameters()
            )
            assert has_grad, f"No gradient flow to {group_name}"

    def test_gradient_through_value_head(self, small_config):
        torch.manual_seed(42)
        model = PolicyV1(small_config)
        m, p, b = _make_inputs(2, 5, small_config)
        out = model(m, p, b)
        loss = out.value.sum()
        loss.backward()
        last_layer = model.value_head.net[-1]
        assert last_layer.weight.grad is not None
        assert last_layer.weight.grad.abs().sum() > 0

    def test_critic_oracle_feature_extends_value_input_without_oracle_grad(self, small_config):
        torch.manual_seed(42)
        cfg = dataclasses.replace(small_config, critic_uses_oracle_feature=True)
        model = PolicyV1(cfg)
        expected_in = cfg.market_features_dim + cfg.position_features_dim + cfg.bypass_features_dim + ORACLE_FEATURE_DIM
        assert model.critic_stem.net[0].in_features == expected_in

        m, p, b = _make_inputs(2, 5, cfg)
        of = torch.randn(2, 5, cfg.oracle_fast_context_dim)
        om = torch.randn(2, 5, cfg.oracle_mid_context_dim)
        os_ = torch.randn(2, 5, cfg.oracle_slow_context_dim)
        out = model(m, p, b, oracle_context_fast=of, oracle_context_mid=om, oracle_context_slow=os_)

        model.zero_grad(set_to_none=True)
        out.value.sum().backward()

        oracle_grad_sum = 0.0
        for module in (model.oracle_fast_head, model.oracle_mid_head, model.oracle_slow_head):
            for param in module.parameters():
                if param.grad is not None:
                    oracle_grad_sum += float(param.grad.abs().sum().item())
        assert oracle_grad_sum == pytest.approx(0.0)
        assert model.critic_stem.net[0].weight.grad is not None
        assert model.critic_stem.net[0].weight.grad.abs().sum() > 0

    def test_gradient_through_entry_operational_head(self, small_config):
        torch.manual_seed(42)
        model = PolicyV1(small_config)
        m, p, b = _make_inputs(2, 5, small_config)
        out = model(m, p, b)
        loss = out.entry_operational_logits.sum()
        loss.backward()
        last_layer = model.entry_operational_head.net[-1]
        assert last_layer.weight.grad is not None
        assert last_layer.weight.grad.abs().sum() > 0

    def test_no_gradient_through_detached_state(self, small_config):
        torch.manual_seed(42)
        model = PolicyV1(small_config)
        m1, p1, b1 = _make_inputs(2, 3, small_config)
        m2, p2, b2 = _make_inputs(2, 3, small_config)

        out1 = model(m1, p1, b1)
        detached_state = out1.state.detach()
        out2 = model(m2, p2, b2, state=detached_state)

        loss = out2.value.sum()
        model.zero_grad()
        loss.backward()

        # Gradients should still flow through model params but not through
        # the detached state back to the first pass. The detached state
        # tensors should have no grad_fn.
        assert detached_state.actor_lstm_h.grad_fn is None
        assert detached_state.actor_gru_h.grad_fn is None

    def test_gradient_through_oracle_heads(self, small_config):
        for head_attr in ("oracle_fast_head", "oracle_mid_head", "oracle_slow_head"):
            torch.manual_seed(42)
            model = PolicyV1(small_config)
            m, p, b = _make_inputs(2, 5, small_config)
            out = model(m, p, b)
            logits_attr = head_attr.replace("_head", "_logits")
            loss = getattr(out, logits_attr).sum()
            loss.backward()
            last_layer = getattr(model, head_attr).net[-1]
            assert last_layer.weight.grad is not None

    def test_oracle_feature_does_not_backprop_to_oracle_heads(self, small_config):
        torch.manual_seed(42)
        model = PolicyV1(small_config)
        m, p, b = _make_inputs(2, 5, small_config)
        out = model(m, p, b)
        # The feature concatenated into the actor fusion is fully detached, so
        # it has no grad_fn and requires_grad=False. Without this guarantee
        # PPO could indirectly bias the oracle heads through the policy loss.
        assert out.oracle_feature.grad_fn is None
        assert out.oracle_feature.requires_grad is False
        # The oracle logits tensors themselves still carry gradient, so the
        # supervised oracle loss is the only signal reaching the oracle heads.
        assert out.oracle_fast_logits.requires_grad is True
        assert out.oracle_mid_logits.requires_grad is True
        assert out.oracle_slow_logits.requires_grad is True

    def test_oracle_feature_scale_zeros_the_feature(self, small_config):
        torch.manual_seed(42)
        model = PolicyV1(small_config).eval()
        m, p, b = _make_inputs(2, 5, small_config)
        model.oracle_feature_scale.fill_(0.0)
        with torch.no_grad():
            out = model(m, p, b)
        assert torch.all(out.oracle_feature == 0.0)
        assert torch.all(out.oracle_entry_bias == 0.0)
        model.oracle_feature_scale.fill_(1.0)
        with torch.no_grad():
            out_on = model(m, p, b)
        assert torch.any(out_on.oracle_feature != 0.0)

    def test_oracle_feature_scale_changes_actor_logits(self, small_config):
        torch.manual_seed(42)
        model = PolicyV1(small_config).eval()
        m, p, b = _make_inputs(2, 5, small_config)
        of = torch.randn(2, 5, small_config.oracle_fast_context_dim)
        om = torch.randn(2, 5, small_config.oracle_mid_context_dim)
        os_ = torch.randn(2, 5, small_config.oracle_slow_context_dim)
        with torch.no_grad():
            model.oracle_actor_adapter.net[-1].weight.fill_(0.05)
            model.oracle_actor_adapter.net[-1].bias.fill_(0.25)
        with torch.no_grad():
            model.oracle_feature_scale.fill_(0.0)
            out_off = model(m, p, b, oracle_context_fast=of, oracle_context_mid=om, oracle_context_slow=os_)
            model.oracle_feature_scale.fill_(1.0)
            out_on = model(m, p, b, oracle_context_fast=of, oracle_context_mid=om, oracle_context_slow=os_)
        assert not torch.allclose(out_off.entry_operational_logits, out_on.entry_operational_logits)
        assert not torch.allclose(out_off.entry_operational_logits_raw, out_on.entry_operational_logits_raw)
        assert not torch.allclose(out_off.oracle_entry_bias, out_on.oracle_entry_bias)

    def test_oracle_entry_residual_disabled_is_zero(self, small_config):
        model = PolicyV1(small_config).eval()
        oracle_feature = torch.randn(2, 3, ORACLE_FEATURE_DIM)
        reference = torch.randn(2, 3, small_config.actor_fusion_dim)
        mask = torch.ones(2, 3, ENTRY_OPERATIONAL_DIM, dtype=torch.bool)
        with torch.no_grad():
            residual = model._build_oracle_entry_residual(oracle_feature, mask, reference=reference)
        assert residual.shape == (2, 3, ENTRY_OPERATIONAL_DIM)
        assert torch.all(residual == 0.0)

    def test_oracle_entry_residual_enabled_is_bounded_and_masked(self, small_config):
        cfg = dataclasses.replace(
            small_config,
            oracle_entry_residual_enabled=True,
            oracle_entry_residual_hidden_dim=16,
            oracle_entry_residual_cap=0.12,
        )
        model = PolicyV1(cfg).eval()
        with torch.no_grad():
            model.oracle_entry_residual_adapter.net[-1].weight.fill_(2.0)
            model.oracle_entry_residual_adapter.net[-1].bias.fill_(2.0)
        oracle_feature = torch.ones(2, 3, ORACLE_FEATURE_DIM)
        reference = torch.randn(2, 3, cfg.actor_fusion_dim)
        mask = torch.tensor([[[False, True, True]], [[True, True, False]]], dtype=torch.bool).expand(2, 3, -1)
        with torch.no_grad():
            residual = model._build_oracle_entry_residual(oracle_feature, mask, reference=reference)
        assert residual.shape == (2, 3, ENTRY_OPERATIONAL_DIM)
        assert float(residual.abs().max()) <= 0.120001
        assert torch.all(residual[0, :, 0] == 0.0)
        assert torch.all(residual[1, :, 2] == 0.0)

    def test_oracle_entry_bias_boosts_aligned_enabled_side(self, small_config):
        cfg = dataclasses.replace(small_config, oracle_prior_strength=2.0)
        model = PolicyV1(cfg).eval()
        long_probs = torch.tensor([[[0.05, 0.90]]])
        adapter_logits = torch.zeros(1, 1, 2)
        mask = torch.tensor([[[False, True, True]]])
        with torch.no_grad():
            bias = model._build_oracle_entry_bias(
                torch.zeros(1, 1, ORACLE_FEATURE_DIM),
                torch.zeros(1, 1, cfg.actor_gru_hidden_dim + cfg.bypass_hidden_dim),
                long_probs,
                long_probs,
                long_probs,
                adapter_logits,
                mask,
            )
        assert bias[0, 0, 2] > 0.0
        assert bias[0, 0, 1] < 0.0
        assert bias[0, 0, 0] == 0.0

    def test_oracle_entry_bias_vetoes_conflicting_enabled_side(self, small_config):
        cfg = dataclasses.replace(small_config, oracle_prior_strength=2.0)
        model = PolicyV1(cfg).eval()
        short_probs = torch.tensor([[[0.90, 0.05]]])
        adapter_logits = torch.zeros(1, 1, 2)
        mask = torch.tensor([[[False, True, True]]])
        with torch.no_grad():
            bias = model._build_oracle_entry_bias(
                torch.zeros(1, 1, ORACLE_FEATURE_DIM),
                torch.zeros(1, 1, cfg.actor_gru_hidden_dim + cfg.bypass_hidden_dim),
                short_probs,
                short_probs,
                short_probs,
                adapter_logits,
                mask,
            )
        assert bias[0, 0, 2] < 0.0
        assert bias[0, 0, 1] > 0.0
        assert bias[0, 0, 0] == 0.0

    def test_oracle_gradient_does_not_reach_backbone(self, small_config):
        """Oracle v3: dedicated encoders must not leak gradient to the shared
        actor/critic backbone. Only the oracle_*_head params should receive
        gradient when backpropagating through oracle logits."""
        torch.manual_seed(42)
        model = PolicyV1(small_config)
        m, p, b = _make_inputs(2, 5, small_config)
        of = torch.randn(2, 5, small_config.oracle_fast_context_dim)
        om = torch.randn(2, 5, small_config.oracle_mid_context_dim)
        os_ = torch.randn(2, 5, small_config.oracle_slow_context_dim)
        out = model(m, p, b, oracle_context_fast=of, oracle_context_mid=om, oracle_context_slow=os_)
        loss = (
            out.oracle_fast_logits.sum()
            + out.oracle_mid_logits.sum()
            + out.oracle_slow_logits.sum()
        )
        model.zero_grad()
        loss.backward()
        backbone_modules = [
            "actor_stem", "actor_lstm", "actor_gru",
            "bypass_projector", "bypass_gate", "position_projector",
            "actor_fusion",
            "critic_stem", "critic_gru", "value_head",
        ]
        for module_name in backbone_modules:
            module = getattr(model, module_name)
            for param in module.parameters():
                if param.grad is not None:
                    assert param.grad.abs().sum().item() < 1e-9, (
                        f"Gradient leaked from oracle loss to {module_name}"
                    )

    def test_oracle_encoders_take_context_inputs(self, small_config):
        """Oracle encoder output should change when the context changes,
        proving the encoder is actually reading its input."""
        torch.manual_seed(42)
        model = PolicyV1(small_config).eval()
        m, p, b = _make_inputs(2, 5, small_config)
        of1 = torch.zeros(2, 5, small_config.oracle_fast_context_dim)
        of2 = torch.randn(2, 5, small_config.oracle_fast_context_dim)
        om = torch.zeros(2, 5, small_config.oracle_mid_context_dim)
        os_ = torch.zeros(2, 5, small_config.oracle_slow_context_dim)
        with torch.no_grad():
            out1 = model(m, p, b, oracle_context_fast=of1, oracle_context_mid=om, oracle_context_slow=os_)
            out2 = model(m, p, b, oracle_context_fast=of2, oracle_context_mid=om, oracle_context_slow=os_)
        assert not torch.allclose(out1.oracle_fast_logits, out2.oracle_fast_logits)
        # Mid and slow got same input → same output.
        assert torch.allclose(out1.oracle_mid_logits, out2.oracle_mid_logits)
        assert torch.allclose(out1.oracle_slow_logits, out2.oracle_slow_logits)


# ===========================================================================
# 16. Determinism  (3+ tests)
# ===========================================================================

class TestDeterminism:
    def test_same_seed_same_output(self, small_config):
        torch.manual_seed(42)
        model1 = PolicyV1(small_config).eval()
        torch.manual_seed(42)
        model2 = PolicyV1(small_config).eval()

        torch.manual_seed(99)
        m, p, b = _make_inputs(2, 5, small_config)

        with torch.no_grad():
            out1 = model1(m, p, b)
            out2 = model2(m, p, b)

        assert torch.allclose(out1.value, out2.value, atol=1e-6)
        assert torch.allclose(out1.entry_operational_logits,
                              out2.entry_operational_logits, atol=1e-6)

    def test_eval_mode_deterministic(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out1 = policy(m, p, b)
            out2 = policy(m, p, b)
        assert torch.allclose(out1.value, out2.value, atol=1e-6)
        assert torch.allclose(out1.entry_operational_logits,
                              out2.entry_operational_logits, atol=1e-6)

    def test_different_seeds_different_outputs(self, small_config):
        torch.manual_seed(42)
        model1 = PolicyV1(small_config).eval()
        torch.manual_seed(123)
        model2 = PolicyV1(small_config).eval()

        torch.manual_seed(99)
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out1 = model1(m, p, b)
            out2 = model2(m, p, b)
        assert not torch.allclose(out1.value, out2.value, atol=1e-6)

    def test_deterministic_sample_reproducible(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
            a1, lp1, e1 = policy.sample_actions(out, deterministic=True)
            a2, lp2, e2 = policy.sample_actions(out, deterministic=True)
        for key in a1:
            assert torch.equal(a1[key], a2[key])
            assert torch.allclose(lp1[key], lp2[key])
            assert torch.allclose(e1[key], e2[key])


# ===========================================================================
# Additional edge-case and integration tests
# ===========================================================================

class TestMaybeSqueezeTime:
    def test_squeeze_true(self):
        t = torch.randn(4, 1, 16)
        result = PolicyV1._maybe_squeeze_time(t, True)
        assert result.shape == (4, 16)

    def test_squeeze_false(self):
        t = torch.randn(4, 5, 16)
        result = PolicyV1._maybe_squeeze_time(t, False)
        assert result.shape == (4, 5, 16)

    def test_squeeze_preserves_values(self):
        t = torch.tensor([[[1.0, 2.0, 3.0]]])
        result = PolicyV1._maybe_squeeze_time(t, True)
        assert torch.equal(result, torch.tensor([[1.0, 2.0, 3.0]]))


class TestModuleConstants:
    def test_entry_operational_dim(self):
        assert ENTRY_OPERATIONAL_DIM == 3

    def test_management_operational_dim(self):
        assert MANAGEMENT_OPERATIONAL_DIM == 3

    def test_entry_semantic_dim(self):
        assert ENTRY_SEMANTIC_DIM == 7

    def test_management_semantic_dim(self):
        assert MANAGEMENT_SEMANTIC_DIM == 7

    def test_oracle_dim(self):
        assert ORACLE_DIM == 2

    def test_oracle_horizon_names(self):
        assert ORACLE_HORIZON_NAMES == ("fast", "mid", "slow")
        assert ORACLE_NUM_HORIZONS == 3

    def test_oracle_feature_dim(self):
        # 3 horizons x [signed score, confidence, entropy] = 9
        assert ORACLE_FEATURE_DIM == 9

    def test_invalid_logit(self):
        assert INVALID_LOGIT == -1e9

    def test_half_invalid_logit(self):
        assert HALF_INVALID_LOGIT == -1e4


class TestApplyMaskDtype:
    """Test _apply_mask with different floating dtypes."""

    def test_fp32_uses_invalid_logit(self, policy):
        logits = torch.randn(1, 1, 3, dtype=torch.float32)
        mask = torch.tensor([[[True, False, True]]])
        result = policy._apply_mask(logits, mask, fallback_index=0)
        assert result[0, 0, 1].item() == pytest.approx(INVALID_LOGIT)

    def test_fp16_uses_half_invalid_logit(self, policy):
        logits = torch.randn(1, 1, 3, dtype=torch.float16)
        mask = torch.tensor([[[True, False, True]]])
        result = policy._apply_mask(logits, mask, fallback_index=0)
        assert result[0, 0, 1].item() == pytest.approx(HALF_INVALID_LOGIT, abs=1.0)

    def test_bf16_uses_half_invalid_logit(self, policy):
        logits = torch.randn(1, 1, 3, dtype=torch.bfloat16)
        mask = torch.tensor([[[True, False, True]]])
        result = policy._apply_mask(logits, mask, fallback_index=0)
        assert result[0, 0, 1].item() == pytest.approx(HALF_INVALID_LOGIT, abs=128.0)


class TestForwardIntegration:
    """End-to-end integration tests combining multiple features."""

    def test_full_pipeline_3d_with_masks_and_episode_starts(self, policy, small_config):
        batch, time = 2, 8
        m, p, b = _make_inputs(batch, time, small_config)
        ep = torch.zeros(batch, time, dtype=torch.bool)
        ep[:, 4] = True
        masks = {
            "entry_operational": torch.ones(batch, time, 3, dtype=torch.bool),
            "entry_semantic": torch.ones(batch, time, 7, dtype=torch.bool),
            "management_operational": torch.ones(batch, time, 3, dtype=torch.bool),
            "management_semantic": torch.ones(batch, time, 7, dtype=torch.bool),
        }
        masks["entry_operational"][:, :, 0] = False
        with torch.no_grad():
            out = policy(m, p, b, episode_starts=ep, action_masks=masks)
            actions, log_probs, entropies = policy.sample_actions(out, deterministic=True)
        assert actions["entry_operational"].shape == (batch, time)
        assert torch.all(actions["entry_operational"] != 0)

    def test_sequential_steps_state_chaining(self, policy, small_config):
        """Simulate a rollout: step-by-step with state chaining."""
        batch = 2
        state = policy.initial_state(batch)
        with torch.no_grad():
            for step in range(5):
                m, p, b = _make_inputs(batch, 1, small_config, with_time=False)
                out = policy(m, p, b, state=state)
                state = out.state
        # After 5 steps, state should be non-zero
        assert not torch.allclose(state.actor_lstm_h, torch.zeros_like(state.actor_lstm_h))

    def test_full_pipeline_2d_with_state(self, policy, small_config):
        batch = 4
        state = policy.initial_state(batch)
        m, p, b = _make_inputs(batch, 1, small_config, with_time=False)
        with torch.no_grad():
            out = policy(m, p, b, state=state)
        assert out.value.shape == (batch, 1)
        assert out.entry_operational_logits.shape == (batch, 3)

    def test_long_sequence(self, policy, small_config):
        """Test with a longer sequence to exercise recurrent processing."""
        batch, time = 1, 50
        m, p, b = _make_inputs(batch, time, small_config)
        with torch.no_grad():
            out = policy(m, p, b)
        assert out.value.shape == (batch, time, 1)
        assert out.entry_operational_logits.shape == (batch, time, 3)

    def test_multiple_episode_boundaries(self, policy, small_config):
        batch, time = 2, 20
        m, p, b = _make_inputs(batch, time, small_config)
        ep = torch.zeros(batch, time, dtype=torch.bool)
        ep[:, 5] = True
        ep[:, 10] = True
        ep[:, 15] = True
        with torch.no_grad():
            out = policy(m, p, b, episode_starts=ep)
        assert out.value.shape == (batch, time, 1)

    def test_mask_only_some_heads(self, policy, small_config):
        """Only mask entry_operational, leave others unmasked."""
        m, p, b = _make_inputs(2, 5, small_config)
        masks = {"entry_operational": torch.zeros(2, 5, 3, dtype=torch.bool)}
        with torch.no_grad():
            out = policy(m, p, b, action_masks=masks)
        # entry_operational should have fallback
        assert torch.all(out.entry_operational_logits[:, :, 1] == 0.0)
        # other logits should be normal (no INVALID_LOGIT everywhere)
        assert not torch.all(out.entry_semantic_logits == INVALID_LOGIT)

    def test_evaluate_after_masked_sample(self, policy, small_config):
        m, p, b = _make_inputs(2, 5, small_config)
        mask = torch.ones(2, 5, 3, dtype=torch.bool)
        mask[:, :, 2] = False
        masks = {"entry_operational": mask}
        with torch.no_grad():
            out = policy(m, p, b, action_masks=masks)
            actions, sample_lp, _ = policy.sample_actions(out, deterministic=True)
            eval_lp, eval_ent = policy.evaluate_actions(out, actions)
        assert torch.allclose(sample_lp["entry_operational"],
                              eval_lp["entry_operational"], atol=1e-6)


class TestConfigDefaultDims:
    """Verify config default dim values match module constants."""

    def test_default_entry_operational_dim(self):
        cfg = PolicyV1Config(market_features_dim=10, position_features_dim=5)
        assert cfg.entry_operational_dim == ENTRY_OPERATIONAL_DIM

    def test_default_management_operational_dim(self):
        cfg = PolicyV1Config(market_features_dim=10, position_features_dim=5)
        assert cfg.management_operational_dim == MANAGEMENT_OPERATIONAL_DIM

    def test_default_entry_semantic_dim(self):
        cfg = PolicyV1Config(market_features_dim=10, position_features_dim=5)
        assert cfg.entry_semantic_dim == ENTRY_SEMANTIC_DIM

    def test_default_management_semantic_dim(self):
        cfg = PolicyV1Config(market_features_dim=10, position_features_dim=5)
        assert cfg.management_semantic_dim == MANAGEMENT_SEMANTIC_DIM

    def test_default_oracle_dim(self):
        cfg = PolicyV1Config(market_features_dim=10, position_features_dim=5)
        assert cfg.oracle_dim == ORACLE_DIM


class TestRun20OracleDisagreeVeto:
    """Run20 M1: oracle disagree veto applied as effective entry mask."""

    def _veto_config(self, **kwargs) -> PolicyV1Config:
        return PolicyV1Config(
            market_features_dim=16,
            position_features_dim=8,
            bypass_features_dim=4,
            actor_stem_dim=32,
            actor_lstm_hidden_dim=24,
            actor_gru_hidden_dim=16,
            actor_fusion_dim=24,
            critic_stem_dim=16,
            critic_gru_hidden_dim=8,
            bypass_hidden_dim=8,
            position_hidden_dim=8,
            head_hidden_dim=16,
            dropout=0.0,
            **kwargs,
        )

    def test_default_veto_disabled(self):
        cfg = PolicyV1Config(market_features_dim=10, position_features_dim=5)
        assert cfg.oracle_disagree_veto_enabled is False
        assert cfg.oracle_disagree_veto_threshold == 0.05
        assert cfg.oracle_short_confirmation_required is False
        assert cfg.oracle_short_confirmation_max_score == -0.05
        assert cfg.oracle_short_confirmation_min_prob == 0.0
        assert cfg.oracle_long_confirmation_required is False
        assert cfg.oracle_long_confirmation_min_score == 0.05
        assert cfg.oracle_long_confirmation_min_prob == 0.0

    def test_veto_disabled_passes_through_base_mask(self):
        torch.manual_seed(7)
        cfg = self._veto_config(oracle_disagree_veto_enabled=False)
        policy = PolicyV1(cfg).eval()
        market, position, bypass = _make_inputs(2, 1, cfg)
        base_mask = torch.tensor([[[True, True, True]], [[True, True, True]]])
        with torch.no_grad():
            out = policy(market, position, bypass, action_masks={"entry_operational": base_mask})
        # All veto flags should be False; effective mask equals base.
        assert not bool(out.oracle_disagree_veto_short.any())
        assert not bool(out.oracle_disagree_veto_long.any())

    def test_veto_blocks_long_when_score_strongly_negative(self):
        torch.manual_seed(11)
        cfg = self._veto_config(
            oracle_disagree_veto_enabled=True,
            oracle_disagree_veto_threshold=0.05,
        )
        policy = PolicyV1(cfg).eval()

        # Build a controlled signal by directly invoking the helper.
        # Per-horizon probs that strongly favour short -> score very negative.
        fast = torch.tensor([[[0.95, 0.03]]])
        mid = torch.tensor([[[0.94, 0.03]]])
        slow = torch.tensor([[[0.96, 0.02]]])
        score, *_ = policy._compute_oracle_directional_signal(fast, mid, slow)
        veto_short, veto_long = policy._compute_oracle_veto_flags(score)
        assert bool(veto_long.all())
        assert not bool(veto_short.any())

    def test_veto_blocks_short_when_score_strongly_positive(self):
        cfg = self._veto_config(
            oracle_disagree_veto_enabled=True,
            oracle_disagree_veto_threshold=0.05,
        )
        policy = PolicyV1(cfg).eval()

        fast = torch.tensor([[[0.02, 0.95]]])
        mid = torch.tensor([[[0.03, 0.93]]])
        slow = torch.tensor([[[0.01, 0.97]]])
        score, *_ = policy._compute_oracle_directional_signal(fast, mid, slow)
        veto_short, veto_long = policy._compute_oracle_veto_flags(score)
        assert bool(veto_short.all())
        assert not bool(veto_long.any())

    def test_veto_neutral_does_not_block(self):
        cfg = self._veto_config(
            oracle_disagree_veto_enabled=True,
            oracle_disagree_veto_threshold=0.05,
        )
        policy = PolicyV1(cfg).eval()

        fast = torch.tensor([[[0.33, 0.33]]])
        mid = torch.tensor([[[0.34, 0.33]]])
        slow = torch.tensor([[[0.33, 0.33]]])
        score, *_ = policy._compute_oracle_directional_signal(fast, mid, slow)
        veto_short, veto_long = policy._compute_oracle_veto_flags(score)
        assert not bool(veto_short.any())
        assert not bool(veto_long.any())

    def test_effective_mask_drops_long_column_when_vetoed(self):
        cfg = self._veto_config(
            oracle_disagree_veto_enabled=True,
            oracle_disagree_veto_threshold=0.05,
        )
        policy = PolicyV1(cfg).eval()
        base = torch.tensor([[[True, True, True]]])
        veto_short = torch.tensor([[False]])
        veto_long = torch.tensor([[True]])
        reference = torch.zeros(1, 1, cfg.actor_fusion_dim)
        eff = policy._build_effective_entry_mask(base, veto_short, veto_long, reference=reference)
        # buy column (idx 2) must be False; short (idx 0) and hold (idx 1) stay True.
        assert eff[..., 0].all()
        assert eff[..., 1].all()
        assert not eff[..., 2].any()


class TestRun21AsymmetricVeto:
    """Run21 M1: per-side veto thresholds. ``threshold_short`` defaults to
    0.0 to also block short on neutral-leaning-positive scores while
    ``threshold_long`` keeps the Run20 0.05 cutoff."""

    def _veto_config(self, **kwargs) -> PolicyV1Config:
        return PolicyV1Config(
            market_features_dim=16,
            position_features_dim=8,
            bypass_features_dim=4,
            actor_stem_dim=32,
            actor_lstm_hidden_dim=24,
            actor_gru_hidden_dim=16,
            actor_fusion_dim=24,
            critic_stem_dim=16,
            critic_gru_hidden_dim=8,
            bypass_hidden_dim=8,
            position_hidden_dim=8,
            head_hidden_dim=16,
            dropout=0.0,
            **kwargs,
        )

    def test_default_per_side_thresholds_use_legacy_fallback(self):
        cfg = PolicyV1Config(market_features_dim=10, position_features_dim=5)
        # Sentinel -1.0 means "fall back to symmetric ``oracle_disagree_veto_threshold``".
        assert cfg.oracle_disagree_veto_threshold_short == -1.0
        assert cfg.oracle_disagree_veto_threshold_long == -1.0

    def test_run21_short_threshold_zero_blocks_neutral_leaning_long(self):
        cfg = self._veto_config(
            oracle_disagree_veto_enabled=True,
            oracle_disagree_veto_threshold=0.05,
            oracle_disagree_veto_threshold_short=0.0,
            oracle_disagree_veto_threshold_long=0.05,
        )
        policy = PolicyV1(cfg).eval()

        # Score = +0.02 -> classified as neutral by 0.05 binning, but the
        # Run21 short threshold (0.0) should still block short.
        score = torch.tensor([[0.02]])
        veto_short, veto_long = policy._compute_oracle_veto_flags(score)
        assert bool(veto_short.all())
        assert not bool(veto_long.any())

    def test_run21_long_threshold_005_unchanged_for_long_side(self):
        cfg = self._veto_config(
            oracle_disagree_veto_enabled=True,
            oracle_disagree_veto_threshold=0.05,
            oracle_disagree_veto_threshold_short=0.0,
            oracle_disagree_veto_threshold_long=0.05,
        )
        policy = PolicyV1(cfg).eval()

        # Score = -0.03 -> neutral by 0.05 binning. Long threshold 0.05 means
        # long stays allowed (score > -0.05). Short blocked because >= 0 is
        # the threshold but -0.03 < 0 -> short stays allowed.
        score = torch.tensor([[-0.03]])
        veto_short, veto_long = policy._compute_oracle_veto_flags(score)
        assert not bool(veto_short.any())
        assert not bool(veto_long.any())

    def test_run21_short_threshold_zero_allows_negative_scores(self):
        cfg = self._veto_config(
            oracle_disagree_veto_enabled=True,
            oracle_disagree_veto_threshold=0.05,
            oracle_disagree_veto_threshold_short=0.0,
            oracle_disagree_veto_threshold_long=0.05,
        )
        policy = PolicyV1(cfg).eval()

        # Score strongly negative -> only long is blocked. Short stays open.
        score = torch.tensor([[-0.30]])
        veto_short, veto_long = policy._compute_oracle_veto_flags(score)
        assert not bool(veto_short.any())
        assert bool(veto_long.all())

    def test_run21_short_threshold_zero_blocks_zero_score(self):
        cfg = self._veto_config(
            oracle_disagree_veto_enabled=True,
            oracle_disagree_veto_threshold=0.05,
            oracle_disagree_veto_threshold_short=0.0,
            oracle_disagree_veto_threshold_long=0.05,
        )
        policy = PolicyV1(cfg).eval()

        # Boundary: exactly 0.0 -> short blocked because >= 0.0 is the rule.
        score = torch.tensor([[0.0]])
        veto_short, veto_long = policy._compute_oracle_veto_flags(score)
        assert bool(veto_short.all())
        assert not bool(veto_long.any())

    def test_run21_legacy_fallback_when_per_side_unset(self):
        cfg = self._veto_config(
            oracle_disagree_veto_enabled=True,
            oracle_disagree_veto_threshold=0.05,
            oracle_disagree_veto_threshold_short=-1.0,
            oracle_disagree_veto_threshold_long=-1.0,
        )
        policy = PolicyV1(cfg).eval()

        # Symmetric 0.05 fallback -> 0.02 is neutral -> nothing blocked.
        score = torch.tensor([[0.02]])
        veto_short, veto_long = policy._compute_oracle_veto_flags(score)
        assert not bool(veto_short.any())
        assert not bool(veto_long.any())

    def test_run27_short_threshold_minus_001_is_real_threshold_not_fallback(self):
        cfg = self._veto_config(
            oracle_disagree_veto_enabled=True,
            oracle_disagree_veto_threshold=0.05,
            oracle_disagree_veto_threshold_short=-0.01,
            oracle_disagree_veto_threshold_long=0.05,
        )
        policy = PolicyV1(cfg).eval()

        # Run27 blocks the weak short bucket just below zero. This must not
        # fall back to the legacy 0.05 threshold.
        score = torch.tensor([[-0.005]])
        veto_short, veto_long = policy._compute_oracle_veto_flags(score)
        assert bool(veto_short.all())
        assert not bool(veto_long.any())


class TestRun57OracleEdgeConfirmation:
    """Run57: Run56 proved the edge oracle signal is useful by trade outcome,
    but the policy kept trading short/no_edge. Short now needs confirmed
    short_edge; long only keeps the ordinary disagree veto.
    """

    def _run57_config(self, **kwargs) -> PolicyV1Config:
        base = {
            "market_features_dim": 16,
            "position_features_dim": 8,
            "bypass_features_dim": 4,
            "actor_stem_dim": 32,
            "actor_lstm_hidden_dim": 24,
            "actor_gru_hidden_dim": 16,
            "actor_fusion_dim": 24,
            "critic_stem_dim": 16,
            "critic_gru_hidden_dim": 8,
            "bypass_hidden_dim": 8,
            "position_hidden_dim": 8,
            "head_hidden_dim": 16,
            "dropout": 0.0,
            "oracle_disagree_veto_enabled": True,
            "oracle_disagree_veto_threshold": 0.05,
            "oracle_disagree_veto_threshold_short": 0.05,
            "oracle_disagree_veto_threshold_long": 0.05,
            "oracle_short_confirmation_required": True,
            "oracle_short_confirmation_max_score": -0.05,
            "oracle_long_confirmation_required": False,
            "oracle_long_confirmation_min_score": 0.05,
        }
        return PolicyV1Config(**{**base, **kwargs})

    def test_short_requires_confirmed_short_edge(self):
        policy = PolicyV1(self._run57_config()).eval()
        score = torch.tensor([[-0.049]])
        veto_short, veto_long = policy._compute_oracle_veto_flags(score)

        assert bool(veto_short.all())
        assert not bool(veto_long.any())

    def test_short_allowed_when_score_reaches_short_edge_bucket(self):
        policy = PolicyV1(self._run57_config()).eval()
        score = torch.tensor([[-0.051]])
        veto_short, veto_long = policy._compute_oracle_veto_flags(score)

        assert not bool(veto_short.any())
        assert bool(veto_long.all())

    def test_short_blocks_long_edge_even_without_confirmation_rule(self):
        policy = PolicyV1(self._run57_config()).eval()
        score = torch.tensor([[0.05]])
        veto_short, veto_long = policy._compute_oracle_veto_flags(score)

        assert bool(veto_short.all())
        assert not bool(veto_long.any())

    def test_long_disagree_veto_blocks_confirmed_short_edge(self):
        policy = PolicyV1(self._run57_config()).eval()
        score = torch.tensor([[-0.05]])
        veto_short, veto_long = policy._compute_oracle_veto_flags(score)

        assert not bool(veto_short.any())
        assert bool(veto_long.all())

    def test_long_confirmation_can_be_enabled_separately(self):
        policy = PolicyV1(
            self._run57_config(
                oracle_short_confirmation_required=False,
                oracle_long_confirmation_required=True,
                oracle_long_confirmation_min_score=0.05,
            )
        ).eval()
        score = torch.tensor([[0.049]])
        veto_short, veto_long = policy._compute_oracle_veto_flags(score)

        assert not bool(veto_short.any())
        assert bool(veto_long.all())


class TestRun58OracleNegativeLongNeutralGate:
    """Run58: long/neutral with negative oracle score was a material bleed in
    Run57, so trainer defaults enable long confirmation at the zero boundary.
    """

    def _run58_config(self, **kwargs) -> PolicyV1Config:
        base = {
            "market_features_dim": 16,
            "position_features_dim": 8,
            "bypass_features_dim": 4,
            "actor_stem_dim": 32,
            "actor_lstm_hidden_dim": 24,
            "actor_gru_hidden_dim": 16,
            "actor_fusion_dim": 24,
            "critic_stem_dim": 16,
            "critic_gru_hidden_dim": 8,
            "bypass_hidden_dim": 8,
            "position_hidden_dim": 8,
            "head_hidden_dim": 16,
            "dropout": 0.0,
            "oracle_disagree_veto_enabled": True,
            "oracle_disagree_veto_threshold": 0.05,
            "oracle_disagree_veto_threshold_short": 0.05,
            "oracle_disagree_veto_threshold_long": 0.05,
            "oracle_short_confirmation_required": True,
            "oracle_short_confirmation_max_score": -0.05,
            "oracle_long_confirmation_required": True,
            "oracle_long_confirmation_min_score": 0.00,
        }
        return PolicyV1Config(**{**base, **kwargs})

    def test_long_blocks_negative_neutral_score(self):
        policy = PolicyV1(self._run58_config()).eval()
        score = torch.tensor([[-0.001]])
        veto_short, veto_long = policy._compute_oracle_veto_flags(score)

        assert bool(veto_short.all())
        assert bool(veto_long.all())

    def test_long_allows_non_negative_neutral_score(self):
        policy = PolicyV1(self._run58_config()).eval()
        score = torch.tensor([[0.0]])
        veto_short, veto_long = policy._compute_oracle_veto_flags(score)

        assert bool(veto_short.all())
        assert not bool(veto_long.any())

    def test_clear_long_edge_still_blocks_short(self):
        policy = PolicyV1(self._run58_config()).eval()
        score = torch.tensor([[0.05]])
        veto_short, veto_long = policy._compute_oracle_veto_flags(score)

        assert bool(veto_short.all())
        assert not bool(veto_long.any())


class TestRun63OracleAndOutcomeGates:
    def _config(self, **kwargs) -> PolicyV1Config:
        base = {
            "market_features_dim": 16,
            "position_features_dim": 8,
            "bypass_features_dim": 4,
            "actor_stem_dim": 32,
            "actor_lstm_hidden_dim": 24,
            "actor_gru_hidden_dim": 16,
            "actor_fusion_dim": 24,
            "critic_stem_dim": 16,
            "critic_gru_hidden_dim": 8,
            "bypass_hidden_dim": 8,
            "position_hidden_dim": 8,
            "head_hidden_dim": 16,
            "dropout": 0.0,
            "oracle_disagree_veto_enabled": True,
            "oracle_disagree_veto_threshold_short": 0.05,
            "oracle_disagree_veto_threshold_long": 0.05,
            "oracle_short_confirmation_required": True,
            "oracle_short_confirmation_max_score": -0.05,
            "oracle_short_confirmation_min_prob": 0.55,
            "oracle_long_confirmation_required": True,
            "oracle_long_confirmation_min_score": 0.03,
        }
        return PolicyV1Config(**{**base, **kwargs})

    def test_short_confirmation_requires_absolute_short_probability(self):
        policy = PolicyV1(self._config()).eval()
        score = torch.tensor([[-0.08]])
        short_prob = torch.tensor([[0.49]])
        long_prob = torch.tensor([[0.41]])

        veto_short, veto_long = policy._compute_oracle_veto_flags(
            score,
            short_prob=short_prob,
            long_prob=long_prob,
        )

        assert bool(veto_short.all())
        assert bool(veto_long.all())

    def test_short_confirmation_allows_strong_short_probability(self):
        policy = PolicyV1(self._config()).eval()
        score = torch.tensor([[-0.08]])
        short_prob = torch.tensor([[0.60]])
        long_prob = torch.tensor([[0.32]])

        veto_short, veto_long = policy._compute_oracle_veto_flags(
            score,
            short_prob=short_prob,
            long_prob=long_prob,
        )

        assert not bool(veto_short.any())
        assert bool(veto_long.all())

    def test_entry_outcome_veto_uses_side_specific_thresholds(self):
        policy = PolicyV1(
            self._config(
                entry_outcome_enabled=True,
                entry_outcome_veto_enabled=True,
                entry_outcome_veto_bad_prob=0.62,
                entry_outcome_veto_good_prob=0.25,
                entry_outcome_veto_bad_prob_short=0.56,
                entry_outcome_veto_good_prob_short=0.34,
            )
        ).eval()
        policy.entry_outcome_feature_scale.fill_(1.0)
        long_logits = torch.log(torch.tensor([[[0.57, 0.10, 0.33]]], dtype=torch.float32))
        short_logits = torch.log(torch.tensor([[[0.57, 0.10, 0.33]]], dtype=torch.float32))

        _, _, veto_long, veto_short = policy._compute_entry_outcome_signal(long_logits, short_logits)

        assert not bool(veto_long.any())
        assert bool(veto_short.all())


class TestRun24LongThresholdTightened:
    """Run24 M1: long threshold tightens from 0.05 to 0.02 to cut the
    (-0.05, -0.02] long score bucket which Run23 showed at PF 0.78."""

    def _run24_config(self, **kwargs) -> PolicyV1Config:
        return PolicyV1Config(
            market_features_dim=16,
            position_features_dim=8,
            bypass_features_dim=4,
            actor_stem_dim=32,
            actor_lstm_hidden_dim=24,
            actor_gru_hidden_dim=16,
            actor_fusion_dim=24,
            critic_stem_dim=16,
            critic_gru_hidden_dim=8,
            bypass_hidden_dim=8,
            position_hidden_dim=8,
            head_hidden_dim=16,
            dropout=0.0,
            oracle_disagree_veto_enabled=True,
            oracle_disagree_veto_threshold=0.05,
            oracle_disagree_veto_threshold_short=0.0,
            oracle_disagree_veto_threshold_long=0.02,
            **kwargs,
        )

    def test_run24_blocks_long_at_minus_002(self):
        # score = -0.02 is the cutoff: should still block long because the
        # condition is score <= -threshold, with threshold = 0.02.
        policy = PolicyV1(self._run24_config()).eval()
        score = torch.tensor([[-0.02]])
        veto_short, veto_long = policy._compute_oracle_veto_flags(score)
        assert bool(veto_long.all())
        assert not bool(veto_short.any())

    def test_run24_allows_long_above_minus_002(self):
        policy = PolicyV1(self._run24_config()).eval()
        score = torch.tensor([[-0.015]])
        veto_short, veto_long = policy._compute_oracle_veto_flags(score)
        # Long not blocked because -0.015 > -0.02. Short still blocked
        # because score >= 0.0 is false; -0.015 < 0 so short stays open too.
        assert not bool(veto_long.any())
        assert not bool(veto_short.any())

    def test_run24_blocks_long_in_old_run23_safe_zone(self):
        # Score -0.04 used to be allowed in Run21-23 (threshold 0.05) but
        # should now be blocked in Run24 (threshold 0.02).
        policy = PolicyV1(self._run24_config()).eval()
        score = torch.tensor([[-0.04]])
        _, veto_long = policy._compute_oracle_veto_flags(score)
        assert bool(veto_long.all())

    def test_run24_short_side_unchanged(self):
        # Short threshold remains 0.0 in Run24.
        policy = PolicyV1(self._run24_config()).eval()
        score = torch.tensor([[0.01]])
        veto_short, veto_long = policy._compute_oracle_veto_flags(score)
        # score=0.01 -> short blocked (>=0.0), long allowed (>-0.02).
        assert bool(veto_short.all())
        assert not bool(veto_long.any())


class TestRun25LongThresholdTightened:
    """Run25: long threshold tightens from 0.02 to 0.01 while short stays
    on the Run21+ 0.0 threshold.
    """

    def _run25_config(self, **kwargs) -> PolicyV1Config:
        return PolicyV1Config(
            market_features_dim=16,
            position_features_dim=8,
            bypass_features_dim=4,
            actor_stem_dim=32,
            actor_lstm_hidden_dim=24,
            actor_gru_hidden_dim=16,
            actor_fusion_dim=24,
            critic_stem_dim=16,
            critic_gru_hidden_dim=8,
            bypass_hidden_dim=8,
            position_hidden_dim=8,
            head_hidden_dim=16,
            dropout=0.0,
            oracle_disagree_veto_enabled=True,
            oracle_disagree_veto_threshold=0.05,
            oracle_disagree_veto_threshold_short=0.0,
            oracle_disagree_veto_threshold_long=0.01,
            **kwargs,
        )

    def test_run25_blocks_long_at_minus_001(self):
        policy = PolicyV1(self._run25_config()).eval()
        score = torch.tensor([[-0.01]])
        veto_short, veto_long = policy._compute_oracle_veto_flags(score)
        assert bool(veto_long.all())
        assert not bool(veto_short.any())

    def test_run25_allows_long_above_minus_001(self):
        policy = PolicyV1(self._run25_config()).eval()
        score = torch.tensor([[-0.009]])
        veto_short, veto_long = policy._compute_oracle_veto_flags(score)
        assert not bool(veto_long.any())
        assert not bool(veto_short.any())

    def test_run25_blocks_long_in_run24_allowed_band(self):
        policy = PolicyV1(self._run25_config()).eval()
        score = torch.tensor([[-0.015]])
        _, veto_long = policy._compute_oracle_veto_flags(score)
        assert bool(veto_long.all())

    def test_run25_short_side_unchanged(self):
        policy = PolicyV1(self._run25_config()).eval()
        score = torch.tensor([[0.01]])
        veto_short, veto_long = policy._compute_oracle_veto_flags(score)
        assert bool(veto_short.all())
        assert not bool(veto_long.any())


class TestRun71OracleWeakLongPenalty:
    """Run71: weak-positive long oracle scores are penalized softly, not
    hard-blocked, because long/neutral stayed profitable but weaker than
    long/agree in Run70.
    """

    def _config(self, **kwargs) -> PolicyV1Config:
        base = {
            "market_features_dim": 16,
            "position_features_dim": 8,
            "bypass_features_dim": 4,
            "actor_stem_dim": 32,
            "actor_lstm_hidden_dim": 24,
            "actor_gru_hidden_dim": 16,
            "actor_fusion_dim": 24,
            "critic_stem_dim": 16,
            "critic_gru_hidden_dim": 8,
            "bypass_hidden_dim": 8,
            "position_hidden_dim": 8,
            "head_hidden_dim": 16,
            "dropout": 0.0,
            "oracle_prior_strength": 0.0,
            "oracle_prior_fast_weight": 1.0,
            "oracle_prior_mid_weight": 1.0,
            "oracle_prior_slow_weight": 1.0,
            "oracle_prior_hold_strength": 0.0,
            "oracle_prior_opposite_penalty": 0.0,
            "oracle_weak_long_penalty_enabled": True,
            "oracle_weak_long_penalty_floor_score": 0.03,
            "oracle_weak_long_penalty_target_score": 0.05,
            "oracle_weak_long_buy_penalty": 0.45,
            "oracle_weak_long_hold_bonus": 0.25,
        }
        return PolicyV1Config(**{**base, **kwargs})

    def test_weak_positive_long_gets_hold_tax_without_veto(self):
        policy = PolicyV1(self._config()).eval()
        probs = torch.tensor([[[0.30, 0.34]]], dtype=torch.float32)
        feature = torch.zeros(1, 1, 9)
        oracle_input = torch.zeros(1, 1, policy.config.actor_gru_hidden_dim + policy.config.bypass_hidden_dim)
        adapter_logits = torch.zeros(1, 1, 2)
        mask = torch.tensor([[[True, True, True]]])

        bias = policy._build_oracle_entry_bias(
            feature,
            oracle_input,
            probs,
            probs,
            probs,
            adapter_logits,
            mask,
        )

        assert bias[..., 0].item() == pytest.approx(0.0)
        assert bias[..., 1].item() == pytest.approx(0.125, abs=1e-5)
        assert bias[..., 2].item() == pytest.approx(-0.225, abs=1e-5)

    def test_confirmed_long_gets_no_weak_long_penalty(self):
        policy = PolicyV1(self._config()).eval()
        probs = torch.tensor([[[0.25, 0.33]]], dtype=torch.float32)
        feature = torch.zeros(1, 1, 9)
        oracle_input = torch.zeros(1, 1, policy.config.actor_gru_hidden_dim + policy.config.bypass_hidden_dim)
        adapter_logits = torch.zeros(1, 1, 2)
        mask = torch.tensor([[[True, True, True]]])

        bias = policy._build_oracle_entry_bias(
            feature,
            oracle_input,
            probs,
            probs,
            probs,
            adapter_logits,
            mask,
        )

        assert torch.allclose(bias, torch.zeros_like(bias), atol=1e-6)


class TestRun73OracleMidLongPenalty:
    """Run73: middle-positive long oracle scores get a light soft throttle.

    Run72 replay showed the [0.04, 0.11) long score band underperformed while
    low-positive and strong-positive longs stayed useful.
    """

    def _config(self, **kwargs) -> PolicyV1Config:
        base = {
            "market_features_dim": 16,
            "position_features_dim": 8,
            "bypass_features_dim": 4,
            "actor_stem_dim": 32,
            "actor_lstm_hidden_dim": 24,
            "actor_gru_hidden_dim": 16,
            "actor_fusion_dim": 24,
            "critic_stem_dim": 16,
            "critic_gru_hidden_dim": 8,
            "bypass_hidden_dim": 8,
            "position_hidden_dim": 8,
            "head_hidden_dim": 16,
            "dropout": 0.0,
            "oracle_prior_strength": 0.0,
            "oracle_prior_fast_weight": 1.0,
            "oracle_prior_mid_weight": 1.0,
            "oracle_prior_slow_weight": 1.0,
            "oracle_prior_hold_strength": 0.0,
            "oracle_prior_opposite_penalty": 0.0,
            "oracle_weak_long_penalty_enabled": False,
            "oracle_mid_long_penalty_enabled": True,
            "oracle_mid_long_penalty_min_score": 0.04,
            "oracle_mid_long_penalty_max_score": 0.11,
            "oracle_mid_long_buy_penalty": 0.20,
            "oracle_mid_long_hold_bonus": 0.12,
        }
        return PolicyV1Config(**{**base, **kwargs})

    @staticmethod
    def _bias_for_score(policy: PolicyV1, score: float) -> torch.Tensor:
        probs = torch.tensor([[[0.30, 0.30 + score]]], dtype=torch.float32)
        feature = torch.zeros(1, 1, 9)
        oracle_input = torch.zeros(1, 1, policy.config.actor_gru_hidden_dim + policy.config.bypass_hidden_dim)
        adapter_logits = torch.zeros(1, 1, 2)
        mask = torch.tensor([[[True, True, True]]])
        return policy._build_oracle_entry_bias(
            feature,
            oracle_input,
            probs,
            probs,
            probs,
            adapter_logits,
            mask,
        )

    def test_middle_positive_long_gets_soft_throttle(self):
        policy = PolicyV1(self._config()).eval()

        bias = self._bias_for_score(policy, 0.08)

        assert bias[..., 0].item() == pytest.approx(0.0)
        assert bias[..., 1].item() == pytest.approx(0.12, abs=1e-6)
        assert bias[..., 2].item() == pytest.approx(-0.20, abs=1e-6)

    def test_low_and_strong_positive_longs_are_not_penalized(self):
        policy = PolicyV1(self._config()).eval()

        low_bias = self._bias_for_score(policy, 0.035)
        strong_bias = self._bias_for_score(policy, 0.12)

        assert torch.allclose(low_bias, torch.zeros_like(low_bias), atol=1e-6)
        assert torch.allclose(strong_bias, torch.zeros_like(strong_bias), atol=1e-6)
