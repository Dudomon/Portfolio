import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gold_rl import eval as eval_module
from gold_rl.eval import (
    build_env,
    build_policy,
    load_step_tensors,
    market_micro_feature_indices,
    reset_actor_recurrent_state,
    zero_normalized_market_indices,
)
from gold_rl.policy_v1 import PolicyState, PolicyV1Config
from gold_rl.extracted_helpers import build_policy_decision_context


def test_parse_args_accepts_continuation_split(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["gold_rl.eval.py", "--run", "candidate", "--split", "continuation"],
    )

    args = eval_module.parse_args()

    assert args.split == "continuation"


def test_build_env_accepts_continuation_split(monkeypatch, tmp_path):
    monkeypatch.setattr(eval_module, "RevivalEnv", lambda config: config)

    config = build_env(
        {"env_config": {"run_name": "candidate"}},
        split="continuation",
        episode_max_steps=2880,
        eval_log_dir=tmp_path,
    )

    assert config.split == "continuation"


def test_load_step_tensors_includes_oracle_contexts():
    obs = {
        "market_features": np.arange(4, dtype=np.float32),
        "position_features": np.arange(2, dtype=np.float32),
        "bypass_features": np.arange(3, dtype=np.float32),
        "oracle_context_fast": np.arange(5, dtype=np.float32),
        "oracle_context_mid": np.arange(6, dtype=np.float32),
        "oracle_context_slow": np.arange(7, dtype=np.float32),
        "episode_start": True,
        "action_masks": {
            "entry_operational": np.array([True, True, False]),
            "entry_semantic": np.array([True, False, True]),
        },
    }

    (
        market,
        position,
        bypass,
        oracle_fast,
        oracle_mid,
        oracle_slow,
        episode_start,
        masks,
    ) = load_step_tensors(obs, torch.device("cpu"))

    assert market.shape == (1, 4)
    assert position.shape == (1, 2)
    assert bypass.shape == (1, 3)
    assert oracle_fast.shape == (1, 5)
    assert oracle_mid.shape == (1, 6)
    assert oracle_slow.shape == (1, 7)
    assert episode_start.tolist() == [True]
    assert masks["entry_operational"].shape == (1, 3)
    assert masks["entry_semantic"].shape == (1, 3)


def test_build_policy_rejects_checkpoint_without_policy_config():
    env = SimpleNamespace(market_features_dim=4, position_features_dim=2, bypass_features_dim=3)

    with pytest.raises(RuntimeError, match="missing policy_config"):
        build_policy({"policy_state_dict": {}}, env, torch.device("cpu"))


def test_reset_actor_recurrent_state_preserves_critic_state():
    state = PolicyState(
        actor_lstm_h=torch.ones(1, 2, 3),
        actor_lstm_c=torch.ones(1, 2, 3) * 2.0,
        actor_gru_h=torch.ones(1, 2, 4) * 3.0,
        critic_gru_h=torch.ones(1, 2, 5) * 4.0,
    )

    reset = reset_actor_recurrent_state(state)

    assert torch.equal(reset.actor_lstm_h, state.actor_lstm_h)
    assert torch.equal(reset.actor_lstm_c, state.actor_lstm_c)
    assert torch.count_nonzero(reset.actor_gru_h).item() == 0
    assert torch.equal(reset.critic_gru_h, state.critic_gru_h)


def test_eval_decision_context_builder_includes_oracle_and_entry_outcome():
    cfg = PolicyV1Config(
        market_features_dim=4,
        position_features_dim=2,
        oracle_prior_fast_weight=1.0,
        oracle_prior_mid_weight=1.0,
        oracle_prior_slow_weight=1.0,
    )
    output = SimpleNamespace(
        oracle_fast_logits=torch.tensor([[0.0, 2.0]], dtype=torch.float32),
        oracle_mid_logits=torch.tensor([[-1.0, 1.5]], dtype=torch.float32),
        oracle_slow_logits=torch.tensor([[0.2, 1.2]], dtype=torch.float32),
        entry_outcome_long_logits=torch.tensor([[0.0, 0.5, 2.0]], dtype=torch.float32),
        entry_outcome_short_logits=torch.tensor([[2.0, 0.5, 0.0]], dtype=torch.float32),
    )

    context = build_policy_decision_context(output, cfg)

    assert context["oracle"]["directional_label"] == "long"
    assert context["oracle"]["directional_score"] > 0.0
    assert context["oracle"]["fast_p_long_edge"] > context["oracle"]["fast_p_short_edge"]
    assert context["entry_outcome"]["long_label"] == "good"
    assert context["entry_outcome"]["short_label"] == "bad"


def test_build_env_can_override_execution_cost_without_mutating_run_config(monkeypatch, tmp_path):
    monkeypatch.setattr(eval_module, "RevivalEnv", lambda config: config)
    run_config = {"env_config": {"slippage_points": 0.2, "run_name": "candidate"}}

    config = build_env(
        run_config,
        split="test",
        episode_max_steps=2880,
        eval_log_dir=tmp_path,
        execution_cost_points=0.8,
    )

    assert config.slippage_points == pytest.approx(0.8)
    assert run_config["env_config"]["slippage_points"] == pytest.approx(0.2)


def test_build_env_can_enable_manual_close_deferral_without_mutating_run_config(monkeypatch, tmp_path):
    monkeypatch.setattr(eval_module, "RevivalEnv", lambda config: config)
    run_config = {
        "env_config": {
            "management_manual_close_deferral_bars": 0,
            "run_name": "candidate",
        }
    }

    config = build_env(
        run_config,
        split="test",
        episode_max_steps=2880,
        eval_log_dir=tmp_path,
        management_manual_close_deferral_bars=72,
    )

    assert config.management_manual_close_deferral_bars == 72
    assert run_config["env_config"]["management_manual_close_deferral_bars"] == 0


def test_build_env_can_enable_long_max_hold_grace_without_mutating_run_config(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(eval_module, "RevivalEnv", lambda config: config)
    run_config = {
        "env_config": {
            "management_long_max_hold_grace_enabled": False,
            "run_name": "candidate",
        }
    }

    config = build_env(
        run_config,
        split="test",
        episode_max_steps=2880,
        eval_log_dir=tmp_path,
        management_long_max_hold_grace_enabled=True,
        management_long_max_hold_grace_bars=64,
        management_long_max_hold_grace_min_pnl_to_target=0.10,
        management_long_max_hold_grace_min_mfe_to_target=0.25,
        management_long_max_hold_grace_min_retained_mfe=0.50,
    )

    assert config.management_long_max_hold_grace_enabled is True
    assert config.management_long_max_hold_grace_bars == 64
    assert config.management_long_max_hold_grace_min_pnl_to_target == pytest.approx(0.10)
    assert config.management_long_max_hold_grace_min_mfe_to_target == pytest.approx(0.25)
    assert config.management_long_max_hold_grace_min_retained_mfe == pytest.approx(0.50)
    assert run_config["env_config"]["management_long_max_hold_grace_enabled"] is False


def test_build_env_can_enable_long_range_quality_filter_without_mutating_run_config(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(eval_module, "RevivalEnv", lambda config: config)
    run_config = {
        "env_config": {
            "entry_long_range_quality_band_filter_enabled": False,
            "entry_long_range_quality_reject_low_min": 0.0,
            "entry_long_range_quality_reject_low_max": 0.0,
            "entry_long_range_quality_reject_mid_min": 0.0,
            "entry_long_range_quality_reject_mid_max": 0.0,
            "run_name": "candidate",
        }
    }
    bands = (0.16310, 0.16637, 0.20554, 0.25567)

    config = build_env(
        run_config,
        split="test",
        episode_max_steps=2880,
        eval_log_dir=tmp_path,
        entry_long_range_quality_band_filter_enabled=True,
        entry_long_range_quality_bands=bands,
    )

    assert config.entry_long_range_quality_band_filter_enabled is True
    assert config.entry_long_range_quality_reject_low_min == pytest.approx(bands[0])
    assert config.entry_long_range_quality_reject_low_max == pytest.approx(bands[1])
    assert config.entry_long_range_quality_reject_mid_min == pytest.approx(bands[2])
    assert config.entry_long_range_quality_reject_mid_max == pytest.approx(bands[3])
    assert run_config["env_config"]["entry_long_range_quality_band_filter_enabled"] is False
    assert run_config["env_config"]["entry_long_range_quality_reject_low_min"] == 0.0


def test_long_range_quality_eval_override_accepts_complete_non_overlapping_bands():
    args = SimpleNamespace(
        entry_long_range_quality_band_filter_enabled=None,
        entry_long_range_quality_reject_low_min=0.16310,
        entry_long_range_quality_reject_low_max=0.16637,
        entry_long_range_quality_reject_mid_min=0.20554,
        entry_long_range_quality_reject_mid_max=0.25567,
    )

    enabled, bands = eval_module.resolve_entry_long_range_quality_override(args)

    assert enabled is True
    assert bands == pytest.approx((0.16310, 0.16637, 0.20554, 0.25567))


@pytest.mark.parametrize(
    "args",
    [
        SimpleNamespace(
            entry_long_range_quality_band_filter_enabled=True,
            entry_long_range_quality_reject_low_min=None,
            entry_long_range_quality_reject_low_max=None,
            entry_long_range_quality_reject_mid_min=None,
            entry_long_range_quality_reject_mid_max=None,
        ),
        SimpleNamespace(
            entry_long_range_quality_band_filter_enabled=None,
            entry_long_range_quality_reject_low_min=0.16,
            entry_long_range_quality_reject_low_max=None,
            entry_long_range_quality_reject_mid_min=0.20,
            entry_long_range_quality_reject_mid_max=0.25,
        ),
        SimpleNamespace(
            entry_long_range_quality_band_filter_enabled=None,
            entry_long_range_quality_reject_low_min=0.16,
            entry_long_range_quality_reject_low_max=0.22,
            entry_long_range_quality_reject_mid_min=0.20,
            entry_long_range_quality_reject_mid_max=0.25,
        ),
        SimpleNamespace(
            entry_long_range_quality_band_filter_enabled=False,
            entry_long_range_quality_reject_low_min=0.16,
            entry_long_range_quality_reject_low_max=0.17,
            entry_long_range_quality_reject_mid_min=0.20,
            entry_long_range_quality_reject_mid_max=0.25,
        ),
    ],
)
def test_long_range_quality_eval_override_rejects_ambiguous_configuration(args):
    with pytest.raises(ValueError):
        eval_module.resolve_entry_long_range_quality_override(args)


def test_build_env_enables_trade_logging_only_when_requested(monkeypatch, tmp_path):
    monkeypatch.setattr(eval_module, "RevivalEnv", lambda config: config)
    run_config = {"env_config": {"run_name": "candidate"}}

    default_config = build_env(
        run_config,
        split="val",
        episode_max_steps=2880,
        eval_log_dir=tmp_path,
    )
    logged_config = build_env(
        run_config,
        split="test",
        episode_max_steps=2880,
        eval_log_dir=tmp_path,
        log_trade_events=True,
        eval_run_name="candidate_eval_test_step_000000001",
    )

    assert default_config.log_trade_events is False
    assert logged_config.log_trade_events is True
    assert logged_config.run_name == "candidate_eval_test_step_000000001"


@pytest.mark.parametrize(
    "feature_name",
    ["breakout_pressure_240_history", "sma192_slope_atr_history"],
)
def test_market_micro_feature_ablation_indices_cover_every_lag(feature_name):
    env = SimpleNamespace(
        metadata={
            "feature_names": {
                "micro_features": ["a", "b", feature_name]
            }
        },
        micro_window=4,
    )

    indices = market_micro_feature_indices(
        env,
        feature_name,
    )

    assert indices == (2, 5, 8, 11)


def test_zero_normalized_market_indices_preserves_input_and_other_groups():
    original_market = np.arange(12, dtype=np.float32)
    obs = {
        "market_features": original_market,
        "position_features": np.arange(2, dtype=np.float32),
    }

    ablated = zero_normalized_market_indices(obs, (2, 5, 8, 11))

    np.testing.assert_array_equal(original_market, np.arange(12, dtype=np.float32))
    np.testing.assert_array_equal(
        ablated["market_features"],
        np.array([0, 1, 0, 3, 4, 0, 6, 7, 0, 9, 10, 0], dtype=np.float32),
    )
    assert ablated["position_features"] is obs["position_features"]


def test_partial_outputs_never_occupy_final_paths_and_are_promoted_atomically(tmp_path):
    txt_path, json_path, jsonl_path = eval_module.build_output_paths(
        tmp_path,
        "val",
        10,
        20,
    )
    partial_txt_path = eval_module.partial_output_path(txt_path)
    partial_json_path = eval_module.partial_output_path(json_path)
    partial_jsonl_path = eval_module.partial_output_path(jsonl_path)
    result = {
        "checkpoint_step": 10,
        "final_equity_usd": 525.0,
        "final_drawdown_usd": 12.0,
        "global_win_rate": 0.5,
        "global_profit_factor": 1.5,
        "global_payoff": 1.5,
        "avg_tp_capture_ratio": 0.4,
        "avg_mfe_capture_ratio": 0.6,
        "global_trades_per_day": 1.0,
        "reward_per_step": 0.001,
    }

    eval_module.write_partial_text_report(
        partial_txt_path,
        run_name="candidate",
        results=[result],
        current_index=1,
        total=2,
    )
    eval_module.write_partial_structured_outputs(
        partial_json_path,
        partial_jsonl_path,
        results=[result],
        current_index=1,
        total=2,
    )

    assert partial_txt_path.exists()
    assert partial_json_path.exists()
    assert partial_jsonl_path.exists()
    assert not txt_path.exists()
    assert not json_path.exists()
    assert not jsonl_path.exists()
    partial_payload = json.loads(partial_json_path.read_text(encoding="utf-8"))
    assert partial_payload["status"] == "partial"
    assert partial_payload["completed"] == 1
    assert partial_payload["total"] == 2
    assert partial_payload["results"][0]["checkpoint_step"] == 10

    eval_module.write_outputs(
        txt_path,
        json_path,
        jsonl_path,
        results=[result],
        text="complete",
    )

    assert txt_path.read_text(encoding="utf-8") == "complete"
    assert json.loads(json_path.read_text(encoding="utf-8"))[0]["checkpoint_step"] == 10
    assert jsonl_path.read_text(encoding="utf-8").strip()
    assert not partial_txt_path.exists()
    assert not partial_json_path.exists()
    assert not partial_jsonl_path.exists()
    assert not list(json_path.parent.glob("*.tmp"))


def test_evenly_spaced_start_indices_cover_split_without_wrapping():
    valid_mask = np.ones(1_000, dtype=bool)
    valid_mask[399] = False

    anchors = eval_module.evenly_spaced_start_indices(
        decision_start=100,
        decision_end=900,
        valid_mask=valid_mask,
        coverage_steps=200,
        count=3,
    )

    assert anchors == [100, 400, 699]
    assert all(valid_mask[index] for index in anchors)
    assert all(index + 200 < 900 for index in anchors)


def _multi_start_result(*, net: float, pf: float, drawdown: float, start: int):
    return {
        "checkpoint_step": 123,
        "checkpoint_path": "checkpoint.pt",
        "start_index": start,
        "final_equity_usd": 500.0 + net,
        "final_peak_usd": 500.0 + max(net, 0.0),
        "final_drawdown_usd": drawdown,
        "global_win_rate": 0.5,
        "global_profit_factor": pf,
        "global_avg_win_usd": 2.0,
        "global_avg_loss_usd": -1.0,
        "global_payoff": 2.0,
        "avg_win_points": 2.0,
        "avg_loss_points": -1.0,
        "avg_tp_capture_ratio": 0.5,
        "avg_sl_usage_ratio": 0.5,
        "avg_mfe_capture_ratio": 0.6,
        "global_trades_per_day": 1.0,
        "reward_per_step": 0.001,
        "global_trade_count": 10,
        "global_entry_count": 10,
        "global_manual_close_count": 5,
        "global_auto_tp_count": 3,
        "global_auto_stop_count": 2,
        "total_eval_steps": 100,
    }


def test_multi_start_aggregate_uses_median_and_exposes_downside():
    aggregate = eval_module.aggregate_multi_start_results(
        [
            _multi_start_result(net=100.0, pf=2.0, drawdown=20.0, start=100),
            _multi_start_result(net=20.0, pf=1.2, drawdown=40.0, start=300),
            _multi_start_result(net=-40.0, pf=0.8, drawdown=80.0, start=500),
        ],
        initial_equity_usd=500.0,
    )

    assert aggregate["final_equity_usd"] == pytest.approx(520.0)
    assert aggregate["multi_start_median_net_usd"] == pytest.approx(20.0)
    assert aggregate["multi_start_q25_net_usd"] == pytest.approx(-10.0)
    assert aggregate["multi_start_min_net_usd"] == pytest.approx(-40.0)
    assert aggregate["multi_start_positive_rate"] == pytest.approx(2.0 / 3.0)
    assert aggregate["global_profit_factor"] == pytest.approx(1.2)
    assert aggregate["multi_start_indices"] == [100, 300, 500]


def test_multi_start_ranking_prefers_robust_median_over_single_spike():
    robust = eval_module.aggregate_multi_start_results(
        [
            _multi_start_result(net=50.0, pf=1.4, drawdown=30.0, start=100),
            _multi_start_result(net=40.0, pf=1.3, drawdown=35.0, start=300),
            _multi_start_result(net=30.0, pf=1.2, drawdown=40.0, start=500),
        ],
        initial_equity_usd=500.0,
    )
    spiky_rows = [
        _multi_start_result(net=150.0, pf=2.5, drawdown=20.0, start=100),
        _multi_start_result(net=-10.0, pf=0.9, drawdown=80.0, start=300),
        _multi_start_result(net=-20.0, pf=0.8, drawdown=90.0, start=500),
    ]
    for row in spiky_rows:
        row["checkpoint_step"] = 456
    spiky = eval_module.aggregate_multi_start_results(
        spiky_rows,
        initial_equity_usd=500.0,
    )

    ranked = eval_module.ranked_results([spiky, robust])

    assert ranked[0]["checkpoint_step"] == 123
