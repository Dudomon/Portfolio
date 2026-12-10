import numpy as np

from gold_rl.enhanced_vecnormalize import EnhancedVecNormalize, EnhancedVecNormalizeConfig, FeatureGroupState


def test_force_constant_features_are_zero_after_raw_clip_and_normalization():
    normalizer = EnhancedVecNormalize(
        {
            "market_features": FeatureGroupState(
                name="market_features",
                mean=np.asarray([2.0, 3.0], dtype=np.float32),
                sq_mean=np.asarray([5.0, 10.0], dtype=np.float32),
                clip_low=np.asarray([-1.0, -1.0], dtype=np.float32),
                clip_high=np.asarray([10.0, 10.0], dtype=np.float32),
                clip_obs=8.0,
            )
        }
    )
    normalizer.force_constant_features("market_features", (1,), value=0.0)
    result = normalizer.normalize_array(
        "market_features",
        np.asarray([2.0, 999.0], dtype=np.float32),
        update=False,
    )
    assert result[1] == 0.0


def _metadata_with_oracle_dims():
    return {
        "config": {"micro_window": 2},
        "stats": {
            "micro_features": {
                "mean": [1.0, 2.0],
                "std": [2.0, 4.0],
                "clip_low": [-10.0, -10.0],
                "clip_high": [10.0, 10.0],
            },
            "indicator_features": {
                "mean": [0.0],
                "std": [1.0],
                "clip_low": [-10.0],
                "clip_high": [10.0],
            },
            "time_features": {
                "mean": [0.0],
                "std": [1.0],
                "clip_low": [-10.0],
                "clip_high": [10.0],
            },
            "bypass_features": {
                "mean": [0.0],
                "std": [1.0],
                "clip_low": [-10.0],
                "clip_high": [10.0],
            },
        },
        "notes": {
            "oracle_context_dims": {
                "fast": 3,
                "mid": 2,
                "slow": 1,
            }
        },
    }


def test_oracle_contexts_are_opt_in_for_backwards_compatibility():
    normalizer = EnhancedVecNormalize.from_metadata(
        _metadata_with_oracle_dims(),
        market_features_dim=6,
        position_features_dim=2,
        bypass_features_dim=1,
        micro_window=2,
        config=EnhancedVecNormalizeConfig(normalize_oracle_contexts=False),
    )

    assert "oracle_context_fast" not in normalizer.groups
    obs = {
        "market_features": np.ones(6, dtype=np.float32),
        "position_features": np.zeros(2, dtype=np.float32),
        "bypass_features": np.zeros(1, dtype=np.float32),
        "oracle_context_fast": np.array([10.0, 20.0, 30.0], dtype=np.float32),
    }

    normalized = normalizer.normalize_observation(obs, update=False)

    np.testing.assert_array_equal(normalized["oracle_context_fast"], obs["oracle_context_fast"])


def test_oracle_contexts_normalize_and_roundtrip_state():
    normalizer = EnhancedVecNormalize.from_metadata(
        _metadata_with_oracle_dims(),
        market_features_dim=6,
        position_features_dim=2,
        bypass_features_dim=1,
        micro_window=2,
        config=EnhancedVecNormalizeConfig(
            normalize_oracle_contexts=True,
            oracle_context_clip_obs=6.0,
        ),
    )
    obs = {
        "market_features": np.ones(6, dtype=np.float32),
        "position_features": np.zeros(2, dtype=np.float32),
        "bypass_features": np.zeros(1, dtype=np.float32),
        "oracle_context_fast": np.array([2.0, 4.0, 8.0], dtype=np.float32),
        "oracle_context_mid": np.array([1.0, -1.0], dtype=np.float32),
        "oracle_context_slow": np.array([3.0], dtype=np.float32),
    }

    normalized_first = normalizer.normalize_observation(obs, update=True)
    state = normalizer.state_dict()
    restored = EnhancedVecNormalize.from_metadata(
        _metadata_with_oracle_dims(),
        market_features_dim=6,
        position_features_dim=2,
        bypass_features_dim=1,
        micro_window=2,
        config=EnhancedVecNormalizeConfig(normalize_oracle_contexts=True),
    )
    restored.load_state_dict(state)
    normalized_second = restored.normalize_observation(obs, update=False)

    assert set(["oracle_context_fast", "oracle_context_mid", "oracle_context_slow"]).issubset(normalizer.groups)
    assert state["config"]["normalize_oracle_contexts"] is True
    assert state["groups"]["oracle_context_fast"]["clip_obs"] == 6.0
    np.testing.assert_allclose(normalized_second["oracle_context_fast"], normalized_first["oracle_context_fast"], rtol=1e-6, atol=1e-6)


def test_ema_decay_one_keeps_metadata_stats_frozen_on_update():
    normalizer = EnhancedVecNormalize.from_metadata(
        _metadata_with_oracle_dims(),
        market_features_dim=6,
        position_features_dim=2,
        bypass_features_dim=1,
        micro_window=2,
        config=EnhancedVecNormalizeConfig(ema_decay=1.0),
    )
    before = normalizer.state_dict()
    obs = {
        "market_features": np.array([100.0, -100.0, 50.0, -50.0, 10.0, -10.0], dtype=np.float32),
        "position_features": np.array([7.0, -7.0], dtype=np.float32),
        "bypass_features": np.array([5.0], dtype=np.float32),
    }

    normalizer.normalize_observation(obs, update=True)
    after = normalizer.state_dict()

    for group_name in ("market_features", "position_features", "bypass_features"):
        np.testing.assert_allclose(after["groups"][group_name]["mean"], before["groups"][group_name]["mean"])
        np.testing.assert_allclose(after["groups"][group_name]["sq_mean"], before["groups"][group_name]["sq_mean"])
        assert after["groups"][group_name]["updates"] > before["groups"][group_name]["updates"]
