import ast
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from gold_rl.enhanced_vecnormalize import EnhancedVecNormalize
from gold_rl.revival import RevivalConfig
from gold_rl.run131_env import Run131Env
from gold_rl import run132_risk_observation as risk
def metadata():
    names = {"micro_features": ["return", "range"],
             "indicator_features": ["other", "atr14_to_stop", "atr60_to_target"],
             "time_features": ["hour"], "bypass_features": ["atr14_to_stop", "atr60_to_target"]}
    stats = {group: {"mean": [0.] * len(values), "std": [1.] * len(values),
                     "clip_low": [-8.] * len(values), "clip_high": [8.] * len(values)}
             for group, values in names.items()}
    return {"config": {"micro_window": 3, "max_hold_bars": 4, "stop_points": 16.,
                       "stationary_risk_features": True}, "feature_names": names, "stats": stats,
            "split_ranges": {"train": [3, 30], "val": [30, 40], "test": [40, 50]},
            "run131_reference_medians": {"bollinger_bandwidth_20": .22}}


def fitted():
    return risk.policy_metadata(metadata(), np.linspace(.5, 4., 50, dtype=np.float32), np.ones(50, dtype=bool))


@pytest.mark.parametrize("atr,expected", [(.8, .05), (4., .25), (0., 0.), (16., 1.), (32., 2.)])
def test_actual_risk_units(atr, expected):
    assert float(risk.ratio(atr, 16)) == pytest.approx(expected)


@pytest.mark.parametrize("atr,stop", [(np.nan, 16), (np.inf, 16), (-1., 16), (1., 0), (1., -16), (1., np.nan)])
def test_invalid_input_not_imputed(atr, stop):
    with pytest.raises(ValueError):
        risk.ratio(atr, stop)


def test_schema_only_one_feature_at_same_width():
    s = risk.schema(metadata())
    assert s["indicator_column"] == 1 and s["market_column"] == 7 and s["bypass_column"] == 0
    assert s["market_dim"] == 10 and s["bypass_dim"] == 2 and s["new_input_dimensions"] == 0
    assert s["policy_name"] != s["legacy_name"]


def test_normalizer_fit_changes_only_two_columns_and_preserves_input_metadata():
    source = metadata()
    before = copy.deepcopy(source)
    output = risk.policy_metadata(source, np.arange(50, dtype=np.float32), np.ones(50, dtype=bool))
    assert source == before
    assert output["feature_names"] == before["feature_names"]
    assert output["run131_reference_medians"] == before["run131_reference_medians"]
    for group, values in before["stats"].items():
        changed = 1 if group == "indicator_features" else 0 if group == "bypass_features" else None
        for stat, vector in values.items():
            for index, value in enumerate(vector):
                if index != changed:
                    assert output["stats"][group][stat][index] == value
    assert risk.validate_metadata(output) == risk.schema(source)


def test_no_val_test_tail_or_invalid_values_in_fit():
    atr = np.linspace(.5, 4., 50, dtype=np.float32)
    valid = np.ones(50, dtype=bool)
    valid[12] = False
    first = risk.policy_metadata(metadata(), atr, valid)
    atr[:3] = np.nan
    atr[12] = np.nan
    atr[26:] = np.nan
    second = risk.policy_metadata(metadata(), atr, valid)
    assert first == second
    assert second[risk.MARKER]["fit_rows"] == 22
    assert second[risk.MARKER]["fit_range_excluding_tail"] == [3, 26]


def test_constant_channel_and_empty_population():
    constant = risk.policy_metadata(metadata(), np.full(50, .8), np.ones(50))
    assert constant[risk.MARKER]["fitted_stats"]["std"] == 1.
    with pytest.raises(ValueError, match="empty"):
        risk.policy_metadata(metadata(), np.ones(50), np.zeros(50))


@pytest.mark.parametrize("change", ["stop", "column", "stats", "digest", "marker_missing"])
def test_incompatible_schema_refused(change):
    value = fitted()
    if change == "stop":
        value["config"]["stop_points"] = 32.
    elif change == "column":
        value["feature_names"]["indicator_features"].reverse()
    elif change == "stats":
        value["stats"]["bypass_features"]["mean"][0] = 99.
    elif change == "digest":
        value[risk.MARKER]["payload_sha256"] = "wrong"
    else:
        del value[risk.MARKER]
    with pytest.raises(ValueError):
        risk.validate_metadata(value)


def test_refit_not_silent():
    with pytest.raises(ValueError, match="already fitted"):
        risk.policy_metadata(fitted(), np.ones(50), np.ones(50))


def normalizer(meta):
    s = risk.schema(meta)
    return EnhancedVecNormalize.from_metadata(meta, market_features_dim=s["market_dim"],
                                             position_features_dim=32, bypass_features_dim=s["bypass_dim"],
                                             micro_window=meta["config"]["micro_window"], training=False)


def test_normalizer_uses_new_stats_not_local_atr_and_survives_reload():
    meta = fitted()
    norm = normalizer(meta)
    s = risk.schema(meta)
    expected = meta[risk.MARKER]["fitted_stats"]
    for group, index in (("market_features", s["market_column"]), ("bypass_features", s["bypass_column"])):
        assert float(norm.groups[group].mean[index]) == pytest.approx(expected["mean"])
    restored = normalizer(meta)
    restored.load_state_dict(copy.deepcopy(norm.state_dict()))
    for group in norm.groups:
        np.testing.assert_array_equal(restored.groups[group].mean, norm.groups[group].mean)
        np.testing.assert_array_equal(restored.groups[group].sq_mean, norm.groups[group].sq_mean)


def test_replacement_does_not_mutate_shared_bypass_or_observation(monkeypatch):
    meta = fitted()
    s = risk.schema(meta)
    env = object.__new__(risk.Run132Env)
    env._run132_observation_schema = s
    env._atr14_points_arr = np.array([.8, 4.], dtype=np.float32)
    env.current_index = 1
    market = np.arange(s["market_dim"], dtype=np.float32)
    legacy = np.array([8., 9.], dtype=np.float32)
    observation = {"market_features": market, "bypass_features": legacy,
                   "position_features": np.zeros(32), "action_masks": {"entry": [True, False]}, "index": 1}
    monkeypatch.setattr(Run131Env, "_build_observation", lambda _self: observation)
    actual = env._build_observation()
    assert actual["market_features"][s["market_column"]] == .25
    assert actual["bypass_features"][s["bypass_column"]] == .25
    assert legacy.tolist() == [8., 9.] and market[s["market_column"]] == s["market_column"]
    assert not np.shares_memory(actual["bypass_features"], legacy)
    assert actual["position_features"] is observation["position_features"]
    assert actual["action_masks"] is observation["action_masks"]
    assert actual["bypass_features"][1] == legacy[1]


def test_only_approved_policy_assembly_and_gap_reader_are_overridden():
    overrides = {key for key, value in risk.Run132Env.__dict__.items() if callable(value)}
    assert overrides == {"__init__", "_build_observation", "_indicator_value"}
    for name in ("_entry_signal_for_side", "_management_guidance", "supervision_targets",
                 "_market_features", "_bypass_features", "_action_masks", "step"):
        assert getattr(risk.Run132Env, name) is getattr(Run131Env, name)


def equal_tree(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            equal_tree(a[key], b[key])
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            equal_tree(x, y)
    else:
        assert a == b


# Public copy: the `real_pair` fixture and the three tests that used it were removed.
# They replayed the private consumed TRAIN bundle (real broker data) and skipped without it:
# test_real_observations_teacher_and_masks_exact, test_management_with_open_position_is_preserved[x3],
# test_risk_cut_reads_legacy_atr_even_when_policy_ratio_is_below_threshold.


def test_no_live_trainer_or_launcher_calls_in_adapter():
    tree = ast.parse(Path(risk.__file__).read_text(encoding="utf-8"))
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not names & {"MetaTrader5", "subprocess", "train_recurrent_ppo_v1", "eval", "torch"}
    assert not any(isinstance(n, ast.Attribute) and n.attr in {"train", "system", "Popen", "initialize", "shutdown"}
                   for n in ast.walk(tree))
