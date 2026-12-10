"""Run132 policy observation and approved risk-cut compatibility; arrays stay intact."""
from __future__ import annotations

import copy
import hashlib
import json

import numpy as np

from gold_rl.extracted_helpers import stats_for_group
from gold_rl.run131_env import Run131Env


VERSION = "run132_atr14_over_fixed_stop_v1"
LEGACY_NAME = "atr14_to_stop"
POLICY_NAME = "atr14_points_over_stop"
MARKER = "run132_policy_observation"
# Approved on 2026-09-09: raw-delta made this teacher predicate always true.
# Keep truthful gap arrays/observations and restore only its scalar management input.
RISK_CUT_GAP_COMPATIBILITY = True
RISK_CUT_GAP_CHANNEL = "post_gap_cooldown"


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def schema(metadata):
    names = metadata["feature_names"]
    indices = {}
    for group in ("indicator_features", "bypass_features"):
        if names[group].count(LEGACY_NAME) != 1:
            raise ValueError(f"Expected exactly one legacy ATR feature in {group}")
        indices[group] = names[group].index(LEGACY_NAME)
    stop = float(metadata["config"]["stop_points"])
    if not np.isfinite(stop) or stop <= 0 or not metadata["config"].get("stationary_risk_features"):
        raise ValueError("Expected a positive fixed stop and the inherited stationary representation")
    micro_end = int(metadata["config"]["micro_window"]) * len(names["micro_features"])
    return {"version": VERSION, "policy_name": POLICY_NAME, "legacy_name": LEGACY_NAME,
            "formula": "atr14_points_at_current_closed_bar / fixed_stop_points",
            "fixed_stop_points": stop, "indicator_column": indices["indicator_features"],
            "market_column": micro_end + indices["indicator_features"],
            "bypass_column": indices["bypass_features"],
            "market_dim": micro_end + len(names["indicator_features"]) + len(names["time_features"]),
            "bypass_dim": len(names["bypass_features"]),
            "legacy_feature_names_sha256": digest(names),
            "teacher_value": "unchanged_legacy_bundle_arrays", "new_input_dimensions": 0}


def ratio(atr_points, stop_points):
    atr = np.asarray(atr_points, dtype=np.float64)
    stop = float(stop_points)
    if not np.isfinite(stop) or stop <= 0 or not np.isfinite(atr).all() or np.any(atr < 0):
        raise ValueError("Invalid ATR or stop; do not impute policy inputs")
    values = (atr / stop).astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("ATR/stop cannot be represented as float32")
    return values


def policy_metadata(metadata, atr_points, valid_mask):
    """Fit only the replaced channels, using the same train-only stats convention."""
    if MARKER in metadata:
        raise ValueError("Policy observation metadata is already fitted; do not refit silently")
    definition = schema(metadata)
    atr = np.asarray(atr_points)
    valid = np.asarray(valid_mask)
    if atr.ndim != 1 or valid.shape != atr.shape or not np.isin(valid, (0, 1)).all():
        raise ValueError("Invalid ATR/valid-mask vectors")
    start, end = map(int, metadata["split_ranges"]["train"])
    hold = int(metadata["config"]["max_hold_bars"])
    fit_end = end - hold
    if hold < 1 or not 0 <= start < fit_end < end <= len(atr):
        raise ValueError("Invalid training bounds or causal tail")
    selected = np.flatnonzero(valid[start:fit_end]) + start
    values = ratio(atr[selected], definition["fixed_stop_points"])
    fitted = stats_for_group(values[:, None], np.ones(len(values), dtype=bool))
    updated = copy.deepcopy(metadata)
    legacy_stats = {}
    for group, column in (("indicator_features", definition["indicator_column"]),
                          ("bypass_features", definition["bypass_column"])):
        legacy_stats[group] = {}
        for stat in ("mean", "std", "clip_low", "clip_high"):
            vector = updated["stats"][group][stat]
            if len(vector) != len(metadata["feature_names"][group]):
                raise ValueError("Normalization width disagrees with the observation layout")
            legacy_stats[group][stat] = vector[column]
            vector[column] = fitted[stat][0]
    payload = {"schema": definition, "schema_sha256": digest(definition),
               "fit_split": "train", "fit_range_excluding_tail": [start, fit_end],
               "fit_rows": len(selected),
               "fit_indices_sha256": hashlib.sha256(selected.astype("<i8").tobytes()).hexdigest(),
               "fitted_stats": {k: v[0] for k, v in fitted.items()},
               "legacy_replaced_stats": legacy_stats,
               "normalizer_updates_during_training": "inherited_not_changed_here"}
    updated[MARKER] = {**payload, "payload_sha256": digest(payload)}
    return updated


def validate_metadata(metadata):
    marker = metadata.get(MARKER)
    if not isinstance(marker, dict):
        raise ValueError("Run132 requires its explicit policy observation schema")
    payload = {k: v for k, v in marker.items() if k != "payload_sha256"}
    definition = schema(metadata)
    if marker.get("payload_sha256") != digest(payload) or marker.get("schema") != definition:
        raise ValueError("Run132 observation schema or normalizer binding changed")
    if marker.get("schema_sha256") != digest(definition):
        raise ValueError("Run132 observation schema digest mismatch")
    for group, column in (("indicator_features", definition["indicator_column"]),
                          ("bypass_features", definition["bypass_column"])):
        for stat, value in marker["fitted_stats"].items():
            if metadata["stats"][group][stat][column] != value:
                raise ValueError("Normalizer still uses the old ATR channel statistics")
    return definition


class Run132Env(Run131Env):
    """Replace policy ATR and restore the native risk-cut gap eligibility only."""

    def __init__(self, config):
        self._run132_risk_cut_gap_compatibility = False
        super().__init__(config)
        try:
            definition = validate_metadata(self.metadata)
            if (float(self.config.stop_points) != definition["fixed_stop_points"]
                    or self.config.regime_envelope_enabled or self.config.session_breakdown_setup_enabled):
                raise ValueError("Run132 observation contract requires the inherited fixed stop")
            self._run132_observation_schema = definition
            self._run132_risk_cut_gap_compatibility = bool(RISK_CUT_GAP_COMPATIBILITY)
        except Exception:
            self.close()
            raise

    def _indicator_value(self, index, name):
        if name == RISK_CUT_GAP_CHANNEL and self._run132_risk_cut_gap_compatibility:
            return 1.0
        return super()._indicator_value(index, name)

    def _build_observation(self):
        observation = super()._build_observation()
        definition = self._run132_observation_schema
        value = ratio(self._atr14_points_arr[self.current_index], definition["fixed_stop_points"])
        # Bypass may alias the legacy bundle when envelope scaling is identity.
        # Copy both outputs; never replace the teacher's underlying feature arrays.
        market = observation["market_features"].copy()
        bypass = observation["bypass_features"].copy()
        if market.shape != (definition["market_dim"],) or bypass.shape != (definition["bypass_dim"],):
            raise ValueError("Policy observation width changed")
        market[definition["market_column"]] = value
        bypass[definition["bypass_column"]] = value
        return {**observation, "market_features": market, "bypass_features": bypass}
