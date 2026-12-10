"""Env-level tests for the parity-preserving position-slot expansion.

The contract: appending a slot must not move a single legacy channel, must not
change any decision while the extra slot is empty, and must make `close_posN`
reachable exactly when slot N is open.
"""
from __future__ import annotations

import numpy as np
import pytest

from gold_rl.revival import (
    GLOBAL_POSITION_FEATURE_DIM,
    LEGACY_POSITION_SLOTS,
    PER_SLOT_FEATURE_DIM,
    RevivalConfig,
    RevivalEnv,
    management_operational_labels,
)
from tests.test_revival import synthetic_bundle  # noqa: F401  (pytest fixture)

HOLD = {"entry_operational": 1, "entry_semantic": 6,
        "management_operational": 0, "management_semantic": 6}
BUY = dict(HOLD, entry_operational=2)


def make_env(bundle, tmp_path, slots: int, tag: str = "") -> RevivalEnv:
    bundle_path, meta_path = bundle
    return RevivalEnv(
        RevivalConfig(
            bundle_path=bundle_path,
            metadata_path=meta_path,
            position_slots=slots,
            episode_max_steps=300,
            random_reset=False,
            hard_mask_inactive_entries=False,
            free_management_closes=True,
            stop_points=1000.0,
            target_points=16.0,
            log_dir=str(tmp_path / f"logs_slots_{slots}{tag}"),
            metric_checkpoint_steps=(),
        )
    )


class TestObservationLayout:
    def test_dimensions(self, synthetic_bundle, tmp_path):  # noqa: F811
        env = make_env(synthetic_bundle, tmp_path, 3)
        assert env.position_features_dim == 3 * PER_SLOT_FEATURE_DIM + GLOBAL_POSITION_FEATURE_DIM
        assert env.position_legacy_features_dim == 32
        env.close()

    def test_offsets_place_extra_slot_after_globals(self, synthetic_bundle, tmp_path):  # noqa: F811
        env = make_env(synthetic_bundle, tmp_path, 3)
        assert [env._position_slot_offset(i) for i in range(3)] == [0, 12, 32]
        env.close()

    def test_globals_stay_at_legacy_offset(self, synthetic_bundle, tmp_path):  # noqa: F811
        env = make_env(synthetic_bundle, tmp_path, 4)
        globals_at = LEGACY_POSITION_SLOTS * PER_SLOT_FEATURE_DIM
        assert globals_at == 24
        assert env._position_slot_offset(2) == globals_at + GLOBAL_POSITION_FEATURE_DIM
        assert env._position_slot_offset(3) == globals_at + GLOBAL_POSITION_FEATURE_DIM + 12
        env.close()

    def test_rejects_fewer_than_legacy_slots(self, synthetic_bundle, tmp_path):  # noqa: F811
        with pytest.raises(ValueError):
            make_env(synthetic_bundle, tmp_path, 1)

    def test_labels(self):
        assert management_operational_labels(2) == ["hold", "close_pos1", "close_pos2"]
        assert management_operational_labels(3) == ["hold", "close_pos1", "close_pos2", "close_pos3"]


class TestEmptySlotParity:
    def test_legacy_block_identical_at_reset(self, synthetic_bundle, tmp_path):  # noqa: F811
        two = make_env(synthetic_bundle, tmp_path, 2, "a")
        three = make_env(synthetic_bundle, tmp_path, 3, "a")
        o2, _ = two.reset()
        o3, _ = three.reset()
        assert np.array_equal(o2["position_features"], o3["position_features"][:32])
        assert np.array_equal(o3["position_features"][32:], np.zeros(12, dtype=np.float32))
        two.close()
        three.close()

    def test_legacy_block_identical_while_extra_slot_stays_empty(
        self, synthetic_bundle, tmp_path  # noqa: F811
    ):
        """Two positions max => slot 3 never fills => every legacy channel matches."""
        two = make_env(synthetic_bundle, tmp_path, 2, "b")
        three = make_env(synthetic_bundle, tmp_path, 3, "b")
        o2, _ = two.reset()
        o3, _ = three.reset()
        checked = 0
        for step in range(120):
            action = BUY if step % 40 == 0 else HOLD
            o2, r2, t2, tr2, _ = two.step(dict(action), observation=o2, minimal_info=True)
            o3, r3, t3, tr3, _ = three.step(dict(action), observation=o3, minimal_info=True)
            if t2 or tr2 or t3 or tr3:
                break
            if sum(slot.is_open for slot in three.positions) > 2:
                break  # third slot engaged; parity no longer expected
            assert np.array_equal(
                o2["position_features"], o3["position_features"][:32]
            ), f"legacy block drifted at step {step}"
            assert np.array_equal(o3["position_features"][32:], np.zeros(12, dtype=np.float32))
            assert r2 == pytest.approx(r3, abs=0.0)
            assert np.array_equal(
                o2["action_masks"]["management_operational"],
                o3["action_masks"]["management_operational"][:3],
            )
            assert not bool(o3["action_masks"]["management_operational"][3])
            checked += 1
        assert checked > 20, "parity window too short to be meaningful"
        two.close()
        three.close()

    def test_market_and_bypass_untouched(self, synthetic_bundle, tmp_path):  # noqa: F811
        two = make_env(synthetic_bundle, tmp_path, 2, "c")
        three = make_env(synthetic_bundle, tmp_path, 3, "c")
        o2, _ = two.reset()
        o3, _ = three.reset()
        assert np.array_equal(o2["market_features"], o3["market_features"])
        assert np.array_equal(o2["bypass_features"], o3["bypass_features"])
        two.close()
        three.close()


class TestExposureGlobals:
    def test_globals_reach_one_and_a_half_with_three_positions(
        self, synthetic_bundle, tmp_path  # noqa: F811
    ):
        """Divisor stays 2.0: exposure is read in units of legacy capacity."""
        env = make_env(synthetic_bundle, tmp_path, 3)
        obs, _ = env.reset()
        for slot in env.positions:
            slot.is_open = True
            slot.side = 1
            slot.entry_price = float(env.bundle["close"][env.current_index])
        features = env._position_features(env.current_index)
        base = LEGACY_POSITION_SLOTS * PER_SLOT_FEATURE_DIM
        assert features[base + 0] == pytest.approx(1.5)   # open_positions / 2
        assert features[base + 1] == pytest.approx(1.5)   # net exposure / 2
        assert features[base + 2] == pytest.approx(1.5)   # gross exposure / 2
        env.close()

    def test_globals_match_legacy_with_two_positions(self, synthetic_bundle, tmp_path):  # noqa: F811
        two = make_env(synthetic_bundle, tmp_path, 2, "d")
        three = make_env(synthetic_bundle, tmp_path, 3, "d")
        two.reset()
        three.reset()
        for env in (two, three):
            for slot in env.positions[:2]:
                slot.is_open = True
                slot.side = 1
                slot.entry_price = float(env.bundle["close"][env.current_index])
        base = LEGACY_POSITION_SLOTS * PER_SLOT_FEATURE_DIM
        f2 = two._position_features(two.current_index)
        f3 = three._position_features(three.current_index)
        assert np.array_equal(f2[base:base + GLOBAL_POSITION_FEATURE_DIM],
                              f3[base:base + GLOBAL_POSITION_FEATURE_DIM])
        assert f3[base] == pytest.approx(1.0)
        two.close()
        three.close()


class TestCloseSlotThree:
    def test_mask_width_and_gating(self, synthetic_bundle, tmp_path):  # noqa: F811
        env = make_env(synthetic_bundle, tmp_path, 3)
        obs, _ = env.reset()
        mask = obs["action_masks"]["management_operational"]
        assert mask.shape[0] == 4
        assert not mask[1:].any()  # nothing open yet
        env.positions[2].is_open = True
        env.positions[2].side = 1
        env.positions[2].entry_price = float(env.bundle["close"][env.current_index])
        env._invalidate_decision_cache()
        assert bool(env._action_masks()["management_operational"][3])
        env.close()

    def test_close_pos3_actually_closes_slot_three(self, synthetic_bundle, tmp_path):  # noqa: F811
        env = make_env(synthetic_bundle, tmp_path, 3)
        obs, _ = env.reset()
        for _ in range(60):
            obs, _r, term, trunc, _ = env.step(dict(BUY), observation=obs, minimal_info=True)
            if term or trunc:
                pytest.skip("episode ended before three slots filled")
            if all(slot.is_open for slot in env.positions):
                break
        assert all(slot.is_open for slot in env.positions), "could not fill three slots"
        obs, _r, _t, _tr, _ = env.step(
            dict(HOLD, management_operational=3, management_semantic=0),
            observation=obs, minimal_info=True,
        )
        assert not env.positions[2].is_open
        assert env.positions[0].is_open and env.positions[1].is_open
        env.close()

    def test_invalid_close_on_empty_third_slot(self, synthetic_bundle, tmp_path):  # noqa: F811
        env = make_env(synthetic_bundle, tmp_path, 3)
        obs, _ = env.reset()
        obs, _r, _t, _tr, _ = env.step(
            dict(HOLD, management_operational=3, management_semantic=0),
            observation=obs, minimal_info=True,
        )
        reasons = env.last_step_events["invalid_reasons"]
        assert any("empty_slot_3" in reason for reason in reasons), reasons
        env.close()

    def test_action_beyond_slot_count_is_invalid(self, synthetic_bundle, tmp_path):  # noqa: F811
        env = make_env(synthetic_bundle, tmp_path, 2)
        obs, _ = env.reset()
        obs, _r, _t, _tr, _ = env.step(
            dict(HOLD, management_operational=3, management_semantic=0),
            observation=obs, minimal_info=True,
        )
        # With two slots there is no slot 3; the env must not index out of range.
        assert env.positions[0].is_open is False
        env.close()


class TestSnapshotRestore:
    def test_roundtrip_with_three_slots(self, synthetic_bundle, tmp_path):  # noqa: F811
        env = make_env(synthetic_bundle, tmp_path, 3)
        obs, _ = env.reset()
        for _ in range(50):
            obs, _r, term, trunc, _ = env.step(dict(BUY), observation=obs, minimal_info=True)
            if term or trunc:
                break
        snapshot = env.snapshot()
        before = env._position_features(env.current_index).copy()
        open_before = [slot.is_open for slot in env.positions]

        other = make_env(synthetic_bundle, tmp_path, 3, "restore")
        other.reset()
        other.restore(snapshot)
        assert len(other.positions) == 3
        assert [slot.is_open for slot in other.positions] == open_before
        assert np.array_equal(other._position_features(other.current_index), before)
        env.close()
        other.close()

    def test_restore_pads_missing_slots(self, synthetic_bundle, tmp_path):  # noqa: F811
        two = make_env(synthetic_bundle, tmp_path, 2, "pad")
        two.reset()
        snapshot = two.snapshot()
        three = make_env(synthetic_bundle, tmp_path, 3, "pad")
        three.reset()
        three.restore(snapshot)
        assert len(three.positions) == 3
        assert three.positions[2].slot_id == 3
        assert not three.positions[2].is_open
        two.close()
        three.close()


class TestBackwardCompatibility:
    def test_default_is_two_slots(self, synthetic_bundle, tmp_path):  # noqa: F811
        bundle_path, meta_path = synthetic_bundle
        env = RevivalEnv(RevivalConfig(bundle_path=bundle_path, metadata_path=meta_path,
                                       log_dir=str(tmp_path / "default"), metric_checkpoint_steps=()))
        assert env.config.position_slots == 2
        assert env.position_features_dim == 32
        assert len(env.positions) == 2
        obs, _ = env.reset()
        assert obs["action_masks"]["management_operational"].shape[0] == 3
        env.close()
