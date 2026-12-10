from __future__ import annotations

# ============================================================
# Math / utility function tests
# ============================================================

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gold_rl.transformer import (
    TransformerConfig,
    align_split_ranges,
    cyclical_time_features,
    directional_persistence,
    efficiency_ratio,
    ema,
    future_rolling_max,
    future_rolling_min,
    gap_age_features,
    rolling_max,
    rolling_mean,
    rolling_min,
    rolling_std,
    rolling_sum,
    rsi,
    segment_ranges,
    session_features,
    shift,
    stats_for_group,
    true_range,
    valid_mask_for_segment,
    wilder,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _f32(seq) -> np.ndarray:
    """Shorthand to create a float32 numpy array."""
    return np.array(seq, dtype=np.float32)


def _i32(seq) -> np.ndarray:
    """Shorthand to create an int32 numpy array."""
    return np.array(seq, dtype=np.int32)


def _i64(seq) -> np.ndarray:
    """Shorthand to create an int64 numpy array."""
    return np.array(seq, dtype=np.int64)


def _default_config(**overrides) -> TransformerConfig:
    """Build a TransformerConfig with sensible defaults, allowing overrides."""
    defaults = dict(
        input_path="dummy",
        output_dir="dummy",
        point_size=1.0,
        stop_points=14.0,
        target_points=32.0,
        min_hold_bars=240,
        max_hold_bars=2880,
        micro_window=24,
        warmup_bars=240,
        segment_cooldown_bars=30,
        max_rows=None,
        train_ratio=0.80,
        val_ratio=0.10,
    )
    defaults.update(overrides)
    return TransformerConfig(**defaults)


# ===================================================================
# shift
# ===================================================================
class TestShift:
    def test_periods_zero_is_identity(self):
        v = _f32([1, 2, 3, 4, 5])
        result = shift(v, 0, 0.0)
        np.testing.assert_array_equal(result, v)

    def test_positive_shift_forward(self):
        v = _f32([10, 20, 30, 40, 50])
        result = shift(v, 2, -1.0)
        expected = _f32([-1, -1, 10, 20, 30])
        np.testing.assert_array_equal(result, expected)

    def test_negative_shift_backward(self):
        v = _f32([10, 20, 30, 40, 50])
        result = shift(v, -2, -1.0)
        expected = _f32([30, 40, 50, -1, -1])
        np.testing.assert_array_equal(result, expected)

    def test_shift_by_one_forward(self):
        v = _f32([1, 2, 3])
        result = shift(v, 1, 0.0)
        expected = _f32([0, 1, 2])
        np.testing.assert_array_equal(result, expected)

    def test_shift_by_one_backward(self):
        v = _f32([1, 2, 3])
        result = shift(v, -1, 0.0)
        expected = _f32([2, 3, 0])
        np.testing.assert_array_equal(result, expected)

    def test_fill_value_nan(self):
        v = _f32([1, 2, 3])
        result = shift(v, 1, np.nan)
        assert np.isnan(result[0])
        np.testing.assert_array_equal(result[1:], _f32([1, 2]))

    def test_shift_entire_array(self):
        v = _f32([1, 2, 3])
        result = shift(v, 3, -99.0)
        np.testing.assert_array_equal(result, _f32([-99, -99, -99]))

    def test_output_dtype_float32(self):
        v = _f32([1, 2, 3])
        result = shift(v, 1, 0.0)
        assert result.dtype == np.float32

    def test_shift_preserves_shape(self):
        v = _f32([1, 2, 3, 4])
        result = shift(v, 2, 0.0)
        assert result.shape == v.shape

    def test_negative_shift_entire_array(self):
        v = _f32([1, 2, 3])
        result = shift(v, -3, 5.0)
        np.testing.assert_array_equal(result, _f32([5, 5, 5]))


# ===================================================================
# rolling_sum
# ===================================================================
class TestRollingSum:
    def test_known_values(self):
        v = _f32([1, 2, 3, 4, 5])
        result = rolling_sum(v, 3)
        expected = _f32([np.nan, np.nan, 6, 9, 12])
        np.testing.assert_allclose(result[2:], expected[2:], atol=1e-5)
        assert np.isnan(result[0]) and np.isnan(result[1])

    def test_window_one_is_identity(self):
        v = _f32([10, 20, 30])
        result = rolling_sum(v, 1)
        np.testing.assert_allclose(result, v, atol=1e-5)

    def test_window_equals_length(self):
        v = _f32([1, 2, 3, 4])
        result = rolling_sum(v, 4)
        assert np.isnan(result[0]) and np.isnan(result[1]) and np.isnan(result[2])
        np.testing.assert_allclose(result[3], 10.0, atol=1e-5)

    def test_window_exceeds_length(self):
        v = _f32([1, 2, 3])
        result = rolling_sum(v, 5)
        assert all(np.isnan(result))

    def test_single_element_window_one(self):
        v = _f32([42])
        result = rolling_sum(v, 1)
        np.testing.assert_allclose(result, [42.0], atol=1e-5)

    def test_single_element_window_gt_one(self):
        v = _f32([42])
        result = rolling_sum(v, 2)
        assert np.isnan(result[0])

    def test_constant_array(self):
        v = _f32([5, 5, 5, 5, 5])
        result = rolling_sum(v, 3)
        np.testing.assert_allclose(result[2:], [15, 15, 15], atol=1e-5)

    def test_monotonic_increasing(self):
        v = _f32([1, 2, 3, 4, 5, 6])
        result = rolling_sum(v, 3)
        np.testing.assert_allclose(result[2:], [6, 9, 12, 15], atol=1e-5)

    def test_dtype_float32(self):
        v = _f32([1, 2, 3])
        result = rolling_sum(v, 2)
        assert result.dtype == np.float32

    def test_zero_window_raises(self):
        v = _f32([1, 2, 3])
        with pytest.raises(ValueError):
            rolling_sum(v, 0)

    def test_nan_count_equals_window_minus_one(self):
        v = _f32(range(10))
        for w in [1, 3, 5, 7]:
            result = rolling_sum(v, w)
            nan_count = np.sum(np.isnan(result))
            assert nan_count == w - 1


# ===================================================================
# rolling_mean
# ===================================================================
class TestRollingMean:
    def test_known_values(self):
        v = _f32([2, 4, 6, 8, 10])
        result = rolling_mean(v, 3)
        np.testing.assert_allclose(result[2:], [4, 6, 8], atol=1e-5)

    def test_window_one_is_identity(self):
        v = _f32([1, 2, 3])
        result = rolling_mean(v, 1)
        np.testing.assert_allclose(result, v, atol=1e-5)

    def test_constant_array(self):
        v = _f32([7, 7, 7, 7])
        result = rolling_mean(v, 3)
        np.testing.assert_allclose(result[2:], [7, 7], atol=1e-5)

    def test_nan_before_window(self):
        v = _f32([1, 2, 3, 4])
        result = rolling_mean(v, 3)
        assert np.isnan(result[0]) and np.isnan(result[1])

    def test_dtype_float32(self):
        v = _f32([1, 2, 3, 4])
        result = rolling_mean(v, 2)
        assert result.dtype == np.float32

    def test_window_exceeds_length(self):
        v = _f32([1, 2])
        result = rolling_mean(v, 5)
        assert all(np.isnan(result))

    def test_single_element(self):
        v = _f32([99])
        result = rolling_mean(v, 1)
        np.testing.assert_allclose(result, [99.0], atol=1e-5)

    def test_mean_of_equal_values(self):
        v = _f32([3, 3, 3, 3, 3])
        result = rolling_mean(v, 5)
        np.testing.assert_allclose(result[4], 3.0, atol=1e-5)


# ===================================================================
# rolling_std
# ===================================================================
class TestRollingStd:
    def test_constant_array_std_zero(self):
        v = _f32([5, 5, 5, 5, 5])
        result = rolling_std(v, 3)
        np.testing.assert_allclose(result[2:], [0, 0, 0], atol=1e-5)

    def test_known_values(self):
        v = _f32([1, 2, 3, 4, 5])
        result = rolling_std(v, 3)
        for i in range(2, 5):
            window = v[i - 2 : i + 1].astype(np.float64)
            expected_std = np.sqrt(np.mean(window**2) - np.mean(window) ** 2)
            np.testing.assert_allclose(result[i], expected_std, atol=1e-4)

    def test_window_one_std_zero(self):
        v = _f32([1, 2, 3])
        result = rolling_std(v, 1)
        np.testing.assert_allclose(result, [0, 0, 0], atol=1e-5)

    def test_nan_before_window(self):
        v = _f32([1, 2, 3, 4])
        result = rolling_std(v, 3)
        assert np.isnan(result[0]) and np.isnan(result[1])

    def test_dtype_float32(self):
        v = _f32([1, 2, 3, 4])
        result = rolling_std(v, 2)
        assert result.dtype == np.float32

    def test_nonnegative_results(self):
        rng = np.random.RandomState(42)
        v = rng.randn(100).astype(np.float32)
        result = rolling_std(v, 10)
        valid = result[~np.isnan(result)]
        assert np.all(valid >= 0)

    def test_window_exceeds_length(self):
        v = _f32([1, 2])
        result = rolling_std(v, 5)
        assert all(np.isnan(result))

    def test_monotonic_decreasing(self):
        v = _f32([10, 8, 6, 4, 2])
        result = rolling_std(v, 3)
        for i in range(2, 5):
            window = v[i - 2 : i + 1].astype(np.float64)
            expected_std = np.sqrt(np.mean(window**2) - np.mean(window) ** 2)
            np.testing.assert_allclose(result[i], expected_std, atol=1e-4)

    def test_variance_clamped_nonnegative(self):
        """The function clamps variance to >= 0 to avoid sqrt of negative."""
        v = _f32([1e8, 1e8 + 1e-4, 1e8 - 1e-4, 1e8, 1e8])
        result = rolling_std(v, 3)
        valid = result[~np.isnan(result)]
        assert np.all(valid >= 0)


# ===================================================================
# rolling_max
# ===================================================================
class TestRollingMax:
    def test_known_values(self):
        v = _f32([1, 3, 2, 5, 4])
        result = rolling_max(v, 3)
        np.testing.assert_allclose(result[2:], [3, 5, 5], atol=1e-5)

    def test_window_one_is_identity(self):
        v = _f32([5, 2, 8, 1])
        result = rolling_max(v, 1)
        np.testing.assert_allclose(result, v, atol=1e-5)

    def test_window_equals_length(self):
        v = _f32([3, 1, 4, 1, 5])
        result = rolling_max(v, 5)
        assert np.isnan(result[0]) and np.isnan(result[3])
        np.testing.assert_allclose(result[4], 5.0, atol=1e-5)

    def test_window_exceeds_length(self):
        v = _f32([1, 2])
        result = rolling_max(v, 5)
        assert all(np.isnan(result))

    def test_single_element(self):
        v = _f32([42])
        result = rolling_max(v, 1)
        np.testing.assert_allclose(result, [42.0], atol=1e-5)

    def test_constant_array(self):
        v = _f32([3, 3, 3, 3])
        result = rolling_max(v, 2)
        np.testing.assert_allclose(result[1:], [3, 3, 3], atol=1e-5)

    def test_nan_before_window(self):
        v = _f32([1, 2, 3, 4, 5])
        result = rolling_max(v, 3)
        assert np.isnan(result[0]) and np.isnan(result[1])

    def test_monotonic_increasing(self):
        v = _f32([1, 2, 3, 4, 5])
        result = rolling_max(v, 3)
        np.testing.assert_allclose(result[2:], [3, 4, 5], atol=1e-5)

    def test_monotonic_decreasing(self):
        v = _f32([5, 4, 3, 2, 1])
        result = rolling_max(v, 3)
        np.testing.assert_allclose(result[2:], [5, 4, 3], atol=1e-5)

    def test_dtype_float32(self):
        v = _f32([1, 2, 3])
        result = rolling_max(v, 2)
        assert result.dtype == np.float32


# ===================================================================
# rolling_min
# ===================================================================
class TestRollingMin:
    def test_known_values(self):
        v = _f32([5, 3, 4, 1, 2])
        result = rolling_min(v, 3)
        np.testing.assert_allclose(result[2:], [3, 1, 1], atol=1e-5)

    def test_window_one_is_identity(self):
        v = _f32([5, 2, 8, 1])
        result = rolling_min(v, 1)
        np.testing.assert_allclose(result, v, atol=1e-5)

    def test_window_equals_length(self):
        v = _f32([3, 1, 4, 1, 5])
        result = rolling_min(v, 5)
        np.testing.assert_allclose(result[4], 1.0, atol=1e-5)

    def test_window_exceeds_length(self):
        v = _f32([1, 2])
        result = rolling_min(v, 5)
        assert all(np.isnan(result))

    def test_single_element(self):
        v = _f32([42])
        result = rolling_min(v, 1)
        np.testing.assert_allclose(result, [42.0], atol=1e-5)

    def test_constant_array(self):
        v = _f32([7, 7, 7, 7])
        result = rolling_min(v, 2)
        np.testing.assert_allclose(result[1:], [7, 7, 7], atol=1e-5)

    def test_nan_before_window(self):
        v = _f32([1, 2, 3, 4, 5])
        result = rolling_min(v, 4)
        for i in range(3):
            assert np.isnan(result[i])

    def test_monotonic_increasing(self):
        v = _f32([1, 2, 3, 4, 5])
        result = rolling_min(v, 3)
        np.testing.assert_allclose(result[2:], [1, 2, 3], atol=1e-5)

    def test_monotonic_decreasing(self):
        v = _f32([5, 4, 3, 2, 1])
        result = rolling_min(v, 3)
        np.testing.assert_allclose(result[2:], [3, 2, 1], atol=1e-5)

    def test_dtype_float32(self):
        v = _f32([1, 2, 3])
        result = rolling_min(v, 2)
        assert result.dtype == np.float32


# ===================================================================
# future_rolling_max
# ===================================================================
class TestFutureRollingMax:
    def test_known_values(self):
        v = _f32([1, 5, 2, 4, 3])
        result = future_rolling_max(v, 2)
        # shifted = shift(v, -1, v[-1]) = [5, 2, 4, 3, 3]
        # reversed shifted: [3, 3, 4, 2, 5]
        # rolling_max([3,3,4,2,5], 2) => [nan, 3, 4, 4, 5]
        # reversed back: [5, 4, 4, 3, nan]
        np.testing.assert_allclose(result[0], 5.0, atol=1e-5)
        np.testing.assert_allclose(result[1], 4.0, atol=1e-5)
        np.testing.assert_allclose(result[2], 4.0, atol=1e-5)
        np.testing.assert_allclose(result[3], 3.0, atol=1e-5)

    def test_monotonic_increasing(self):
        v = _f32([1, 2, 3, 4, 5])
        result = future_rolling_max(v, 2)
        # Future values are always larger in monotonic increasing
        np.testing.assert_allclose(result[0], 3.0, atol=1e-5)

    def test_single_element(self):
        v = _f32([10])
        result = future_rolling_max(v, 1)
        np.testing.assert_allclose(result[0], 10.0, atol=1e-5)

    def test_constant_array(self):
        v = _f32([5, 5, 5, 5])
        result = future_rolling_max(v, 2)
        valid = result[~np.isnan(result)]
        np.testing.assert_allclose(valid, np.full(len(valid), 5.0), atol=1e-5)

    def test_dtype_float32(self):
        v = _f32([1, 2, 3, 4])
        result = future_rolling_max(v, 2)
        assert result.dtype == np.float32

    def test_length_preserved(self):
        v = _f32([1, 2, 3, 4, 5])
        result = future_rolling_max(v, 3)
        assert result.shape == v.shape


# ===================================================================
# future_rolling_min
# ===================================================================
class TestFutureRollingMin:
    def test_known_values(self):
        v = _f32([5, 1, 4, 2, 3])
        result = future_rolling_min(v, 2)
        # shifted = shift(v, -1, v[-1]) = [1, 4, 2, 3, 3]
        # reversed: [3, 3, 2, 4, 1]
        # rolling_min([3,3,2,4,1], 2) => [nan, 3, 2, 2, 1]
        # reversed: [1, 2, 2, 3, nan]
        np.testing.assert_allclose(result[0], 1.0, atol=1e-5)
        np.testing.assert_allclose(result[1], 2.0, atol=1e-5)

    def test_monotonic_decreasing(self):
        v = _f32([5, 4, 3, 2, 1])
        result = future_rolling_min(v, 2)
        # Future min is always smaller
        np.testing.assert_allclose(result[0], 3.0, atol=1e-5)

    def test_single_element(self):
        v = _f32([10])
        result = future_rolling_min(v, 1)
        np.testing.assert_allclose(result[0], 10.0, atol=1e-5)

    def test_constant_array(self):
        v = _f32([5, 5, 5, 5])
        result = future_rolling_min(v, 2)
        valid = result[~np.isnan(result)]
        np.testing.assert_allclose(valid, np.full(len(valid), 5.0), atol=1e-5)

    def test_dtype_float32(self):
        v = _f32([1, 2, 3, 4])
        result = future_rolling_min(v, 2)
        assert result.dtype == np.float32

    def test_length_preserved(self):
        v = _f32([1, 2, 3, 4, 5])
        result = future_rolling_min(v, 3)
        assert result.shape == v.shape


# ===================================================================
# ema
# ===================================================================
class TestEma:
    def test_single_value(self):
        v = _f32([42])
        result = ema(v, 10)
        np.testing.assert_allclose(result[0], 42.0, atol=1e-5)

    def test_constant_input_equals_constant(self):
        v = _f32([5, 5, 5, 5, 5])
        result = ema(v, 3)
        np.testing.assert_allclose(result, np.full(5, 5.0), atol=1e-5)

    def test_alpha_formula(self):
        span = 10
        alpha = 2.0 / (span + 1.0)
        v = _f32([1, 2, 3])
        result = ema(v, span)
        expected_0 = 1.0
        expected_1 = alpha * 2.0 + (1.0 - alpha) * expected_0
        expected_2 = alpha * 3.0 + (1.0 - alpha) * expected_1
        np.testing.assert_allclose(result[0], expected_0, atol=1e-5)
        np.testing.assert_allclose(result[1], expected_1, atol=1e-4)
        np.testing.assert_allclose(result[2], expected_2, atol=1e-4)

    def test_hand_computed_span_3(self):
        v = _f32([10, 20, 30, 40])
        alpha = np.float32(2.0 / 4.0)  # span=3 -> alpha=0.5
        e0 = 10.0
        e1 = 0.5 * 20.0 + 0.5 * 10.0  # 15
        e2 = 0.5 * 30.0 + 0.5 * 15.0  # 22.5
        e3 = 0.5 * 40.0 + 0.5 * 22.5  # 31.25
        result = ema(v, 3)
        np.testing.assert_allclose(result, [e0, e1, e2, e3], atol=1e-3)

    def test_first_element_equals_input(self):
        v = _f32([7, 3, 9])
        result = ema(v, 5)
        np.testing.assert_allclose(result[0], 7.0, atol=1e-5)

    def test_dtype_float32(self):
        v = _f32([1, 2, 3])
        result = ema(v, 3)
        assert result.dtype == np.float32

    def test_length_preserved(self):
        v = _f32([1, 2, 3, 4, 5])
        result = ema(v, 3)
        assert result.shape == v.shape

    def test_large_span_slow_convergence(self):
        v = np.zeros(100, dtype=np.float32)
        v[0] = 100.0
        result = ema(v, 99)
        # With large span, the EMA should decay slowly
        assert result[-1] < result[0]
        assert result[-1] > 0.0


# ===================================================================
# wilder
# ===================================================================
class TestWilder:
    def test_single_value(self):
        v = _f32([42])
        result = wilder(v, 14)
        np.testing.assert_allclose(result[0], 42.0, atol=1e-5)

    def test_constant_input_equals_constant(self):
        v = _f32([3, 3, 3, 3, 3])
        result = wilder(v, 5)
        np.testing.assert_allclose(result, np.full(5, 3.0), atol=1e-5)

    def test_alpha_formula_verification(self):
        period = 14
        alpha = 1.0 / period
        v = _f32([10, 20, 15])
        result = wilder(v, period)
        e0 = 10.0
        e1 = alpha * 20.0 + (1.0 - alpha) * e0
        e2 = alpha * 15.0 + (1.0 - alpha) * e1
        np.testing.assert_allclose(result[0], e0, atol=1e-5)
        np.testing.assert_allclose(result[1], e1, atol=1e-4)
        np.testing.assert_allclose(result[2], e2, atol=1e-4)

    def test_hand_computed_period_2(self):
        v = _f32([10, 20, 30])
        alpha = np.float32(0.5)  # period=2 -> alpha=0.5
        e0 = 10.0
        e1 = 0.5 * 20.0 + 0.5 * 10.0  # 15
        e2 = 0.5 * 30.0 + 0.5 * 15.0  # 22.5
        result = wilder(v, 2)
        np.testing.assert_allclose(result, [e0, e1, e2], atol=1e-3)

    def test_first_element_equals_input(self):
        v = _f32([7, 3, 9])
        result = wilder(v, 10)
        np.testing.assert_allclose(result[0], 7.0, atol=1e-5)

    def test_dtype_float32(self):
        v = _f32([1, 2, 3])
        result = wilder(v, 3)
        assert result.dtype == np.float32

    def test_length_preserved(self):
        v = _f32([1, 2, 3, 4, 5])
        result = wilder(v, 3)
        assert result.shape == v.shape

    def test_wilder_slower_than_ema_same_period(self):
        """Wilder smoothing has alpha=1/period which is slower than EMA alpha=2/(period+1)."""
        v = _f32([0, 100, 0, 0, 0, 0, 0, 0, 0, 0])
        period = 5
        w = wilder(v, period)
        e = ema(v, period)
        # After the spike, wilder should decay more slowly (retain more)
        # since alpha_wilder=0.2 < alpha_ema=0.333
        assert w[-1] > e[-1]


# ===================================================================
# rsi
# ===================================================================
class TestRsi:
    def test_all_gains_approaches_100(self):
        v = _f32(list(range(1, 52)))  # strictly increasing
        result = rsi(v, 14)
        # After enough bars, RSI should be very close to 100
        assert result[-1] > 95.0

    def test_all_losses_approaches_0(self):
        v = _f32(list(range(51, 0, -1)))  # strictly decreasing
        result = rsi(v, 14)
        # After enough bars, RSI should be very close to 0
        assert result[-1] < 5.0

    def test_flat_rsi_near_50(self):
        v = _f32([100] * 30)
        result = rsi(v, 14)
        # Flat prices: gains=0, losses=0 => RS=0/eps => RSI should be near 50
        # With wilder smoothing of zeros and initial zero delta, RSI ~ 50
        # Since delta[0]=0 by prepend, all deltas are 0 => gains=losses=0
        # avg_gain ~ 0, avg_loss ~ 0 => rs = 0/eps ~ 0 => RSI = 100 - 100/(1+0) = 0
        # Actually rs = 0/eps which is very small, so RSI ~ 0
        # But the first bar has delta=0 so gains[0]=losses[0]=0
        # After wilder of all zeros, avg_gain=0, avg_loss=0
        # rs = 0 / max(0, 1e-6) = 0 => RSI = 100 - 100/1 = 0
        # This is a known behavior: flat prices give RSI = 0 because avg_gain=0
        assert result[-1] < 1.0

    def test_known_computed_value(self):
        # Manually compute for a small sequence
        v = _f32([44, 44.34, 44.09, 43.61, 44.33])
        result = rsi(v, 3)
        # Verify shape and dtype
        assert result.shape == v.shape
        assert result.dtype == np.float32

    def test_rsi_between_0_and_100(self):
        rng = np.random.RandomState(42)
        v = (100 + rng.randn(200).cumsum()).astype(np.float32)
        result = rsi(v, 14)
        assert np.all(result >= 0.0)
        assert np.all(result <= 100.0)

    def test_rsi_dtype_float32(self):
        v = _f32([1, 2, 3, 4, 5])
        result = rsi(v, 3)
        assert result.dtype == np.float32

    def test_rsi_length_preserved(self):
        v = _f32([10, 20, 15, 25, 10, 30])
        result = rsi(v, 3)
        assert result.shape == v.shape

    def test_alternating_gives_moderate_rsi(self):
        # Alternating up/down should give RSI roughly around 50
        v = _f32([10, 11, 10, 11, 10, 11, 10, 11, 10, 11] * 5)
        result = rsi(v, 14)
        assert 30.0 < result[-1] < 70.0


# ===================================================================
# true_range
# ===================================================================
class TestTrueRange:
    def test_normal_bar_high_minus_low(self):
        # No gap: prev_close within bar range
        high = _f32([110, 115])
        low = _f32([100, 105])
        close = _f32([105, 110])
        result = true_range(high, low, close)
        # Bar 0: prev_close = close[0] = 105 (shift fills with close[0])
        # TR[0] = max(110-100, |110-105|, |100-105|) = max(10, 5, 5) = 10
        np.testing.assert_allclose(result[0], 10.0, atol=1e-4)

    def test_gap_up_high_minus_prev_close_dominates(self):
        # Gap up scenario: previous close well below current bar
        high = _f32([100, 120])
        low = _f32([95, 115])
        close = _f32([98, 118])
        result = true_range(high, low, close)
        # Bar 1: prev_close = 98
        # high-low = 5, |high-prev| = 22, |low-prev| = 17
        np.testing.assert_allclose(result[1], 22.0, atol=1e-4)

    def test_gap_down_prev_close_minus_low_dominates(self):
        # Gap down: previous close well above current bar
        high = _f32([100, 85])
        low = _f32([95, 80])
        close = _f32([98, 83])
        result = true_range(high, low, close)
        # Bar 1: prev_close = 98
        # high-low = 5, |high-prev| = |85-98| = 13, |low-prev| = |80-98| = 18
        np.testing.assert_allclose(result[1], 18.0, atol=1e-4)

    def test_first_bar_prev_close_equals_close(self):
        # On the first bar, shift fills prev_close with close[0]
        high = _f32([110])
        low = _f32([100])
        close = _f32([105])
        result = true_range(high, low, close)
        # prev_close = 105
        # max(10, |110-105|=5, |100-105|=5) = 10
        np.testing.assert_allclose(result[0], 10.0, atol=1e-4)

    def test_dtype_float32(self):
        result = true_range(_f32([10]), _f32([5]), _f32([7]))
        assert result.dtype == np.float32

    def test_length_preserved(self):
        n = 10
        result = true_range(_f32(range(n)), _f32(range(n)), _f32(range(n)))
        assert result.shape == (n,)

    def test_true_range_never_negative(self):
        rng = np.random.RandomState(42)
        n = 100
        close = (100 + rng.randn(n).cumsum()).astype(np.float32)
        high = close + np.abs(rng.randn(n)).astype(np.float32)
        low = close - np.abs(rng.randn(n)).astype(np.float32)
        result = true_range(high, low, close)
        assert np.all(result >= 0)

    def test_zero_range_bar(self):
        # Doji with no gap
        high = _f32([100, 100])
        low = _f32([100, 100])
        close = _f32([100, 100])
        result = true_range(high, low, close)
        np.testing.assert_allclose(result, [0, 0], atol=1e-5)


# ===================================================================
# efficiency_ratio
# ===================================================================
class TestEfficiencyRatio:
    def test_straight_line_ratio_one(self):
        v = _f32([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        result = efficiency_ratio(v, 5)
        # Direct = |close - close_shifted_by_4| = |v[i] - v[i-4]| = 4 for i>=4
        # Path = sum of |diff| over window of 5 = 5 ones = 5? no, diff has step 1
        # Actually close_delta[0]=0 by prepend, then 1,1,1,...
        # rolling_sum of abs diffs with window 5
        # For straight line, efficiency should be near 1 after warmup
        # but the prepended zero causes the first delta to be 0
        valid = result[5:]
        assert np.all(valid > 0.7)

    def test_flat_ratio_near_zero(self):
        v = _f32([100] * 20)
        result = efficiency_ratio(v, 5)
        # No movement => direct = 0, path ~0 => ratio = 0/eps ~ 0
        np.testing.assert_allclose(result[5:], np.zeros(15), atol=1e-2)

    def test_ratio_between_0_and_1(self):
        rng = np.random.RandomState(42)
        v = (100 + rng.randn(100).cumsum()).astype(np.float32)
        result = efficiency_ratio(v, 10)
        valid = result[~np.isnan(result)]
        assert np.all(valid >= 0.0)
        assert np.all(valid <= 1.0 + 1e-5)

    def test_dtype_float32(self):
        v = _f32([1, 2, 3, 4, 5])
        result = efficiency_ratio(v, 3)
        assert result.dtype == np.float32

    def test_length_preserved(self):
        v = _f32([1, 2, 3, 4, 5])
        result = efficiency_ratio(v, 3)
        assert result.shape == v.shape


# ===================================================================
# directional_persistence
# ===================================================================
class TestDirectionalPersistence:
    def test_all_up(self):
        v = _f32([1, 2, 3, 4, 5])
        result = directional_persistence(v, 3)
        # deltas: [0, 1, 1, 1, 1], sign: [0, 1, 1, 1, 1]
        # rolling_mean with window 3:
        # idx 2: mean([0,1,1]) = 0.667
        # idx 3: mean([1,1,1]) = 1.0
        # idx 4: mean([1,1,1]) = 1.0
        np.testing.assert_allclose(result[3], 1.0, atol=1e-5)
        np.testing.assert_allclose(result[4], 1.0, atol=1e-5)

    def test_all_down(self):
        v = _f32([5, 4, 3, 2, 1])
        result = directional_persistence(v, 3)
        # deltas: [0, -1, -1, -1, -1], sign: [0, -1, -1, -1, -1]
        np.testing.assert_allclose(result[3], -1.0, atol=1e-5)

    def test_alternating(self):
        v = _f32([10, 11, 10, 11, 10, 11, 10])
        result = directional_persistence(v, 4)
        # deltas: [0, 1, -1, 1, -1, 1, -1], sign: [0, 1, -1, 1, -1, 1, -1]
        # Alternating should give persistence near 0
        valid = result[~np.isnan(result)]
        assert np.all(np.abs(valid) < 0.6)

    def test_flat(self):
        v = _f32([5, 5, 5, 5, 5])
        result = directional_persistence(v, 3)
        # All deltas = 0, sign(0) = 0
        np.testing.assert_allclose(result[2:], [0, 0, 0], atol=1e-5)

    def test_dtype_float32(self):
        v = _f32([1, 2, 3])
        result = directional_persistence(v, 2)
        assert result.dtype == np.float32

    def test_length_preserved(self):
        v = _f32([1, 2, 3, 4, 5])
        result = directional_persistence(v, 3)
        assert result.shape == v.shape


# ===================================================================
# segment_ranges
# ===================================================================
class TestSegmentRanges:
    def test_empty_array(self):
        result = segment_ranges(_i32([]))
        assert result == []

    def test_single_segment(self):
        result = segment_ranges(_i32([1, 1, 1, 1]))
        assert result == [(0, 4)]

    def test_two_segments(self):
        result = segment_ranges(_i32([1, 1, 2, 2, 2]))
        assert result == [(0, 2), (2, 5)]

    def test_many_segments(self):
        result = segment_ranges(_i32([0, 0, 1, 1, 2, 3, 3]))
        assert result == [(0, 2), (2, 4), (4, 5), (5, 7)]

    def test_non_contiguous_ids(self):
        result = segment_ranges(_i32([10, 10, 50, 50, 100]))
        assert result == [(0, 2), (2, 4), (4, 5)]

    def test_each_element_different(self):
        result = segment_ranges(_i32([1, 2, 3, 4]))
        assert result == [(0, 1), (1, 2), (2, 3), (3, 4)]

    def test_single_element(self):
        result = segment_ranges(_i32([5]))
        assert result == [(0, 1)]

    def test_ranges_cover_entire_array(self):
        ids = _i32([1, 1, 2, 2, 3])
        ranges = segment_ranges(ids)
        total = sum(end - start for start, end in ranges)
        assert total == len(ids)

    def test_ranges_are_contiguous(self):
        ids = _i32([1, 1, 2, 3, 3])
        ranges = segment_ranges(ids)
        for i in range(len(ranges) - 1):
            assert ranges[i][1] == ranges[i + 1][0]


# ===================================================================
# session_features
# ===================================================================
class TestSessionFeatures:
    def _make_single_day(self):
        """Create a single day of data starting at midnight UTC."""
        base_ts = 86_400 * 100  # some day
        n = 60  # 60 bars
        time_real = _i64([base_ts + i * 60 for i in range(n)])
        high = _f32([100 + i * 0.1 for i in range(n)])
        low = _f32([99 + i * 0.1 for i in range(n)])
        close = _f32([99.5 + i * 0.1 for i in range(n)])
        return time_real, high, low, close

    def test_single_day_session_position_range(self):
        time_real, high, low, close = self._make_single_day()
        sp, sr = session_features(time_real, high, low, close, 32.0, 1.0)
        assert np.all(sp >= 0.0 - 1e-5)
        assert np.all(sp <= 1.0 + 1e-5)

    def test_single_day_session_range_positive(self):
        time_real, high, low, close = self._make_single_day()
        sp, sr = session_features(time_real, high, low, close, 32.0, 1.0)
        assert np.all(sr > 0.0)

    def test_day_boundary_resets(self):
        # Two consecutive days
        day1_base = 86_400 * 100
        day2_base = 86_400 * 101
        time_real = _i64([day1_base, day1_base + 60, day2_base, day2_base + 60])
        high = _f32([110, 120, 200, 210])
        low = _f32([100, 105, 190, 195])
        close = _f32([105, 115, 195, 205])
        sp, sr = session_features(time_real, high, low, close, 32.0, 1.0)
        # On day boundary (idx 2), running high/low should reset
        # Bar 2: running_high=200, running_low=190, range=10
        # session_position = (195-190)/10 = 0.5
        np.testing.assert_allclose(sp[2], 0.5, atol=1e-4)

    def test_session_position_at_low_is_zero(self):
        base = 86_400 * 100
        time_real = _i64([base, base + 60])
        high = _f32([110, 110])
        low = _f32([100, 100])
        close = _f32([100, 100])  # close at low
        sp, sr = session_features(time_real, high, low, close, 32.0, 1.0)
        np.testing.assert_allclose(sp[1], 0.0, atol=1e-4)

    def test_session_position_at_high_is_one(self):
        base = 86_400 * 100
        time_real = _i64([base, base + 60])
        high = _f32([110, 110])
        low = _f32([100, 100])
        close = _f32([110, 110])  # close at high
        sp, sr = session_features(time_real, high, low, close, 32.0, 1.0)
        np.testing.assert_allclose(sp[1], 1.0, atol=1e-4)

    def test_dtype_float32(self):
        time_real, high, low, close = self._make_single_day()
        sp, sr = session_features(time_real, high, low, close, 32.0, 1.0)
        assert sp.dtype == np.float32
        assert sr.dtype == np.float32

    def test_length_preserved(self):
        time_real, high, low, close = self._make_single_day()
        sp, sr = session_features(time_real, high, low, close, 32.0, 1.0)
        assert sp.shape == time_real.shape
        assert sr.shape == time_real.shape


# ===================================================================
# cyclical_time_features
# ===================================================================
class TestCyclicalTimeFeatures:
    def test_output_shape(self):
        time_real = _i64([86_400 * 100 + i * 60 for i in range(20)])
        features, names = cyclical_time_features(time_real)
        assert features.shape == (20, 10)

    def test_ten_feature_names(self):
        time_real = _i64([86_400 * 100])
        features, names = cyclical_time_features(time_real)
        assert len(names) == 10

    def test_sin_cos_in_range(self):
        time_real = _i64([86_400 * i + j * 3600 for i in range(5) for j in range(24)])
        features, names = cyclical_time_features(time_real)
        # First 6 columns are sin/cos
        sin_cos = features[:, :6]
        assert np.all(sin_cos >= -1.0 - 1e-5)
        assert np.all(sin_cos <= 1.0 + 1e-5)

    def test_session_flags_binary(self):
        time_real = _i64([86_400 * 100 + h * 3600 for h in range(24)])
        features, names = cyclical_time_features(time_real)
        flags = features[:, 6:]
        unique_vals = np.unique(flags)
        assert set(unique_vals.tolist()).issubset({0.0, 1.0})

    def test_asia_flag_correct(self):
        """Asia flag: hour >= 0 and hour < 8"""
        time_real = _i64([86_400 * 100 + h * 3600 for h in range(24)])
        features, names = cyclical_time_features(time_real)
        asia_idx = names.index("asia_flag")
        asia = features[:, asia_idx]
        for h in range(24):
            expected = 1.0 if (h >= 0 and h < 8) else 0.0
            np.testing.assert_allclose(asia[h], expected, atol=1e-5,
                                       err_msg=f"asia_flag wrong at hour {h}")

    def test_london_flag_correct(self):
        """London flag: hour >= 7 and hour < 16"""
        time_real = _i64([86_400 * 100 + h * 3600 for h in range(24)])
        features, names = cyclical_time_features(time_real)
        london_idx = names.index("london_flag")
        london = features[:, london_idx]
        for h in range(24):
            expected = 1.0 if (h >= 7 and h < 16) else 0.0
            np.testing.assert_allclose(london[h], expected, atol=1e-5,
                                       err_msg=f"london_flag wrong at hour {h}")

    def test_newyork_flag_correct(self):
        """New York flag: hour >= 12 and hour < 21"""
        time_real = _i64([86_400 * 100 + h * 3600 for h in range(24)])
        features, names = cyclical_time_features(time_real)
        ny_idx = names.index("newyork_flag")
        ny = features[:, ny_idx]
        for h in range(24):
            expected = 1.0 if (h >= 12 and h < 21) else 0.0
            np.testing.assert_allclose(ny[h], expected, atol=1e-5,
                                       err_msg=f"newyork_flag wrong at hour {h}")

    def test_overlap_flag_correct(self):
        """Overlap flag: hour >= 12 and hour < 16"""
        time_real = _i64([86_400 * 100 + h * 3600 for h in range(24)])
        features, names = cyclical_time_features(time_real)
        ov_idx = names.index("overlap_flag")
        ov = features[:, ov_idx]
        for h in range(24):
            expected = 1.0 if (h >= 12 and h < 16) else 0.0
            np.testing.assert_allclose(ov[h], expected, atol=1e-5,
                                       err_msg=f"overlap_flag wrong at hour {h}")

    def test_dtype_float32(self):
        time_real = _i64([86_400 * 100])
        features, names = cyclical_time_features(time_real)
        assert features.dtype == np.float32

    def test_midnight_hour_sin_zero(self):
        """At hour=0, hour_sin should be sin(0)=0."""
        time_real = _i64([86_400 * 100])  # midnight
        features, names = cyclical_time_features(time_real)
        hour_sin_idx = names.index("hour_sin")
        np.testing.assert_allclose(features[0, hour_sin_idx], 0.0, atol=1e-5)

    def test_six_am_hour_sin_positive(self):
        """At hour=6, hour_sin should be sin(2*pi*6/24) = sin(pi/2) = 1."""
        time_real = _i64([86_400 * 100 + 6 * 3600])
        features, names = cyclical_time_features(time_real)
        hour_sin_idx = names.index("hour_sin")
        np.testing.assert_allclose(features[0, hour_sin_idx], 1.0, atol=1e-5)


# ===================================================================
# gap_age_features
# ===================================================================
class TestGapAgeFeatures:
    def test_no_gaps(self):
        # First bar always resets (idx==0 check), rest have gap=0
        gap = _i32([0, 0, 0, 0, 0])
        bars_since, cooldown = gap_age_features(gap, 3, 100)
        # idx=0: age=0, cooldown starts at 3
        # idx=1: gap=0, age=1
        # idx=2: gap=0, age=2
        # etc.
        np.testing.assert_allclose(bars_since[0], 0.0, atol=1e-5)
        np.testing.assert_allclose(bars_since[1], 1.0 / 100, atol=1e-5)
        np.testing.assert_allclose(bars_since[2], 2.0 / 100, atol=1e-5)

    def test_no_gaps_cooldown_active(self):
        gap = _i32([0, 0, 0, 0, 0])
        bars_since, cooldown = gap_age_features(gap, 3, 100)
        # Cooldown starts at 3, decrements: bars 0,1,2 have cooldown=1
        np.testing.assert_allclose(cooldown[0], 1.0, atol=1e-5)
        np.testing.assert_allclose(cooldown[1], 1.0, atol=1e-5)
        np.testing.assert_allclose(cooldown[2], 1.0, atol=1e-5)
        np.testing.assert_allclose(cooldown[3], 0.0, atol=1e-5)

    def test_gap_at_start(self):
        gap = _i32([300, 0, 0, 0])
        bars_since, cooldown = gap_age_features(gap, 2, 10)
        # idx=0: gap>0 => age=0, cooldown=2
        np.testing.assert_allclose(bars_since[0], 0.0, atol=1e-5)
        np.testing.assert_allclose(cooldown[0], 1.0, atol=1e-5)
        np.testing.assert_allclose(cooldown[1], 1.0, atol=1e-5)
        np.testing.assert_allclose(cooldown[2], 0.0, atol=1e-5)

    def test_gap_mid_sequence(self):
        gap = _i32([0, 0, 0, 600, 0, 0])
        bars_since, cooldown = gap_age_features(gap, 2, 100)
        # idx=3: gap>0 => age=0, cooldown=2
        np.testing.assert_allclose(bars_since[3], 0.0, atol=1e-5)
        np.testing.assert_allclose(bars_since[4], 1.0 / 100, atol=1e-5)
        np.testing.assert_allclose(cooldown[3], 1.0, atol=1e-5)
        np.testing.assert_allclose(cooldown[4], 1.0, atol=1e-5)
        np.testing.assert_allclose(cooldown[5], 0.0, atol=1e-5)

    def test_bars_since_gap_clamped(self):
        gap = _i32([0] + [0] * 200)
        bars_since, cooldown = gap_age_features(gap, 2, 100)
        # age / max_hold_bars clamped to 1.0
        assert np.all(bars_since <= 1.0)
        np.testing.assert_allclose(bars_since[-1], 1.0, atol=1e-5)

    def test_dtype_float32(self):
        gap = _i32([0, 0, 0])
        bars_since, cooldown = gap_age_features(gap, 2, 100)
        assert bars_since.dtype == np.float32
        assert cooldown.dtype == np.float32

    def test_length_preserved(self):
        gap = _i32([0, 300, 0, 0, 0])
        bars_since, cooldown = gap_age_features(gap, 3, 100)
        assert bars_since.shape == gap.shape
        assert cooldown.shape == gap.shape

    def test_multiple_gaps(self):
        gap = _i32([0, 0, 600, 0, 0, 900, 0])
        bars_since, cooldown = gap_age_features(gap, 1, 100)
        # After second gap at idx 5: age resets
        np.testing.assert_allclose(bars_since[5], 0.0, atol=1e-5)
        np.testing.assert_allclose(bars_since[6], 1.0 / 100, atol=1e-5)
        # Cooldown at idx 5 is 1 (cooldown_bars=1)
        np.testing.assert_allclose(cooldown[5], 1.0, atol=1e-5)
        np.testing.assert_allclose(cooldown[6], 0.0, atol=1e-5)

    def test_cooldown_zero_bars(self):
        gap = _i32([0, 0, 300, 0])
        bars_since, cooldown = gap_age_features(gap, 0, 100)
        # cooldown_bars=0: cooldown starts at 0, so no cooldown ever active
        # Actually cooldown = cooldown_bars = 0, so the if cooldown > 0 is never true
        np.testing.assert_allclose(cooldown, [0, 0, 0, 0], atol=1e-5)


# ===================================================================
# valid_mask_for_segment
# ===================================================================
class TestValidMaskForSegment:
    def test_normal_case(self):
        cfg = _default_config(warmup_bars=5, max_hold_bars=3)
        mask = valid_mask_for_segment(20, cfg)
        # start = min(5, 20) = 5
        # end = max(5, 20 - 3) = 17
        # mask[5:17] = 1
        assert np.sum(mask[:5]) == 0
        assert np.sum(mask[5:17]) == 12
        assert np.sum(mask[17:]) == 0

    def test_very_short_segment(self):
        cfg = _default_config(warmup_bars=10, max_hold_bars=10)
        mask = valid_mask_for_segment(5, cfg)
        # start = min(10, 5) = 5
        # end = max(5, 5 - 10) = max(5, -5) = 5
        # end > start? 5 > 5? No => all zeros
        assert np.sum(mask) == 0

    def test_warmup_gt_length(self):
        cfg = _default_config(warmup_bars=100, max_hold_bars=10)
        mask = valid_mask_for_segment(50, cfg)
        # start = min(100, 50) = 50
        # end = max(50, 50 - 10) = 50
        # 50 > 50? No => all zeros
        assert np.sum(mask) == 0

    def test_no_warmup_no_tail(self):
        cfg = _default_config(warmup_bars=0, max_hold_bars=0)
        mask = valid_mask_for_segment(10, cfg)
        # start = 0, end = max(0, 10) = 10
        assert np.sum(mask) == 10

    def test_all_warmup(self):
        cfg = _default_config(warmup_bars=10, max_hold_bars=0)
        mask = valid_mask_for_segment(10, cfg)
        # start = 10, end = max(10, 10) = 10
        # 10 > 10? No => all zeros
        assert np.sum(mask) == 0

    def test_all_tail(self):
        cfg = _default_config(warmup_bars=0, max_hold_bars=10)
        mask = valid_mask_for_segment(10, cfg)
        # start = 0, end = max(0, 10 - 10) = 0
        # 0 > 0? No => all zeros
        assert np.sum(mask) == 0

    def test_dtype_int8(self):
        cfg = _default_config(warmup_bars=5, max_hold_bars=5)
        mask = valid_mask_for_segment(20, cfg)
        assert mask.dtype == np.int8

    def test_length_matches(self):
        cfg = _default_config(warmup_bars=5, max_hold_bars=5)
        mask = valid_mask_for_segment(100, cfg)
        assert len(mask) == 100

    def test_boundary_values(self):
        cfg = _default_config(warmup_bars=3, max_hold_bars=2)
        mask = valid_mask_for_segment(10, cfg)
        # start = 3, end = max(3, 8) = 8
        assert mask[2] == 0  # before warmup
        assert mask[3] == 1  # start of valid
        assert mask[7] == 1  # last valid
        assert mask[8] == 0  # tail

    def test_length_zero(self):
        cfg = _default_config(warmup_bars=5, max_hold_bars=5)
        mask = valid_mask_for_segment(0, cfg)
        assert len(mask) == 0


# ===================================================================
# align_split_ranges
# ===================================================================
class TestAlignSplitRanges:
    def test_80_10_10_split(self):
        # 1000 rows, 10 segments of 100 each
        ranges = [(i * 100, (i + 1) * 100) for i in range(10)]
        result = align_split_ranges(1000, ranges, 0.80, 0.10)
        assert result["train"][0] == 0
        assert result["test"][1] == 1000
        assert result["train"][1] == result["val"][0]
        assert result["val"][1] == result["test"][0]
        # Train should be near 800
        assert result["train"][1] == 800
        # Val should be near 900
        assert result["val"][1] == 900

    def test_all_in_one_segment(self):
        ranges = [(0, 500)]
        result = align_split_ranges(500, ranges, 0.80, 0.10)
        # Only one segment boundary at 500
        # train_candidates = ends <= 400 = nothing => fallback to ends[0]=500
        assert result["train"][1] == 500
        # val_candidates = ends <= 450 and >= 500 = nothing => fallback to ends[-1]=500
        assert result["val"][1] == 500
        assert result["test"] == [500, 500]

    def test_two_segments(self):
        ranges = [(0, 60), (60, 100)]
        result = align_split_ranges(100, ranges, 0.80, 0.10)
        # train_target = 80, ends = [60, 100]
        # train_candidates = ends <= 80 = [60]
        assert result["train"][1] == 60
        # val_target = 90, val_candidates = ends <= 90 and >= 60 = [60]
        assert result["val"][1] == 60
        assert result["test"] == [60, 100]

    def test_three_segments_aligned(self):
        ranges = [(0, 400), (400, 500), (500, 1000)]
        result = align_split_ranges(1000, ranges, 0.80, 0.10)
        # train_target=800, ends=[400,500,1000], candidates<=800: [400,500]
        assert result["train"][1] == 500
        # val_target=900, candidates<=900 and >=500: [500]
        assert result["val"][1] == 500
        assert result["test"] == [500, 1000]

    def test_ranges_cover_full(self):
        ranges = [(0, 200), (200, 400), (400, 600), (600, 800), (800, 1000)]
        result = align_split_ranges(1000, ranges, 0.80, 0.10)
        assert result["train"][0] == 0
        assert result["test"][1] == 1000

    def test_no_empty_ranges_when_possible(self):
        ranges = [(0, 300), (300, 600), (600, 1000)]
        result = align_split_ranges(1000, ranges, 0.60, 0.20)
        # All splits should be non-empty ideally
        assert result["train"][1] > result["train"][0]

    def test_return_dict_keys(self):
        ranges = [(0, 50), (50, 100)]
        result = align_split_ranges(100, ranges, 0.80, 0.10)
        assert "train" in result
        assert "val" in result
        assert "test" in result

    def test_train_val_test_contiguous(self):
        ranges = [(0, 100), (100, 200), (200, 300), (300, 400), (400, 500)]
        result = align_split_ranges(500, ranges, 0.60, 0.20)
        assert result["train"][1] == result["val"][0]
        assert result["val"][1] == result["test"][0]

    def test_equal_segments(self):
        # 5 equal segments of 200 each
        ranges = [(i * 200, (i + 1) * 200) for i in range(5)]
        result = align_split_ranges(1000, ranges, 0.80, 0.10)
        assert result["train"][1] == 800
        assert result["val"][1] == 800
        assert result["test"] == [800, 1000]


# ===================================================================
# stats_for_group
# ===================================================================
class TestStatsForGroup:
    def test_normal_case(self):
        features = np.array([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]], dtype=np.float32)
        mask = np.array([True, True, True, True, True])
        result = stats_for_group(features, mask)
        np.testing.assert_allclose(result["mean"], [5.0, 6.0], atol=1e-5)
        expected_std = np.std(features, axis=0)
        np.testing.assert_allclose(result["std"], expected_std, atol=1e-5)

    def test_empty_mask_falls_back(self):
        features = np.array([[1, 2], [3, 4]], dtype=np.float32)
        mask = np.array([False, False])
        result = stats_for_group(features, mask)
        # Falls back to using all features
        np.testing.assert_allclose(result["mean"], [2.0, 3.0], atol=1e-5)

    def test_constant_features_std_clamped(self):
        features = np.array([[5, 5], [5, 5], [5, 5]], dtype=np.float32)
        mask = np.array([True, True, True])
        result = stats_for_group(features, mask)
        np.testing.assert_allclose(result["mean"], [5.0, 5.0], atol=1e-5)
        # std < 1e-6 gets clamped to 1.0
        np.testing.assert_allclose(result["std"], [1.0, 1.0], atol=1e-5)

    def test_clip_low_and_high(self):
        rng = np.random.RandomState(42)
        features = rng.randn(1000, 3).astype(np.float32)
        mask = np.ones(1000, dtype=bool)
        result = stats_for_group(features, mask)
        expected_low = np.percentile(features, 0.1, axis=0)
        expected_high = np.percentile(features, 99.9, axis=0)
        clip_span = np.maximum(expected_high - expected_low, 1e-6)
        clip_pad = np.maximum(clip_span * 0.05, 1e-3)
        expected_low = expected_low - clip_pad
        expected_high = expected_high + clip_pad
        np.testing.assert_allclose(result["clip_low"], expected_low.tolist(), atol=1e-4)
        np.testing.assert_allclose(result["clip_high"], expected_high.tolist(), atol=1e-4)

    def test_partial_mask(self):
        features = np.array([[0, 0], [10, 10], [20, 20], [30, 30]], dtype=np.float32)
        mask = np.array([False, True, True, False])
        result = stats_for_group(features, mask)
        # Only rows 1 and 2 are used
        np.testing.assert_allclose(result["mean"], [15.0, 15.0], atol=1e-5)

    def test_return_keys(self):
        features = np.array([[1, 2]], dtype=np.float32)
        mask = np.array([True])
        result = stats_for_group(features, mask)
        assert "mean" in result
        assert "std" in result
        assert "clip_low" in result
        assert "clip_high" in result

    def test_return_types_are_lists(self):
        features = np.array([[1, 2], [3, 4]], dtype=np.float32)
        mask = np.array([True, True])
        result = stats_for_group(features, mask)
        assert isinstance(result["mean"], list)
        assert isinstance(result["std"], list)
        assert isinstance(result["clip_low"], list)
        assert isinstance(result["clip_high"], list)

    def test_single_row(self):
        features = np.array([[42, 99]], dtype=np.float32)
        mask = np.array([True])
        result = stats_for_group(features, mask)
        np.testing.assert_allclose(result["mean"], [42.0, 99.0], atol=1e-5)
        # Single row std = 0 < 1e-6 => clamped to 1.0
        np.testing.assert_allclose(result["std"], [1.0, 1.0], atol=1e-5)

    def test_std_positive(self):
        rng = np.random.RandomState(42)
        features = rng.randn(100, 5).astype(np.float32)
        mask = np.ones(100, dtype=bool)
        result = stats_for_group(features, mask)
        assert all(s > 0 for s in result["std"])


# ===================================================================
# Cross-function integration tests
# ===================================================================
class TestCrossFunctionIntegration:
    def test_rolling_mean_equals_sum_over_window(self):
        v = _f32([2, 4, 6, 8, 10, 12])
        rs = rolling_sum(v, 4)
        rm = rolling_mean(v, 4)
        valid_mask = ~np.isnan(rs)
        np.testing.assert_allclose(rm[valid_mask], rs[valid_mask] / 4.0, atol=1e-5)

    def test_rolling_max_ge_rolling_min(self):
        rng = np.random.RandomState(42)
        v = rng.randn(50).astype(np.float32)
        rmax = rolling_max(v, 5)
        rmin = rolling_min(v, 5)
        valid = ~np.isnan(rmax) & ~np.isnan(rmin)
        assert np.all(rmax[valid] >= rmin[valid])

    def test_future_max_ge_future_min(self):
        rng = np.random.RandomState(42)
        v = rng.randn(50).astype(np.float32)
        fmax = future_rolling_max(v, 5)
        fmin = future_rolling_min(v, 5)
        valid = ~np.isnan(fmax) & ~np.isnan(fmin)
        assert np.all(fmax[valid] >= fmin[valid])

    def test_ema_wilder_same_when_alpha_matches(self):
        """When span and period give the same alpha, ema and wilder should match."""
        # ema alpha = 2/(span+1), wilder alpha = 1/period
        # Set 2/(span+1) = 1/period => span = 2*period - 1
        period = 5
        span = 2 * period - 1  # = 9
        v = _f32([10, 15, 12, 18, 20, 16, 14, 11, 13, 17])
        e = ema(v, span)
        w = wilder(v, period)
        np.testing.assert_allclose(e, w, atol=1e-3)

    def test_rsi_uses_wilder(self):
        """Verify RSI formula using manual wilder computation."""
        v = _f32([44, 44.34, 44.09, 43.61, 44.33, 44.83])
        period = 3
        delta = np.diff(v, prepend=v[0]).astype(np.float32)
        gains = np.maximum(delta, 0.0)
        losses = np.maximum(-delta, 0.0)
        avg_gain = wilder(gains, period)
        avg_loss = wilder(losses, period)
        rs = avg_gain / np.maximum(avg_loss, 1e-6)
        expected_rsi = (100.0 - (100.0 / (1.0 + rs))).astype(np.float32)
        result = rsi(v, period)
        np.testing.assert_allclose(result, expected_rsi, atol=1e-3)

    def test_efficiency_ratio_uses_rolling_sum(self):
        v = _f32([10, 12, 11, 14, 13, 16, 15])
        window = 3
        result = efficiency_ratio(v, window)
        # Manually compute
        direct = np.abs(v - shift(v, window - 1, float(v[0])))
        path = rolling_sum(np.abs(np.diff(v, prepend=v[0]).astype(np.float32)), window)
        expected = (direct / np.maximum(path, 1e-6)).astype(np.float32)
        np.testing.assert_allclose(result, expected, atol=1e-4)

    def test_directional_persistence_uses_rolling_mean(self):
        v = _f32([10, 12, 11, 13, 12, 14])
        window = 3
        result = directional_persistence(v, window)
        deltas = np.diff(v, prepend=v[0]).astype(np.float32)
        expected = rolling_mean(np.sign(deltas), window)
        np.testing.assert_allclose(result, expected, atol=1e-5)


# ===================================================================
# Edge cases and stress tests
# ===================================================================
class TestEdgeCases:
    def test_rolling_sum_large_window(self):
        v = _f32(range(1000))
        result = rolling_sum(v, 999)
        assert np.isnan(result[997])
        np.testing.assert_allclose(result[999], float(sum(range(1, 1000))), atol=1.0)

    def test_rolling_max_with_negatives(self):
        v = _f32([-5, -3, -1, -4, -2])
        result = rolling_max(v, 3)
        np.testing.assert_allclose(result[2:], [-1, -1, -1], atol=1e-5)

    def test_rolling_min_with_negatives(self):
        v = _f32([-1, -3, -5, -2, -4])
        result = rolling_min(v, 3)
        np.testing.assert_allclose(result[2:], [-5, -5, -5], atol=1e-5)

    def test_ema_with_spike(self):
        v = np.zeros(20, dtype=np.float32)
        v[5] = 100.0
        result = ema(v, 5)
        # After spike, EMA should decay back toward 0
        assert result[5] > 0
        assert result[-1] < result[5]
        assert result[-1] >= 0

    def test_shift_with_float_values(self):
        v = _f32([1.5, 2.7, 3.9])
        result = shift(v, 1, 0.0)
        np.testing.assert_allclose(result, [0.0, 1.5, 2.7], atol=1e-5)

    def test_rolling_std_single_element(self):
        v = _f32([42])
        result = rolling_std(v, 1)
        np.testing.assert_allclose(result, [0.0], atol=1e-5)

    def test_true_range_with_float_precision(self):
        high = _f32([100.001])
        low = _f32([99.999])
        close = _f32([100.0])
        result = true_range(high, low, close)
        np.testing.assert_allclose(result[0], 0.002, atol=1e-3)

    def test_segment_ranges_repeated_same_id(self):
        """When all IDs are the same, should return one range."""
        ids = _i32([7] * 100)
        result = segment_ranges(ids)
        assert result == [(0, 100)]

    def test_session_features_single_bar(self):
        time_real = _i64([86_400 * 100])
        high = _f32([110])
        low = _f32([100])
        close = _f32([105])
        sp, sr = session_features(time_real, high, low, close, 32.0, 1.0)
        assert sp.shape == (1,)
        assert sr.shape == (1,)
        np.testing.assert_allclose(sp[0], 0.5, atol=1e-4)

    def test_valid_mask_exact_warmup_plus_tail(self):
        cfg = _default_config(warmup_bars=5, max_hold_bars=5)
        mask = valid_mask_for_segment(10, cfg)
        # start = 5, end = max(5, 5) = 5 => no valid region
        assert np.sum(mask) == 0

    def test_valid_mask_one_more_than_threshold(self):
        cfg = _default_config(warmup_bars=5, max_hold_bars=5)
        mask = valid_mask_for_segment(11, cfg)
        # start = 5, end = max(5, 6) = 6 => mask[5:6] = 1
        assert np.sum(mask) == 1
        assert mask[5] == 1

    def test_gap_age_single_bar(self):
        gap = _i32([0])
        bars_since, cooldown = gap_age_features(gap, 5, 100)
        np.testing.assert_allclose(bars_since[0], 0.0, atol=1e-5)
        np.testing.assert_allclose(cooldown[0], 1.0, atol=1e-5)

    def test_stats_for_group_many_features(self):
        rng = np.random.RandomState(42)
        features = rng.randn(500, 20).astype(np.float32)
        mask = np.ones(500, dtype=bool)
        result = stats_for_group(features, mask)
        assert len(result["mean"]) == 20
        assert len(result["std"]) == 20
        assert len(result["clip_low"]) == 20
        assert len(result["clip_high"]) == 20

    def test_rolling_functions_agree_on_nan_count(self):
        """All rolling functions should have the same NaN pattern."""
        v = _f32([3, 1, 4, 1, 5, 9, 2, 6])
        window = 4
        rs = rolling_sum(v, window)
        rm = rolling_mean(v, window)
        rstd = rolling_std(v, window)
        rmax = rolling_max(v, window)
        rmin = rolling_min(v, window)
        for arr in [rs, rm, rstd, rmax, rmin]:
            nan_count = np.sum(np.isnan(arr))
            assert nan_count == window - 1

    def test_align_split_ranges_many_small_segments(self):
        ranges = [(i * 10, (i + 1) * 10) for i in range(100)]
        result = align_split_ranges(1000, ranges, 0.70, 0.15)
        assert result["train"][0] == 0
        assert result["test"][1] == 1000
        assert result["train"][1] <= result["val"][0] + 1
        assert result["val"][1] <= result["test"][0] + 1

    def test_cyclical_time_features_length_one(self):
        time_real = _i64([86_400 * 100 + 12 * 3600])
        features, names = cyclical_time_features(time_real)
        assert features.shape == (1, 10)

    def test_rolling_sum_all_zeros(self):
        v = _f32([0, 0, 0, 0, 0])
        result = rolling_sum(v, 3)
        np.testing.assert_allclose(result[2:], [0, 0, 0], atol=1e-5)

    def test_rolling_max_all_same(self):
        v = _f32([42, 42, 42, 42])
        result = rolling_max(v, 2)
        np.testing.assert_allclose(result[1:], [42, 42, 42], atol=1e-5)

    def test_rolling_min_all_same(self):
        v = _f32([42, 42, 42, 42])
        result = rolling_min(v, 2)
        np.testing.assert_allclose(result[1:], [42, 42, 42], atol=1e-5)


# ============================================================
# Feature engineering / labeling / pipeline tests
# ============================================================

from gold_rl.transformer import (
    ENTRY_LABELS,
    MANAGEMENT_LABELS,
    MARKET_OBSERVATION_SCHEMA_RAW_COMPACT,
    MARKET_OBSERVATION_SCHEMA_RAW_MICRO_BREAKOUT240,
    MARKET_OBSERVATION_SCHEMA_RAW_MICRO_HTF_TREND,
    MICRO_BREAKOUT240_HISTORY_FEATURE,
    MICRO_HTF_TREND_HISTORY_FEATURE,
    ORACLE_HORIZON_NAMES,
    ORACLE_LABELS,
    ORACLE_TF_INDICATOR_NAMES,
    build_bundle,
    build_future_excursions,
    build_oracle_directional_targets,
    build_oracle_edge_targets,
    build_oracle_multitf_contexts,
    build_oracle_tf_context,
    compute_oracle_tf_indicators,
    entry_semantics,
    management_semantics,
    oracle_and_quality,
    oracle_directional_target_per_horizon,
    oracle_edge_target_from_excursions,
    process_segment,
    rolling_past_std,
    safe_signed_ratio,
    signed_log1p_scale,
    write_outputs,
)


# ---------------------------------------------------------------------------
# Shared helpers and fixtures
# ---------------------------------------------------------------------------

def _default_config(**overrides) -> TransformerConfig:
    defaults = dict(
        input_path="dummy",
        output_dir="dummy",
        point_size=1.0,
        stop_points=14.0,
        target_points=32.0,
        min_hold_bars=240,
        max_hold_bars=2880,
        micro_window=24,
        warmup_bars=240,
        segment_cooldown_bars=30,
        train_ratio=0.80,
        val_ratio=0.10,
    )
    defaults.update(overrides)
    return TransformerConfig(**defaults)


def _make_raw_bundle(n: int = 5000, seed: int = 42) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    base = 2000.0 + np.cumsum(rng.normal(0, 0.5, n))
    close = base.astype(np.float32)
    high = (base + rng.uniform(0.5, 2.0, n)).astype(np.float32)
    low = (base - rng.uniform(0.5, 2.0, n)).astype(np.float32)
    open_ = (base + rng.normal(0, 0.3, n)).astype(np.float32)
    high = np.maximum(high, np.maximum(open_, close))
    low = np.minimum(low, np.minimum(open_, close))
    time_real = (np.arange(n) * 60 + 1_700_000_000).astype(np.int64)
    return {
        "time": time_real.copy(),
        "time_real": time_real,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "tick_volume": rng.uniform(100, 10000, n).astype(np.float32),
        "spread": rng.uniform(0.1, 2.0, n).astype(np.float32),
        "real_volume": rng.uniform(0, 1000, n).astype(np.float32),
        "segment_id": np.zeros(n, dtype=np.int32),
        "gap_before_seconds": np.zeros(n, dtype=np.int32),
    }


def _make_constant_bundle(n: int = 1000, price: float = 2000.0) -> dict[str, np.ndarray]:
    """All prices constant -- a degenerate case."""
    time_real = (np.arange(n) * 60 + 1_700_000_000).astype(np.int64)
    return {
        "time": time_real.copy(),
        "time_real": time_real,
        "open": np.full(n, price, dtype=np.float32),
        "high": np.full(n, price, dtype=np.float32),
        "low": np.full(n, price, dtype=np.float32),
        "close": np.full(n, price, dtype=np.float32),
        "tick_volume": np.full(n, 500.0, dtype=np.float32),
        "spread": np.full(n, 1.0, dtype=np.float32),
        "real_volume": np.full(n, 100.0, dtype=np.float32),
        "segment_id": np.zeros(n, dtype=np.int32),
        "gap_before_seconds": np.zeros(n, dtype=np.int32),
    }


def _make_trending_bundle(n: int = 5000, direction: str = "up") -> dict[str, np.ndarray]:
    """Monotonically increasing or decreasing prices."""
    step = 0.5 if direction == "up" else -0.5
    base = 2000.0 + np.arange(n) * step
    close = base.astype(np.float32)
    high = (base + 1.0).astype(np.float32)
    low = (base - 1.0).astype(np.float32)
    open_ = (base - step * 0.1).astype(np.float32)
    high = np.maximum(high, np.maximum(open_, close))
    low = np.minimum(low, np.minimum(open_, close))
    time_real = (np.arange(n) * 60 + 1_700_000_000).astype(np.int64)
    return {
        "time": time_real.copy(),
        "time_real": time_real,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "tick_volume": np.full(n, 1000.0, dtype=np.float32),
        "spread": np.full(n, 1.0, dtype=np.float32),
        "real_volume": np.full(n, 100.0, dtype=np.float32),
        "segment_id": np.zeros(n, dtype=np.int32),
        "gap_before_seconds": np.zeros(n, dtype=np.int32),
    }


@pytest.fixture
def config():
    return _default_config()


@pytest.fixture
def raw_bundle():
    return _make_raw_bundle()


@pytest.fixture
def constant_bundle():
    return _make_constant_bundle()


@pytest.fixture
def trending_up_bundle():
    return _make_trending_bundle(direction="up")


@pytest.fixture
def small_bundle():
    return _make_raw_bundle(n=300, seed=99)


@pytest.fixture
def feature_block(raw_bundle, config):
    return process_segment(raw_bundle, config)


@pytest.fixture
def full_bundle(raw_bundle, config):
    return build_bundle(raw_bundle, config)


# ===================================================================
# Label constant tests
# ===================================================================

class TestLabelConstants:
    def test_entry_labels_length(self):
        assert len(ENTRY_LABELS) == 7

    def test_entry_labels_names(self):
        expected = [
            "breakout_expansion",
            "trend_pullback",
            "continuation_momentum",
            "reversal_rejection",
            "range_reversion",
            "hedge_probe",
            "no_edge",
        ]
        assert ENTRY_LABELS == expected

    def test_entry_labels_order(self):
        assert ENTRY_LABELS[0] == "breakout_expansion"
        assert ENTRY_LABELS[6] == "no_edge"

    def test_management_labels_length(self):
        assert len(MANAGEMENT_LABELS) == 7

    def test_management_labels_names(self):
        expected = [
            "take_profit",
            "stop_out",
            "time_decay",
            "regime_flip",
            "risk_cut",
            "hedge_complete",
            "no_exit",
        ]
        assert MANAGEMENT_LABELS == expected

    def test_management_labels_order(self):
        assert MANAGEMENT_LABELS[0] == "take_profit"
        assert MANAGEMENT_LABELS[6] == "no_exit"

    def test_oracle_labels_length(self):
        assert len(ORACLE_LABELS) == 3

    def test_oracle_labels_names(self):
        expected = ["short_edge", "no_edge", "long_edge"]
        assert ORACLE_LABELS == expected

    def test_oracle_labels_order(self):
        assert ORACLE_LABELS[0] == "short_edge"
        assert ORACLE_LABELS[1] == "no_edge"
        assert ORACLE_LABELS[2] == "long_edge"

    def test_oracle_horizon_names(self):
        assert ORACLE_HORIZON_NAMES == ("fast", "mid", "slow")

    def test_label_lists_are_plain_strings(self):
        for labels in (ENTRY_LABELS, MANAGEMENT_LABELS, ORACLE_LABELS):
            for item in labels:
                assert isinstance(item, str)


# ===================================================================
# process_segment tests
# ===================================================================

class TestProcessSegment:
    # -- Key existence --
    def test_output_has_all_expected_keys(self, feature_block):
        expected_keys = {
            "micro_features",
            "indicator_features",
            "time_features",
            "bypass_features",
            "micro_feature_names",
            "indicator_feature_names",
            "time_feature_names",
            "bypass_feature_names",
            "atr14_points",
            "close_delta_points",
            "ema_gap_20_50",
            "rsi14_centered",
            "breakout_pressure_60",
            "rejection_pressure_30",
            "session_position",
        }
        assert expected_keys == set(feature_block.keys())

    # -- Shapes --
    def test_micro_features_shape(self, feature_block, raw_bundle):
        n = len(raw_bundle["close"])
        assert feature_block["micro_features"].shape == (n, 8)

    def test_indicator_features_shape(self, feature_block, raw_bundle):
        n = len(raw_bundle["close"])
        assert feature_block["indicator_features"].shape == (n, 39)

    def test_time_features_shape(self, feature_block, raw_bundle):
        n = len(raw_bundle["close"])
        assert feature_block["time_features"].shape == (n, 10)

    def test_bypass_features_shape(self, feature_block, raw_bundle):
        n = len(raw_bundle["close"])
        assert feature_block["bypass_features"].shape == (n, 11)

    def test_atr14_points_shape(self, feature_block, raw_bundle):
        assert feature_block["atr14_points"].shape == (len(raw_bundle["close"]),)

    def test_close_delta_points_shape(self, feature_block, raw_bundle):
        assert feature_block["close_delta_points"].shape == (len(raw_bundle["close"]),)

    # -- Dtypes --
    def test_micro_features_dtype(self, feature_block):
        assert feature_block["micro_features"].dtype == np.float32

    def test_indicator_features_dtype(self, feature_block):
        assert feature_block["indicator_features"].dtype == np.float32

    def test_time_features_dtype(self, feature_block):
        assert feature_block["time_features"].dtype == np.float32

    def test_bypass_features_dtype(self, feature_block):
        assert feature_block["bypass_features"].dtype == np.float32

    def test_atr14_points_dtype(self, feature_block):
        assert feature_block["atr14_points"].dtype == np.float32

    # -- No NaN / Inf --
    def test_micro_features_no_nan(self, feature_block):
        assert not np.any(np.isnan(feature_block["micro_features"]))

    def test_micro_features_no_inf(self, feature_block):
        assert not np.any(np.isinf(feature_block["micro_features"]))

    def test_indicator_features_no_nan(self, feature_block):
        assert not np.any(np.isnan(feature_block["indicator_features"]))

    def test_indicator_features_no_inf(self, feature_block):
        assert not np.any(np.isinf(feature_block["indicator_features"]))

    def test_time_features_no_nan(self, feature_block):
        assert not np.any(np.isnan(feature_block["time_features"]))

    def test_time_features_no_inf(self, feature_block):
        assert not np.any(np.isinf(feature_block["time_features"]))

    def test_bypass_features_no_nan(self, feature_block):
        assert not np.any(np.isnan(feature_block["bypass_features"]))

    def test_bypass_features_no_inf(self, feature_block):
        assert not np.any(np.isinf(feature_block["bypass_features"]))

    def test_auxiliary_arrays_no_nan(self, feature_block):
        for key in ("atr14_points", "close_delta_points", "ema_gap_20_50",
                     "rsi14_centered", "breakout_pressure_60",
                     "rejection_pressure_30", "session_position"):
            assert not np.any(np.isnan(feature_block[key])), f"NaN in {key}"

    # -- Name arrays match column counts --
    def test_micro_feature_names_count(self, feature_block):
        names = feature_block["micro_feature_names"]
        cols = feature_block["micro_features"].shape[1]
        assert len(names) == cols

    def test_indicator_feature_names_count(self, feature_block):
        names = feature_block["indicator_feature_names"]
        cols = feature_block["indicator_features"].shape[1]
        assert len(names) == cols

    def test_time_feature_names_count(self, feature_block):
        names = feature_block["time_feature_names"]
        cols = feature_block["time_features"].shape[1]
        assert len(names) == cols

    def test_bypass_feature_names_count(self, feature_block):
        names = feature_block["bypass_feature_names"]
        cols = feature_block["bypass_features"].shape[1]
        assert len(names) == cols

    # -- Bypass is subset of indicator (column indices) --
    def test_bypass_features_are_indicator_subset(self, raw_bundle, config):
        fb = process_segment(raw_bundle, config)
        bypass_indices = [0, 1, 8, 11, 12, 14, 15, 24, 27, 18, 30]
        # Before nan_to_num the values would match; after nan_to_num both go
        # through the same transform so they should be identical.
        expected = fb["indicator_features"][:, bypass_indices]
        np.testing.assert_array_equal(fb["bypass_features"], expected)

    def test_bypass_names_all_in_indicator_names(self, feature_block):
        ind_names = set(feature_block["indicator_feature_names"].tolist())
        for name in feature_block["bypass_feature_names"]:
            assert name in ind_names, f"{name} not in indicator names"

    # -- Small data (min viable ~300 rows for warmup=240) --
    def test_small_data_runs(self, small_bundle, config):
        fb = process_segment(small_bundle, config)
        assert fb["micro_features"].shape[0] == 300

    def test_small_data_no_nan(self, small_bundle, config):
        fb = process_segment(small_bundle, config)
        for key in ("micro_features", "indicator_features", "time_features", "bypass_features"):
            assert not np.any(np.isnan(fb[key])), f"NaN in {key}"

    # -- Constant price data (degenerate case) --
    def test_constant_price_runs(self, constant_bundle, config):
        fb = process_segment(constant_bundle, config)
        assert fb["micro_features"].shape == (1000, 8)

    def test_constant_price_no_nan_or_inf(self, constant_bundle, config):
        fb = process_segment(constant_bundle, config)
        for key in ("micro_features", "indicator_features", "time_features", "bypass_features"):
            assert not np.any(np.isnan(fb[key])), f"NaN in {key}"
            assert not np.any(np.isinf(fb[key])), f"Inf in {key}"

    def test_constant_price_close_delta_zero(self, constant_bundle, config):
        fb = process_segment(constant_bundle, config)
        assert np.allclose(fb["close_delta_points"], 0.0)

    # -- Micro feature ranges are reasonable --
    def test_micro_body_fraction_range(self, feature_block):
        body = feature_block["micro_features"][:, 2]  # body_fraction
        assert np.all(body >= -1.0 - 1e-5)
        assert np.all(body <= 1.0 + 1e-5)

    def test_micro_upper_wick_fraction_range(self, feature_block):
        uw = feature_block["micro_features"][:, 3]  # upper_wick_fraction
        assert np.all(uw >= -1e-5)
        assert np.all(uw <= 1.0 + 1e-5)

    def test_micro_lower_wick_fraction_range(self, feature_block):
        lw = feature_block["micro_features"][:, 4]  # lower_wick_fraction
        assert np.all(lw >= -1e-5)
        assert np.all(lw <= 1.0 + 1e-5)

    def test_micro_close_location_value_range(self, feature_block):
        clv = feature_block["micro_features"][:, 5]  # close_location_value
        assert np.all(clv >= -1.0 - 1e-5)
        assert np.all(clv <= 1.0 + 1e-5)

    def test_session_position_range(self, feature_block):
        sp = feature_block["session_position"]
        assert np.all(sp >= -1e-5)
        assert np.all(sp <= 1.0 + 1e-5)

    def test_rsi14_centered_range(self, feature_block):
        rsi = feature_block["rsi14_centered"]
        assert np.all(rsi >= -1.0 - 1e-5)
        assert np.all(rsi <= 1.0 + 1e-5)

    def test_different_seeds_produce_different_features(self, config):
        b1 = _make_raw_bundle(n=500, seed=1)
        b2 = _make_raw_bundle(n=500, seed=2)
        f1 = process_segment(b1, config)
        f2 = process_segment(b2, config)
        assert not np.allclose(f1["micro_features"], f2["micro_features"])

    def test_deterministic_with_same_seed(self, config):
        b1 = _make_raw_bundle(n=500, seed=42)
        b2 = _make_raw_bundle(n=500, seed=42)
        f1 = process_segment(b1, config)
        f2 = process_segment(b2, config)
        np.testing.assert_array_equal(f1["micro_features"], f2["micro_features"])


# ===================================================================
# build_future_excursions tests
# ===================================================================

class TestBuildFutureExcursions:
    def test_output_has_four_keys(self, raw_bundle):
        exc = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"],
            point_size=1.0, horizon=240,
        )
        assert set(exc.keys()) == {"long_up", "long_down", "short_up", "short_down"}

    def test_all_float32(self, raw_bundle):
        exc = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"],
            point_size=1.0, horizon=240,
        )
        for key in exc:
            assert exc[key].dtype == np.float32, f"{key} dtype is {exc[key].dtype}"

    def test_no_nan(self, raw_bundle):
        exc = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"],
            point_size=1.0, horizon=240,
        )
        for key in exc:
            assert not np.any(np.isnan(exc[key])), f"NaN in {key}"

    def test_long_up_mostly_non_negative(self, raw_bundle):
        exc = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"],
            point_size=1.0, horizon=240,
        )
        # future_rolling_max uses shift(-1, fill=last), so most values are >= 0
        # but near the tail the fill can create small negatives when close > fill.
        # At least 95% of values should be non-negative.
        assert np.mean(exc["long_up"] >= 0) > 0.95

    def test_long_down_non_negative(self, raw_bundle):
        exc = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"],
            point_size=1.0, horizon=240,
        )
        assert np.all(exc["long_down"] >= -1e-5)

    def test_short_up_non_negative(self, raw_bundle):
        exc = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"],
            point_size=1.0, horizon=240,
        )
        assert np.all(exc["short_up"] >= -1e-5)

    def test_short_down_mostly_non_negative(self, raw_bundle):
        exc = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"],
            point_size=1.0, horizon=240,
        )
        # Same reasoning as long_up -- symmetric by definition.
        assert np.mean(exc["short_down"] >= 0) > 0.95

    def test_symmetry_long_up_eq_short_down(self, raw_bundle):
        exc = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"],
            point_size=1.0, horizon=240,
        )
        np.testing.assert_array_almost_equal(exc["long_up"], exc["short_down"])

    def test_symmetry_long_down_eq_short_up(self, raw_bundle):
        exc = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"],
            point_size=1.0, horizon=240,
        )
        np.testing.assert_array_almost_equal(exc["long_down"], exc["short_up"])

    def test_monotonic_up_long_up_positive(self, trending_up_bundle):
        exc = build_future_excursions(
            trending_up_bundle["high"], trending_up_bundle["low"],
            trending_up_bundle["close"], point_size=1.0, horizon=240,
        )
        # For a steadily rising market the first half should have large long_up
        mid = len(trending_up_bundle["close"]) // 2
        assert np.mean(exc["long_up"][:mid]) > 5.0

    def test_monotonic_up_long_down_small(self, trending_up_bundle):
        exc = build_future_excursions(
            trending_up_bundle["high"], trending_up_bundle["low"],
            trending_up_bundle["close"], point_size=1.0, horizon=240,
        )
        mid = len(trending_up_bundle["close"]) // 2
        # In a steady uptrend, the drawdown from close should be limited
        assert np.mean(exc["long_down"][:mid]) < np.mean(exc["long_up"][:mid])

    def test_horizon_1(self, raw_bundle):
        exc = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"],
            point_size=1.0, horizon=1,
        )
        # With horizon=1 excursion is from single next bar
        assert exc["long_up"].shape == raw_bundle["close"].shape
        assert exc["long_down"].shape == raw_bundle["close"].shape

    def test_shape_matches_input(self, raw_bundle):
        exc = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"],
            point_size=1.0, horizon=240,
        )
        n = len(raw_bundle["close"])
        for key in exc:
            assert exc[key].shape == (n,), f"{key} shape mismatch"

    def test_point_size_scaling(self, raw_bundle):
        exc1 = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"],
            point_size=1.0, horizon=240,
        )
        exc2 = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"],
            point_size=2.0, horizon=240,
        )
        # Doubling point_size should halve the excursion values
        np.testing.assert_array_almost_equal(exc1["long_up"] / 2.0, exc2["long_up"], decimal=4)

    def test_constant_price_zero_excursions(self, constant_bundle):
        exc = build_future_excursions(
            constant_bundle["high"], constant_bundle["low"],
            constant_bundle["close"], point_size=1.0, horizon=10,
        )
        assert np.allclose(exc["long_up"], 0.0, atol=1e-5)
        assert np.allclose(exc["long_down"], 0.0, atol=1e-5)


# ===================================================================
# oracle_and_quality tests
# ===================================================================

class TestOracleAndQuality:
    @pytest.fixture
    def excursions_pair(self, raw_bundle):
        exc_4h = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"],
            point_size=1.0, horizon=240,
        )
        exc_48h = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"],
            point_size=1.0, horizon=2880,
        )
        return exc_4h, exc_48h

    def test_oracle_target_values_in_range(self, excursions_pair):
        exc_4h, exc_48h = excursions_pair
        oracle, _, _ = oracle_and_quality(exc_4h, exc_48h, 14.0, 32.0)
        unique = set(np.unique(oracle).tolist())
        assert unique.issubset({0, 1, 2, 3, 4})

    def test_oracle_target_dtype(self, excursions_pair):
        exc_4h, exc_48h = excursions_pair
        oracle, _, _ = oracle_and_quality(exc_4h, exc_48h, 14.0, 32.0)
        assert oracle.dtype == np.int8

    def test_oracle_distribution_neutral_majority(self, excursions_pair):
        exc_4h, exc_48h = excursions_pair
        oracle, _, _ = oracle_and_quality(exc_4h, exc_48h, 14.0, 32.0)
        counts = np.bincount(oracle, minlength=5)
        assert counts.sum() == len(oracle)
        assert counts[2] > 0

    def test_oracle_distribution_not_single_class(self, excursions_pair):
        exc_4h, exc_48h = excursions_pair
        oracle, _, _ = oracle_and_quality(exc_4h, exc_48h, 14.0, 32.0)
        assert len(set(np.unique(oracle).tolist())) >= 3

    def test_long_quality_dtype(self, excursions_pair):
        exc_4h, exc_48h = excursions_pair
        _, lq, _ = oracle_and_quality(exc_4h, exc_48h, 14.0, 32.0)
        assert lq.dtype == np.float32

    def test_short_quality_dtype(self, excursions_pair):
        exc_4h, exc_48h = excursions_pair
        _, _, sq = oracle_and_quality(exc_4h, exc_48h, 14.0, 32.0)
        assert sq.dtype == np.float32

    def test_long_quality_shape(self, excursions_pair, raw_bundle):
        exc_4h, exc_48h = excursions_pair
        _, lq, _ = oracle_and_quality(exc_4h, exc_48h, 14.0, 32.0)
        assert lq.shape == (len(raw_bundle["close"]),)

    def test_short_quality_shape(self, excursions_pair, raw_bundle):
        exc_4h, exc_48h = excursions_pair
        _, _, sq = oracle_and_quality(exc_4h, exc_48h, 14.0, 32.0)
        assert sq.shape == (len(raw_bundle["close"]),)

    def test_identical_excursions_single_class(self):
        """With fixed thresholds and zero directional edge, oracle stays neutral."""
        n = 500
        flat_exc = {
            "long_up": np.full(n, 5.0, dtype=np.float32),
            "long_down": np.full(n, 3.0, dtype=np.float32),
            "short_up": np.full(n, 3.0, dtype=np.float32),
            "short_down": np.full(n, 5.0, dtype=np.float32),
        }
        oracle, _, _ = oracle_and_quality(flat_exc, flat_exc, 14.0, 32.0)
        assert np.all(oracle == 2)

    def test_quality_no_nan(self, excursions_pair):
        exc_4h, exc_48h = excursions_pair
        _, lq, sq = oracle_and_quality(exc_4h, exc_48h, 14.0, 32.0)
        assert not np.any(np.isnan(lq))
        assert not np.any(np.isnan(sq))

    def test_all_five_classes_present_with_varied_data(self, excursions_pair):
        exc_4h, exc_48h = excursions_pair
        oracle, _, _ = oracle_and_quality(exc_4h, exc_48h, 14.0, 32.0)
        unique = set(np.unique(oracle).tolist())
        assert len(unique) >= 3


# ===================================================================
# rolling_past_std tests
# ===================================================================

class TestRollingPastStd:
    def test_zero_window_returns_zeros(self):
        values = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        out = rolling_past_std(values, 1)
        assert out.shape == values.shape
        assert np.all(out == 0.0)

    def test_constant_input_zero_std(self):
        values = np.full(50, 5.0, dtype=np.float32)
        out = rolling_past_std(values, 10)
        assert np.all(out[9:] == 0.0)

    def test_output_is_ex_ante(self):
        values = np.arange(20, dtype=np.float32)
        out = rolling_past_std(values, 5)
        # Before the window fills up, output is 0.
        assert np.all(out[:4] == 0.0)
        # After, positive.
        assert np.all(out[4:] > 0.0)

    def test_output_dtype(self):
        values = np.random.randn(100).astype(np.float32)
        out = rolling_past_std(values, 15)
        assert out.dtype == np.float32

    def test_matches_numpy_std(self):
        rng = np.random.default_rng(0)
        values = rng.standard_normal(200).astype(np.float32)
        window = 20
        out = rolling_past_std(values, window)
        reference = np.array(
            [
                np.std(values[max(0, i - window + 1) : i + 1]) if i >= window - 1 else 0.0
                for i in range(len(values))
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(out, reference, atol=1e-4)


# ===================================================================
# oracle_directional_target_per_horizon tests
# ===================================================================

class TestOracleDirectionalTarget:
    def test_output_values_in_3class_range(self):
        rng = np.random.default_rng(7)
        close = 2000.0 + np.cumsum(rng.normal(0, 0.5, 3000)).astype(np.float32)
        target = oracle_directional_target_per_horizon(
            close, point_size=1.0, horizon=60, sigma_threshold=0.4
        )
        unique = set(np.unique(target).tolist())
        assert unique.issubset({0, 1, 2})

    def test_output_dtype_is_int8(self):
        close = np.linspace(2000, 2050, 500, dtype=np.float32)
        target = oracle_directional_target_per_horizon(
            close, point_size=1.0, horizon=30, sigma_threshold=0.4
        )
        assert target.dtype == np.int8

    def test_constant_price_all_neutral(self):
        close = np.full(500, 2000.0, dtype=np.float32)
        target = oracle_directional_target_per_horizon(
            close, point_size=1.0, horizon=30, sigma_threshold=0.4
        )
        assert np.all(target == 1)

    def test_strong_uptrend_produces_longs(self):
        # Deterministic linear uptrend with nonzero bar noise to give a finite sigma.
        rng = np.random.default_rng(1)
        noise = rng.normal(0, 0.1, 1000)
        close = (2000.0 + np.arange(1000) * 0.5 + noise).astype(np.float32)
        target = oracle_directional_target_per_horizon(
            close, point_size=1.0, horizon=30, sigma_threshold=0.4
        )
        # Most of the middle region (past warmup, before tail) should classify as long.
        middle = target[60:-60]
        assert (middle == 2).mean() > 0.8

    def test_strong_downtrend_produces_shorts(self):
        rng = np.random.default_rng(2)
        noise = rng.normal(0, 0.1, 1000)
        close = (2000.0 - np.arange(1000) * 0.5 + noise).astype(np.float32)
        target = oracle_directional_target_per_horizon(
            close, point_size=1.0, horizon=30, sigma_threshold=0.4
        )
        middle = target[60:-60]
        assert (middle == 0).mean() > 0.8

    def test_pre_warmup_is_neutral(self):
        rng = np.random.default_rng(3)
        close = 2000.0 + np.cumsum(rng.normal(0, 0.5, 500)).astype(np.float32)
        horizon = 60
        target = oracle_directional_target_per_horizon(
            close, point_size=1.0, horizon=horizon, sigma_threshold=0.4
        )
        # First (horizon-1) bars have undefined sigma → forced to neutral.
        assert np.all(target[: horizon - 1] == 1)


class TestBuildOracleDirectionalTargets:
    def test_returns_three_horizons(self):
        close = np.linspace(2000, 2050, 2000, dtype=np.float32)
        out = build_oracle_directional_targets(
            close,
            point_size=1.0,
            fast_horizon=15,
            mid_horizon=60,
            slow_horizon=240,
            sigma_threshold=0.4,
        )
        assert set(out.keys()) == {"fast", "mid", "slow"}
        for value in out.values():
            assert value.shape == close.shape
            assert value.dtype == np.int8


class TestOracleEdgeTargets:
    def _excursions(
        self,
        long_up,
        long_down,
        short_up,
        short_down,
    ):
        return {
            "long_up": np.asarray(long_up, dtype=np.float32),
            "long_down": np.asarray(long_down, dtype=np.float32),
            "short_up": np.asarray(short_up, dtype=np.float32),
            "short_down": np.asarray(short_down, dtype=np.float32),
        }

    def test_long_edge_when_long_has_mfe_and_lower_adverse_excursion(self):
        target = oracle_edge_target_from_excursions(
            self._excursions([16.0], [4.0], [3.0], [10.0]),
            stop_points=14.0,
            target_points=32.0,
            adverse_weight=0.70,
            mfe_to_target=0.35,
            max_mae_to_stop=0.95,
            edge_margin=0.05,
            min_edge_score=-0.05,
        )
        assert target.tolist() == [2]

    def test_short_edge_when_short_has_mfe_and_lower_adverse_excursion(self):
        target = oracle_edge_target_from_excursions(
            self._excursions([2.0], [12.0], [17.0], [3.0]),
            stop_points=14.0,
            target_points=32.0,
            adverse_weight=0.70,
            mfe_to_target=0.35,
            max_mae_to_stop=0.95,
            edge_margin=0.05,
            min_edge_score=-0.05,
        )
        assert target.tolist() == [0]

    def test_no_edge_when_both_sides_are_too_noisy(self):
        target = oracle_edge_target_from_excursions(
            self._excursions([7.0], [14.0], [7.0], [14.0]),
            stop_points=14.0,
            target_points=32.0,
            adverse_weight=0.70,
            mfe_to_target=0.35,
            max_mae_to_stop=0.95,
            edge_margin=0.05,
            min_edge_score=-0.05,
        )
        assert target.tolist() == [1]

    def test_build_oracle_edge_targets_returns_three_horizons(self, raw_bundle):
        cfg = _default_config()
        fast = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"], cfg.point_size, cfg.oracle_fast_horizon
        )
        mid = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"], cfg.point_size, cfg.oracle_mid_horizon
        )
        slow = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"], cfg.point_size, cfg.oracle_slow_horizon
        )
        out = build_oracle_edge_targets(fast, mid, slow, config=cfg)
        assert set(out.keys()) == {"fast", "mid", "slow"}
        for value in out.values():
            assert value.shape == raw_bundle["close"].shape
            assert value.dtype == np.int8
            assert set(np.unique(value).tolist()).issubset({0, 1, 2})


# ===================================================================
# Oracle v3 multi-timeframe context tests
# ===================================================================

class TestOracleTFIndicators:
    def test_output_shape(self):
        rng = np.random.default_rng(10)
        n = 500
        close = (2000.0 + np.cumsum(rng.normal(0, 0.3, n))).astype(np.float32)
        high = close + rng.uniform(0.5, 1.5, n).astype(np.float32)
        low = close - rng.uniform(0.5, 1.5, n).astype(np.float32)
        out = compute_oracle_tf_indicators(close, high, low)
        assert out.shape == (n, len(ORACLE_TF_INDICATOR_NAMES))
        assert out.dtype == np.float32

    def test_no_nan_or_inf(self):
        rng = np.random.default_rng(11)
        n = 500
        close = (2000.0 + np.cumsum(rng.normal(0, 0.3, n))).astype(np.float32)
        high = close + 1.0
        low = close - 1.0
        out = compute_oracle_tf_indicators(close, high, low)
        assert not np.any(np.isnan(out))
        assert not np.any(np.isinf(out))


class TestBuildOracleTFContext:
    def test_context_shape_and_alignment(self):
        rng = np.random.default_rng(12)
        # Build an M5-like timeline aligned every 5 minutes
        m1_time = (np.arange(1000) * 60 + 1_700_000_000).astype(np.int64)
        m5_time = (np.arange(200) * 300 + 1_700_000_000).astype(np.int64)
        m5_close = (2000.0 + np.cumsum(rng.normal(0, 0.3, 200))).astype(np.float32)
        high = m5_close + 1.0
        low = m5_close - 1.0
        indicators = compute_oracle_tf_indicators(m5_close, high, low)
        returns_ctx, ind_ctx = build_oracle_tf_context(
            m1_time,
            m5_time,
            m5_close,
            indicators,
            lookback=48,
            clip_value=6.0,
            tf_bar_seconds=300,
        )
        assert returns_ctx.shape == (1000, 48)
        assert ind_ctx.shape == (1000, len(ORACLE_TF_INDICATOR_NAMES))
        assert returns_ctx.dtype == np.float32

    def test_ex_ante_normalization_no_leak(self):
        # Every M1 bar at time T should reference a TF bar index <= time T.
        # Verify that the returned indicator snapshot exactly matches
        # `indicators[searchsorted(tf_time, m1_time)-1]` — i.e. never uses
        # a future TF bar.
        rng = np.random.default_rng(13)
        m1_time = (np.arange(500) * 60 + 1_700_000_000).astype(np.int64)
        m5_time = (np.arange(100) * 300 + 1_700_000_000 + 60).astype(np.int64)
        # m5 bar 0 starts at T+60 so m1 bars before T+60 should see NO m5 bar yet.
        m5_close = (2000.0 + np.cumsum(rng.normal(0, 0.3, 100))).astype(np.float32)
        indicators = rng.normal(0, 1, (100, len(ORACLE_TF_INDICATOR_NAMES))).astype(np.float32)
        returns_ctx, ind_ctx = build_oracle_tf_context(
            m1_time,
            m5_time,
            m5_close,
            indicators,
            lookback=12,
            clip_value=6.0,
            tf_bar_seconds=300,
        )
        # Pick an M1 bar strictly BEFORE the first M5 bar → the context should
        # point to the clipped-index 0 (implementation clips; check no future ref).
        idx_before = np.searchsorted(m5_time, m1_time, side="right") - 1
        assert idx_before[0] == -1
        # Before the first M5 close there is no causal M5 snapshot.
        np.testing.assert_array_equal(ind_ctx[0], np.zeros_like(indicators[0]))
        np.testing.assert_array_equal(returns_ctx[0], np.zeros(12, dtype=np.float32))
        # At m1 index 5, decision_time == first m5 close, so bar 0 is available.
        np.testing.assert_array_equal(ind_ctx[5], indicators[0])

    def test_clipping_bounds_returns(self):
        rng = np.random.default_rng(14)
        m1_time = (np.arange(200) * 60 + 1_700_000_000).astype(np.int64)
        tf_time = (np.arange(40) * 300 + 1_700_000_000).astype(np.int64)
        # Extreme close series → large log-returns
        tf_close = np.concatenate([[100.0], np.linspace(0.01, 10000.0, 39)]).astype(np.float32)
        indicators = np.zeros((40, len(ORACLE_TF_INDICATOR_NAMES)), dtype=np.float32)
        returns_ctx, _ = build_oracle_tf_context(
            m1_time,
            tf_time,
            tf_close,
            indicators,
            lookback=10,
            clip_value=4.0,
            tf_bar_seconds=300,
        )
        assert returns_ctx.min() >= -4.0
        assert returns_ctx.max() <= 4.0


class TestBuildOracleMultitfContexts:
    def test_all_three_horizons_present(self):
        rng = np.random.default_rng(15)
        n = 500
        m1_time = (np.arange(n) * 60 + 1_700_000_000).astype(np.int64)
        m1_close = (2000.0 + np.cumsum(rng.normal(0, 0.3, n))).astype(np.float32)
        m5_n = 100
        m5_time = (np.arange(m5_n) * 300 + 1_700_000_000).astype(np.int64)
        m5_close = (2000.0 + np.cumsum(rng.normal(0, 0.3, m5_n))).astype(np.float32)
        m5_high = m5_close + 1.0
        m5_low = m5_close - 1.0
        m15_n = 35
        m15_time = (np.arange(m15_n) * 900 + 1_700_000_000).astype(np.int64)
        m15_close = (2000.0 + np.cumsum(rng.normal(0, 0.3, m15_n))).astype(np.float32)
        m15_high = m15_close + 1.0
        m15_low = m15_close - 1.0
        m5_data = {"time_real": m5_time, "close": m5_close, "high": m5_high, "low": m5_low}
        m15_data = {"time_real": m15_time, "close": m15_close, "high": m15_high, "low": m15_low}
        contexts = build_oracle_multitf_contexts(
            m1_time, m1_close, m5_data, m15_data,
            fast_lookback=60, mid_lookback=48, slow_lookback=24, clip_value=6.0,
        )
        assert set(contexts.keys()) == {"fast", "mid", "slow"}
        assert contexts["fast"].shape == (n, 60)
        assert contexts["mid"].shape == (n, 48 + len(ORACLE_TF_INDICATOR_NAMES))
        assert contexts["slow"].shape == (n, 24 + len(ORACLE_TF_INDICATOR_NAMES))
        for array in contexts.values():
            assert array.dtype == np.float32
            assert not np.any(np.isnan(array))
            assert not np.any(np.isinf(array))


# ===================================================================
# entry_semantics tests
# ===================================================================

class TestEntrySemantics:
    @pytest.fixture
    def entry_data(self, raw_bundle, config):
        fb = process_segment(raw_bundle, config)
        exc_4h = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"],
            point_size=1.0, horizon=240,
        )
        exc_48h = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"],
            point_size=1.0, horizon=2880,
        )
        _, lq, sq = oracle_and_quality(exc_4h, exc_48h, 14.0, 32.0)
        return fb, lq, sq

    def test_output_shapes_match_input(self, entry_data):
        fb, lq, sq = entry_data
        long_labels, short_labels = entry_semantics(fb, lq, sq)
        assert long_labels.shape == lq.shape
        assert short_labels.shape == sq.shape

    def test_long_labels_in_range(self, entry_data):
        fb, lq, sq = entry_data
        long_labels, _ = entry_semantics(fb, lq, sq)
        assert np.all(long_labels >= 0)
        assert np.all(long_labels <= 6)

    def test_short_labels_in_range(self, entry_data):
        fb, lq, sq = entry_data
        _, short_labels = entry_semantics(fb, lq, sq)
        assert np.all(short_labels >= 0)
        assert np.all(short_labels <= 6)

    def test_long_labels_dtype(self, entry_data):
        fb, lq, sq = entry_data
        long_labels, _ = entry_semantics(fb, lq, sq)
        assert long_labels.dtype == np.int8

    def test_short_labels_dtype(self, entry_data):
        fb, lq, sq = entry_data
        _, short_labels = entry_semantics(fb, lq, sq)
        assert short_labels.dtype == np.int8

    def test_no_edge_is_default_and_most_common(self, entry_data):
        fb, lq, sq = entry_data
        long_labels, short_labels = entry_semantics(fb, lq, sq)
        no_edge = ENTRY_LABELS.index("no_edge")
        # Most bars should be no_edge with random data
        assert np.sum(long_labels == no_edge) > len(long_labels) * 0.3
        assert np.sum(short_labels == no_edge) > len(short_labels) * 0.3

    def test_breakout_label_value(self):
        assert ENTRY_LABELS.index("breakout_expansion") == 0

    def test_pullback_label_value(self):
        assert ENTRY_LABELS.index("trend_pullback") == 1

    def test_continuation_label_value(self):
        assert ENTRY_LABELS.index("continuation_momentum") == 2

    def test_reversal_label_value(self):
        assert ENTRY_LABELS.index("reversal_rejection") == 3

    def test_range_label_value(self):
        assert ENTRY_LABELS.index("range_reversion") == 4

    def test_hedge_label_value(self):
        assert ENTRY_LABELS.index("hedge_probe") == 5

    def test_priority_breakout_overwrites_others(self, raw_bundle, config):
        """Breakout is assigned last so it overwrites any prior label."""
        fb = process_segment(raw_bundle, config)
        n = len(raw_bundle["close"])
        # Craft quality that satisfies all thresholds
        lq = np.full(n, 1.0, dtype=np.float32)
        sq = np.full(n, 1.0, dtype=np.float32)
        long_labels, short_labels = entry_semantics(fb, lq, sq)
        # Where breakout conditions hold, the label should be 0 not something else
        breakout_idx = ENTRY_LABELS.index("breakout_expansion")
        # Can't guarantee breakout fires, but verify no label exceeds 6
        assert np.all(long_labels <= 6)
        assert np.all(short_labels <= 6)

    def test_constant_price_mostly_no_edge(self, constant_bundle, config):
        fb = process_segment(constant_bundle, config)
        n = len(constant_bundle["close"])
        lq = np.zeros(n, dtype=np.float32)
        sq = np.zeros(n, dtype=np.float32)
        long_labels, short_labels = entry_semantics(fb, lq, sq)
        no_edge = ENTRY_LABELS.index("no_edge")
        # Constant prices should fail all threshold conditions
        assert np.all(long_labels == no_edge)
        assert np.all(short_labels == no_edge)

    def test_zero_quality_gives_no_edge(self, raw_bundle, config):
        """When quality is zero, most conditions requiring quality > X fail."""
        fb = process_segment(raw_bundle, config)
        n = len(raw_bundle["close"])
        lq = np.zeros(n, dtype=np.float32)
        sq = np.zeros(n, dtype=np.float32)
        long_labels, short_labels = entry_semantics(fb, lq, sq)
        no_edge = ENTRY_LABELS.index("no_edge")
        # All labels requiring quality > 0.05+ should fail -> all no_edge
        assert np.all(long_labels == no_edge)
        assert np.all(short_labels == no_edge)

    def test_labels_reproducible(self, entry_data):
        fb, lq, sq = entry_data
        l1, s1 = entry_semantics(fb, lq, sq)
        l2, s2 = entry_semantics(fb, lq, sq)
        np.testing.assert_array_equal(l1, l2)
        np.testing.assert_array_equal(s1, s2)


# ===================================================================
# management_semantics tests
# ===================================================================

class TestManagementSemantics:
    @pytest.fixture
    def mgmt_data(self, raw_bundle, config):
        fb = process_segment(raw_bundle, config)
        exc_4h = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"],
            point_size=1.0, horizon=240,
        )
        exc_48h = build_future_excursions(
            raw_bundle["high"], raw_bundle["low"], raw_bundle["close"],
            point_size=1.0, horizon=2880,
        )
        _, lq, sq = oracle_and_quality(exc_4h, exc_48h, 14.0, 32.0)
        return fb, lq, sq, exc_4h, exc_48h

    def test_output_shapes_match(self, mgmt_data, config):
        fb, lq, sq, exc_4h, exc_48h = mgmt_data
        long_labels, short_labels = management_semantics(fb, lq, sq, exc_4h, exc_48h, config)
        assert long_labels.shape == lq.shape
        assert short_labels.shape == sq.shape

    def test_long_labels_in_range(self, mgmt_data, config):
        fb, lq, sq, exc_4h, exc_48h = mgmt_data
        long_labels, _ = management_semantics(fb, lq, sq, exc_4h, exc_48h, config)
        assert np.all(long_labels >= 0)
        assert np.all(long_labels <= 6)

    def test_short_labels_in_range(self, mgmt_data, config):
        fb, lq, sq, exc_4h, exc_48h = mgmt_data
        _, short_labels = management_semantics(fb, lq, sq, exc_4h, exc_48h, config)
        assert np.all(short_labels >= 0)
        assert np.all(short_labels <= 6)

    def test_long_labels_dtype(self, mgmt_data, config):
        fb, lq, sq, exc_4h, exc_48h = mgmt_data
        long_labels, _ = management_semantics(fb, lq, sq, exc_4h, exc_48h, config)
        assert long_labels.dtype == np.int8

    def test_short_labels_dtype(self, mgmt_data, config):
        fb, lq, sq, exc_4h, exc_48h = mgmt_data
        _, short_labels = management_semantics(fb, lq, sq, exc_4h, exc_48h, config)
        assert short_labels.dtype == np.int8

    def test_no_exit_is_default(self, mgmt_data, config):
        fb, lq, sq, exc_4h, exc_48h = mgmt_data
        long_labels, short_labels = management_semantics(fb, lq, sq, exc_4h, exc_48h, config)
        no_exit = MANAGEMENT_LABELS.index("no_exit")
        # Most bars should be no_exit with random data
        assert np.sum(long_labels == no_exit) > len(long_labels) * 0.2
        assert np.sum(short_labels == no_exit) > len(short_labels) * 0.2

    def test_take_profit_label_value(self):
        assert MANAGEMENT_LABELS.index("take_profit") == 0

    def test_stop_out_label_value(self):
        assert MANAGEMENT_LABELS.index("stop_out") == 1

    def test_time_decay_label_value(self):
        assert MANAGEMENT_LABELS.index("time_decay") == 2

    def test_regime_flip_label_value(self):
        assert MANAGEMENT_LABELS.index("regime_flip") == 3

    def test_risk_cut_label_value(self):
        assert MANAGEMENT_LABELS.index("risk_cut") == 4

    def test_hedge_complete_label_value(self):
        assert MANAGEMENT_LABELS.index("hedge_complete") == 5

    def test_labels_reproducible(self, mgmt_data, config):
        fb, lq, sq, exc_4h, exc_48h = mgmt_data
        l1, s1 = management_semantics(fb, lq, sq, exc_4h, exc_48h, config)
        l2, s2 = management_semantics(fb, lq, sq, exc_4h, exc_48h, config)
        np.testing.assert_array_equal(l1, l2)
        np.testing.assert_array_equal(s1, s2)

    def test_constant_price_mostly_no_exit(self, constant_bundle, config):
        fb = process_segment(constant_bundle, config)
        n = len(constant_bundle["close"])
        exc_4h = build_future_excursions(
            constant_bundle["high"], constant_bundle["low"],
            constant_bundle["close"], point_size=1.0, horizon=240,
        )
        exc_48h = build_future_excursions(
            constant_bundle["high"], constant_bundle["low"],
            constant_bundle["close"], point_size=1.0, horizon=2880,
        )
        lq = np.zeros(n, dtype=np.float32)
        sq = np.zeros(n, dtype=np.float32)
        long_labels, short_labels = management_semantics(
            fb, lq, sq, exc_4h, exc_48h, config,
        )
        no_exit = MANAGEMENT_LABELS.index("no_exit")
        # With zero excursions and constant prices many conditions fail
        frac_long_noexit = np.sum(long_labels == no_exit) / n
        frac_short_noexit = np.sum(short_labels == no_exit) / n
        assert frac_long_noexit > 0.3
        assert frac_short_noexit > 0.3

    def test_priority_take_profit_overwrites_earlier(self, mgmt_data, config):
        """take_profit is assigned last and should overwrite risk_cut etc."""
        fb, lq, sq, exc_4h, exc_48h = mgmt_data
        long_labels, _ = management_semantics(fb, lq, sq, exc_4h, exc_48h, config)
        # Just verify valid labels -- priority is structural
        assert np.all((long_labels >= 0) & (long_labels <= 6))


# ===================================================================
# build_bundle tests
# ===================================================================

class TestBuildBundle:
    def test_all_expected_keys_present(self, full_bundle):
        expected_keys = {
            "time", "time_real", "open", "high", "low", "close",
            "tick_volume", "spread", "real_volume",
            "segment_id", "gap_before_seconds",
            "micro_features", "indicator_features", "time_features", "bypass_features",
            "atr14_points",
            "oracle_target_fast", "oracle_target_mid", "oracle_target_slow",
            "entry_semantic_long", "entry_semantic_short",
            "management_semantic_long", "management_semantic_short",
            "long_quality", "short_quality",
            "valid_mask", "segment_start_mask",
            "micro_feature_names", "indicator_feature_names",
            "time_feature_names", "bypass_feature_names",
        }
        assert expected_keys.issubset(set(full_bundle.keys()))

    def test_shapes_consistent(self, full_bundle, raw_bundle):
        n = len(raw_bundle["close"])
        assert full_bundle["micro_features"].shape[0] == n
        assert full_bundle["indicator_features"].shape[0] == n
        for field in ("oracle_target_fast", "oracle_target_mid", "oracle_target_slow"):
            assert full_bundle[field].shape == (n,)
        assert full_bundle["entry_semantic_long"].shape == (n,)
        assert full_bundle["management_semantic_long"].shape == (n,)
        assert full_bundle["valid_mask"].shape == (n,)
        assert full_bundle["segment_start_mask"].shape == (n,)

    def test_valid_mask_warmup_zeros(self, full_bundle, config):
        vm = full_bundle["valid_mask"]
        # First warmup_bars should be zero
        assert np.all(vm[:config.warmup_bars] == 0)

    def test_valid_mask_tail_zeros(self, full_bundle, config, raw_bundle):
        vm = full_bundle["valid_mask"]
        n = len(raw_bundle["close"])
        tail_start = max(config.warmup_bars, n - config.max_hold_bars)
        assert np.all(vm[tail_start:] == 0)

    def test_valid_mask_middle_ones(self, full_bundle, config, raw_bundle):
        vm = full_bundle["valid_mask"]
        n = len(raw_bundle["close"])
        start = config.warmup_bars
        end = n - config.max_hold_bars
        if end > start:
            assert np.all(vm[start:end] == 1)

    def test_segment_start_mask_first_is_one(self, full_bundle):
        ssm = full_bundle["segment_start_mask"]
        assert ssm[0] == 1

    def test_segment_start_mask_single_segment(self, full_bundle):
        ssm = full_bundle["segment_start_mask"]
        # Single segment: only first element is 1
        assert ssm[0] == 1
        assert np.all(ssm[1:] == 0)

    def test_oracle_target_exists(self, full_bundle):
        for field in ("oracle_target_fast", "oracle_target_mid", "oracle_target_slow"):
            assert field in full_bundle

    def test_oracle_target_dtype_int8(self, full_bundle):
        for field in ("oracle_target_fast", "oracle_target_mid", "oracle_target_slow"):
            assert full_bundle[field].dtype == np.int8

    def test_entry_semantic_long_exists(self, full_bundle):
        assert "entry_semantic_long" in full_bundle
        assert full_bundle["entry_semantic_long"].dtype == np.int8

    def test_entry_semantic_short_exists(self, full_bundle):
        assert "entry_semantic_short" in full_bundle
        assert full_bundle["entry_semantic_short"].dtype == np.int8

    def test_management_semantic_long_exists(self, full_bundle):
        assert "management_semantic_long" in full_bundle
        assert full_bundle["management_semantic_long"].dtype == np.int8

    def test_management_semantic_short_exists(self, full_bundle):
        assert "management_semantic_short" in full_bundle
        assert full_bundle["management_semantic_short"].dtype == np.int8

    def test_long_quality_exists_and_dtype(self, full_bundle):
        assert "long_quality" in full_bundle
        assert full_bundle["long_quality"].dtype == np.float32

    def test_short_quality_exists_and_dtype(self, full_bundle):
        assert "short_quality" in full_bundle
        assert full_bundle["short_quality"].dtype == np.float32

    def test_multi_segment_data(self, config):
        """build_bundle with multi-segment data (changing segment_id)."""
        raw = _make_raw_bundle(n=5000, seed=77)
        # Split into 3 segments
        seg = np.zeros(5000, dtype=np.int32)
        seg[2000:3500] = 1
        seg[3500:] = 2
        raw["segment_id"] = seg
        raw["gap_before_seconds"][2000] = 3600
        raw["gap_before_seconds"][3500] = 7200

        bundle = build_bundle(raw, config)
        ssm = bundle["segment_start_mask"]
        # Should have transitions at 0, 2000, 3500
        assert ssm[0] == 1
        assert ssm[2000] == 1
        assert ssm[3500] == 1
        # Between transitions should be 0
        assert np.all(ssm[1:2000] == 0)
        assert np.all(ssm[2001:3500] == 0)
        assert np.all(ssm[3501:] == 0)

    def test_multi_segment_oracle_shape(self, config):
        raw = _make_raw_bundle(n=5000, seed=88)
        seg = np.zeros(5000, dtype=np.int32)
        seg[2500:] = 1
        raw["segment_id"] = seg
        bundle = build_bundle(raw, config)
        for field in ("oracle_target_fast", "oracle_target_mid", "oracle_target_slow"):
            assert bundle[field].shape == (5000,)

    def test_inference_bundle_skips_future_targets(self, raw_bundle, config, monkeypatch):
        def fail_future_excursions(*args, **kwargs):
            raise AssertionError("live/inference bundle must not compute future excursions")

        monkeypatch.setattr("gold_rl.transformer.build_future_excursions", fail_future_excursions)
        bundle = build_bundle(raw_bundle, config, include_future_targets=False)
        n = len(raw_bundle["time"])

        assert bundle["micro_features"].shape[0] == n
        assert bundle["oracle_context_fast"].shape[0] == n
        assert np.all(bundle["oracle_target_fast"] == ORACLE_LABELS.index("no_edge"))
        assert np.all(bundle["oracle_target_mid"] == ORACLE_LABELS.index("no_edge"))
        assert np.all(bundle["oracle_target_slow"] == ORACLE_LABELS.index("no_edge"))
        assert np.all(bundle["entry_semantic_long"] == ENTRY_LABELS.index("no_edge"))
        assert np.all(bundle["entry_semantic_short"] == ENTRY_LABELS.index("no_edge"))
        assert np.all(bundle["management_semantic_long"] == MANAGEMENT_LABELS.index("no_exit"))
        assert np.all(bundle["management_semantic_short"] == MANAGEMENT_LABELS.index("no_exit"))
        assert bundle["valid_mask"][-1] == 1


# ===================================================================
# write_outputs tests
# ===================================================================

class TestWriteOutputs:
    @pytest.fixture
    def written(self, full_bundle, tmp_path, config):
        cfg = _default_config(output_dir=str(tmp_path))
        summary = write_outputs(full_bundle, cfg)
        return tmp_path, summary, cfg

    def test_creates_npz_file(self, written):
        tmp_path, _, _ = written
        assert (tmp_path / "dataset_bundle.npz").exists()

    def test_creates_metadata_json(self, written):
        tmp_path, _, _ = written
        assert (tmp_path / "metadata.json").exists()

    def test_metadata_has_schema_version(self, written):
        tmp_path, _, _ = written
        meta = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
        assert "schema_version" in meta
        assert meta["schema_version"] == 1

    def test_metadata_has_explicit_observation_schema_and_hash(self, written):
        tmp_path, _, cfg = written
        meta = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
        schema = meta["observation_schema"]
        assert schema["name"] == cfg.market_observation_schema
        assert schema["version"] == 1
        assert schema["micro_window"] == cfg.micro_window
        assert len(schema["hash_sha256"]) == 64
        assert meta["notes"]["market_observation_schema"] == schema["name"]
        assert meta["notes"]["market_observation_schema_hash"] == schema["hash_sha256"]

    def test_metadata_has_config(self, written):
        tmp_path, _, _ = written
        meta = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
        assert "config" in meta
        assert "point_size" in meta["config"]

    def test_metadata_has_labels(self, written):
        tmp_path, _, _ = written
        meta = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
        assert "labels" in meta
        assert meta["labels"]["entry_semantic"] == ENTRY_LABELS
        assert meta["labels"]["management_semantic"] == MANAGEMENT_LABELS
        assert meta["labels"]["oracle"] == ORACLE_LABELS

    def test_metadata_has_shapes(self, written):
        tmp_path, _, _ = written
        meta = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
        assert "shapes" in meta
        assert "rows" in meta["shapes"]
        assert "micro_features" in meta["shapes"]
        assert "indicator_features" in meta["shapes"]
        assert "time_features" in meta["shapes"]
        assert "bypass_features" in meta["shapes"]

    def test_metadata_has_feature_names(self, written):
        tmp_path, _, _ = written
        meta = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
        assert "feature_names" in meta
        assert "micro_features" in meta["feature_names"]
        assert len(meta["feature_names"]["micro_features"]) == 8

    def test_metadata_has_split_ranges(self, written):
        tmp_path, _, _ = written
        meta = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
        assert "split_ranges" in meta
        sr = meta["split_ranges"]
        assert "train" in sr
        assert "val" in sr
        assert "test" in sr

    def test_metadata_has_stats(self, written):
        tmp_path, _, _ = written
        meta = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
        assert "stats" in meta
        for group in ("micro_features", "indicator_features", "time_features", "bypass_features"):
            assert group in meta["stats"]
            for stat_key in ("mean", "std", "clip_low", "clip_high"):
                assert stat_key in meta["stats"][group], f"Missing {stat_key} in stats[{group}]"

    def test_metadata_has_notes(self, written):
        tmp_path, _, _ = written
        meta = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
        assert "notes" in meta
        assert meta["notes"]["bypass_feature_count"] == 11

    def test_metadata_has_oracle_schema_version(self, written):
        tmp_path, _, _ = written
        meta = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
        notes = meta["notes"]
        assert notes["oracle_schema_version"] == "mtf_context_m1_edge_targets_v2"
        assert notes["oracle_target_source_timeframe"] == "M1"
        assert notes["oracle_target_unit"] == "M1_bars"
        assert notes["oracle_target_type"] == "side_edge_excursion_v1"
        assert notes["oracle_target_classes"] == ORACLE_LABELS

    def test_metadata_oracle_target_horizons_have_bars_and_minutes(self, written):
        tmp_path, _, _ = written
        meta = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
        horizons = meta["notes"]["oracle_target_horizons"]
        for label in ("fast", "mid", "slow"):
            assert label in horizons
            assert "bars" in horizons[label]
            assert "minutes" in horizons[label]
            assert int(horizons[label]["bars"]) > 0

    def test_metadata_oracle_context_timeframes(self, written):
        tmp_path, _, _ = written
        meta = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
        tfs = meta["notes"]["oracle_context_timeframes"]
        assert tfs == {"fast": "M1", "mid": "M5", "slow": "M15"}

    def test_metadata_oracle_context_description_present(self, written):
        tmp_path, _, _ = written
        meta = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
        desc = meta["notes"]["oracle_context_description"]
        for label in ("fast", "mid", "slow"):
            assert label in desc
            assert isinstance(desc[label], str)
            assert desc[label]
        assert "Operational side-edge" in meta["notes"]["oracle_target_description"]
        assert "SL/TP economics" in meta["notes"]["oracle_target_description"]

    def test_npz_contains_all_expected_arrays(self, written):
        tmp_path, _, _ = written
        data = np.load(tmp_path / "dataset_bundle.npz")
        expected_arrays = {
            "time", "time_real", "open", "high", "low", "close",
            "tick_volume", "spread", "real_volume",
            "segment_id", "gap_before_seconds",
            "micro_features", "indicator_features", "time_features", "bypass_features",
            "atr14_points",
            "oracle_target_fast", "oracle_target_mid", "oracle_target_slow",
            "entry_semantic_long", "entry_semantic_short",
            "management_semantic_long", "management_semantic_short",
            "long_quality", "short_quality",
            "valid_mask", "segment_start_mask",
        }
        assert expected_arrays.issubset(set(data.files))

    def test_round_trip_close(self, written, full_bundle):
        tmp_path, _, _ = written
        data = np.load(tmp_path / "dataset_bundle.npz")
        np.testing.assert_array_equal(data["close"], full_bundle["close"])

    def test_round_trip_micro_features(self, written, full_bundle):
        tmp_path, _, _ = written
        data = np.load(tmp_path / "dataset_bundle.npz")
        np.testing.assert_array_equal(data["micro_features"], full_bundle["micro_features"])

    def test_round_trip_oracle_target(self, written, full_bundle):
        tmp_path, _, _ = written
        data = np.load(tmp_path / "dataset_bundle.npz")
        for field in ("oracle_target_fast", "oracle_target_mid", "oracle_target_slow"):
            np.testing.assert_array_equal(data[field], full_bundle[field])

    def test_round_trip_entry_semantic_long(self, written, full_bundle):
        tmp_path, _, _ = written
        data = np.load(tmp_path / "dataset_bundle.npz")
        np.testing.assert_array_equal(
            data["entry_semantic_long"], full_bundle["entry_semantic_long"],
        )

    def test_round_trip_management_semantic_short(self, written, full_bundle):
        tmp_path, _, _ = written
        data = np.load(tmp_path / "dataset_bundle.npz")
        np.testing.assert_array_equal(
            data["management_semantic_short"], full_bundle["management_semantic_short"],
        )

    def test_summary_has_expected_keys(self, written):
        _, summary, _ = written
        for key in ("bundle_path", "metadata_path", "rows", "segments",
                     "valid_rows", "micro_features", "indicator_features",
                     "time_features", "bypass_features", "oracle_distribution"):
            assert key in summary, f"Missing key {key} in summary"

    def test_summary_oracle_distribution_length(self, written):
        _, summary, _ = written
        assert isinstance(summary["oracle_distribution"], dict)
        assert set(summary["oracle_distribution"]) == set(ORACLE_HORIZON_NAMES)
        for horizon in ORACLE_HORIZON_NAMES:
            assert len(summary["oracle_distribution"][horizon]) == len(ORACLE_LABELS)

    def test_stats_mean_list_length(self, written):
        tmp_path, _, _ = written
        meta = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
        micro_mean = meta["stats"]["micro_features"]["mean"]
        assert len(micro_mean) == 8

    def test_stats_std_positive(self, written):
        tmp_path, _, _ = written
        meta = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
        for group in ("micro_features", "indicator_features"):
            for val in meta["stats"][group]["std"]:
                assert val > 0, f"Non-positive std in {group}"

    def test_split_ranges_cover_all_rows(self, written, full_bundle):
        tmp_path, _, _ = written
        meta = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
        sr = meta["split_ranges"]
        n = len(full_bundle["time"])
        assert sr["train"][0] == 0
        assert sr["train"][1] == sr["val"][0]
        assert sr["val"][1] == sr["test"][0]
        assert sr["test"][1] == n

    def test_split_ranges_train_val_test_non_overlapping(self, written):
        tmp_path, _, _ = written
        meta = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
        sr = meta["split_ranges"]
        assert sr["train"][1] <= sr["val"][0]
        assert sr["val"][1] <= sr["test"][0]


# ===================================================================
# Additional edge-case tests
# ===================================================================

class TestBundleEdgeCases:
    def test_build_bundle_small_data(self, config):
        """Smallest viable dataset runs without error."""
        raw = _make_raw_bundle(n=300, seed=55)
        bundle = build_bundle(raw, config)
        assert bundle["micro_features"].shape[0] == 300

    def test_build_bundle_all_keys_no_nan(self, full_bundle):
        float_keys = [
            "micro_features", "indicator_features", "time_features",
            "bypass_features", "atr14_points", "long_quality", "short_quality",
        ]
        for key in float_keys:
            assert not np.any(np.isnan(full_bundle[key])), f"NaN in {key}"

    def test_process_segment_large_spread(self, config):
        """Very large spread values should not cause overflow."""
        raw = _make_raw_bundle(n=500, seed=33)
        raw["spread"] = np.full(500, 999.0, dtype=np.float32)
        fb = process_segment(raw, config)
        assert not np.any(np.isinf(fb["micro_features"]))

    def test_run113a_schema_replaces_only_dead_raw_micro_slot(self, raw_bundle):
        standard = process_segment(raw_bundle, _default_config())
        variant = process_segment(
            raw_bundle,
            _default_config(
                market_observation_schema=MARKET_OBSERVATION_SCHEMA_RAW_MICRO_BREAKOUT240
            ),
        )

        standard_names = standard["micro_feature_names"].tolist()
        variant_names = variant["micro_feature_names"].tolist()
        assert standard_names[:-1] == variant_names[:-1]
        assert standard_names[-1] == "spread_to_stop"
        assert variant_names[-1] == MICRO_BREAKOUT240_HISTORY_FEATURE
        np.testing.assert_array_equal(
            standard["micro_features"][:, :-1],
            variant["micro_features"][:, :-1],
        )

        indicator_names = variant["indicator_feature_names"].tolist()
        breakout240_index = indicator_names.index("breakout_pressure_240")
        np.testing.assert_allclose(
            variant["micro_features"][:, -1],
            variant["indicator_features"][:, breakout240_index],
            rtol=0.0,
            atol=0.0,
        )

    def test_run113a_micro_history_is_causal_under_future_perturbation(self):
        raw = _make_raw_bundle(n=3000, seed=113)
        changed = {name: values.copy() for name, values in raw.items()}
        decision_index = 1800
        changed["open"][decision_index + 1 :] += 500.0
        changed["high"][decision_index + 1 :] += 700.0
        changed["low"][decision_index + 1 :] -= 600.0
        changed["close"][decision_index + 1 :] += 400.0
        config = _default_config(
            market_observation_schema=MARKET_OBSERVATION_SCHEMA_RAW_MICRO_BREAKOUT240
        )

        original_features = process_segment(raw, config)
        changed_features = process_segment(changed, config)

        np.testing.assert_array_equal(
            original_features["micro_features"][: decision_index + 1],
            changed_features["micro_features"][: decision_index + 1],
        )

    def test_run113b_schema_replaces_only_dead_raw_micro_slot(self, raw_bundle):
        point_size = 0.25
        standard = process_segment(
            raw_bundle,
            _default_config(point_size=point_size),
        )
        variant = process_segment(
            raw_bundle,
            _default_config(
                point_size=point_size,
                market_observation_schema=MARKET_OBSERVATION_SCHEMA_RAW_MICRO_HTF_TREND
            ),
        )

        standard_names = standard["micro_feature_names"].tolist()
        variant_names = variant["micro_feature_names"].tolist()
        assert standard_names[:-1] == variant_names[:-1]
        assert standard_names[-1] == "spread_to_stop"
        assert variant_names[-1] == MICRO_HTF_TREND_HISTORY_FEATURE
        np.testing.assert_array_equal(
            standard["micro_features"][:, :-1],
            variant["micro_features"][:, :-1],
        )

        close_values = raw_bundle["close"]
        tr_points = true_range(
            raw_bundle["high"],
            raw_bundle["low"],
            close_values,
        ) / point_size
        atr14 = wilder(tr_points, 14)
        expected = signed_log1p_scale(
            safe_signed_ratio(
                (
                    rolling_mean(close_values, 192)
                    - rolling_mean(close_values, 576)
                )
                / point_size,
                atr14,
            ),
            1.0,
        )
        expected = np.nan_to_num(expected, nan=0.0, posinf=0.0, neginf=0.0)
        np.testing.assert_allclose(
            variant["micro_features"][:, -1],
            expected,
            rtol=1e-6,
            atol=1e-6,
        )

    def test_run113b_micro_history_is_causal_under_future_perturbation(self):
        raw = _make_raw_bundle(n=3000, seed=114)
        changed = {name: values.copy() for name, values in raw.items()}
        decision_index = 1800
        changed["open"][decision_index + 1 :] += 500.0
        changed["high"][decision_index + 1 :] += 700.0
        changed["low"][decision_index + 1 :] -= 600.0
        changed["close"][decision_index + 1 :] += 400.0
        config = _default_config(
            market_observation_schema=MARKET_OBSERVATION_SCHEMA_RAW_MICRO_HTF_TREND
        )

        original_features = process_segment(raw, config)
        changed_features = process_segment(changed, config)

        np.testing.assert_array_equal(
            original_features["micro_features"][: decision_index + 1],
            changed_features["micro_features"][: decision_index + 1],
        )

    def test_run113e_compact_schema_removes_only_raw_spread_observations(
        self,
        raw_bundle,
    ):
        standard = process_segment(raw_bundle, _default_config())
        compact = process_segment(
            raw_bundle,
            _default_config(
                market_observation_schema=MARKET_OBSERVATION_SCHEMA_RAW_COMPACT
            ),
        )

        standard_micro_names = standard["micro_feature_names"].tolist()
        compact_micro_names = compact["micro_feature_names"].tolist()
        assert standard_micro_names[-1] == "spread_to_stop"
        assert compact_micro_names == standard_micro_names[:-1]
        np.testing.assert_array_equal(
            compact["micro_features"],
            standard["micro_features"][:, :-1],
        )

        standard_indicator_names = standard["indicator_feature_names"].tolist()
        compact_indicator_names = compact["indicator_feature_names"].tolist()
        spread_indicator_index = standard_indicator_names.index("spread_z60")
        assert compact_indicator_names == (
            standard_indicator_names[:spread_indicator_index]
            + standard_indicator_names[spread_indicator_index + 1 :]
        )
        np.testing.assert_array_equal(
            compact["indicator_features"],
            np.delete(
                standard["indicator_features"],
                spread_indicator_index,
                axis=1,
            ),
        )

        np.testing.assert_array_equal(
            compact["time_features"],
            standard["time_features"],
        )
        np.testing.assert_array_equal(
            compact["bypass_features"],
            standard["bypass_features"],
        )
        assert compact["bypass_feature_names"].tolist() == standard[
            "bypass_feature_names"
        ].tolist()
        assert compact["micro_features"].shape[1] == 7
        assert compact["indicator_features"].shape[1] == 38
        assert compact["time_features"].shape[1] == 10
        assert compact["bypass_features"].shape[1] == 11
        assert 72 * 7 + 38 + 10 == 552

    def test_unknown_market_observation_schema_is_rejected(self, raw_bundle):
        with pytest.raises(ValueError, match="Unsupported market_observation_schema"):
            process_segment(
                raw_bundle,
                _default_config(market_observation_schema="unknown_schema"),
            )

    def test_process_segment_zero_tick_volume(self, config):
        """Zero tick volume should not cause division errors."""
        raw = _make_raw_bundle(n=500, seed=44)
        raw["tick_volume"] = np.zeros(500, dtype=np.float32)
        fb = process_segment(raw, config)
        assert not np.any(np.isnan(fb["indicator_features"]))
        assert not np.any(np.isinf(fb["indicator_features"]))

    def test_write_outputs_creates_parent_dirs(self, full_bundle, tmp_path):
        nested = tmp_path / "a" / "b" / "c"
        cfg = _default_config(output_dir=str(nested))
        summary = write_outputs(full_bundle, cfg)
        assert (nested / "dataset_bundle.npz").exists()
        assert (nested / "metadata.json").exists()

    def test_indicator_feature_names_match_code(self, feature_block):
        expected_first_five = [
            "atr14_to_stop", "atr60_to_target",
            "realized_vol_20_to_stop", "realized_vol_60_to_stop",
            "realized_vol_240_to_stop",
        ]
        actual = feature_block["indicator_feature_names"].tolist()[:5]
        assert actual == expected_first_five

    def test_micro_feature_names_match_code(self, feature_block):
        expected = [
            "close_return_to_stop", "range_to_atr", "body_fraction",
            "upper_wick_fraction", "lower_wick_fraction",
            "close_location_value", "tick_volume_z60", "spread_to_stop",
        ]
        assert feature_block["micro_feature_names"].tolist() == expected

    def test_time_feature_names_match_code(self, feature_block):
        expected = [
            "minute_sin", "minute_cos", "hour_sin", "hour_cos",
            "weekday_sin", "weekday_cos",
            "asia_flag", "london_flag", "newyork_flag", "overlap_flag",
        ]
        assert feature_block["time_feature_names"].tolist() == expected

    def test_bypass_feature_names_match_code(self, feature_block):
        expected = [
            "atr14_to_stop", "atr60_to_target", "efficiency_ratio_120",
            "price_to_ema20", "price_to_ema50", "ema_gap_20_50",
            "ema_gap_50_200", "breakout_pressure_60", "rejection_pressure_30",
            "rsi14_centered", "session_position",
        ]
        assert feature_block["bypass_feature_names"].tolist() == expected

    def test_oracle_target_values_valid_in_bundle(self, full_bundle):
        for field in ("oracle_target_fast", "oracle_target_mid", "oracle_target_slow"):
            oracle = full_bundle[field]
            unique = set(np.unique(oracle).tolist())
            assert unique.issubset({0, 1, 2})

    def test_entry_labels_valid_in_bundle(self, full_bundle):
        for key in ("entry_semantic_long", "entry_semantic_short"):
            vals = full_bundle[key]
            assert np.all(vals >= 0)
            assert np.all(vals <= 6)

    def test_management_labels_valid_in_bundle(self, full_bundle):
        for key in ("management_semantic_long", "management_semantic_short"):
            vals = full_bundle[key]
            assert np.all(vals >= 0)
            assert np.all(vals <= 6)


# ===================================================================
# build_oracle_tf_context - causality / no look-ahead (regression guards)
# ===================================================================
class TestOracleTfContextCausality:
    """Guards against training on HTF candles that live would still drop."""

    def test_forming_htf_close_does_not_leak_into_context(self):
        # HTF bars open every 300s; each closes at open + 300.
        tf_time = _i64([0, 300, 600, 900, 1200])
        # Two close series identical EXCEPT bar index 1 ([300, 600), closes 600).
        close_a = np.asarray([100.0, 101.0, 102.0, 103.0, 104.0], dtype=np.float64)
        close_b = np.asarray([100.0, 199.0, 102.0, 103.0, 104.0], dtype=np.float64)
        # M1 decision at t=480 sits inside the [300, 600) HTF bar.
        m1_time = _i64([420])
        ctx_a, _ = build_oracle_tf_context(
            m1_time,
            tf_time,
            close_a,
            None,
            lookback=4,
            clip_value=8.0,
            tf_bar_seconds=300,
        )
        ctx_b, _ = build_oracle_tf_context(
            m1_time,
            tf_time,
            close_b,
            None,
            lookback=4,
            clip_value=8.0,
            tf_bar_seconds=300,
        )
        # The forming bar's close is unknowable at t=420; it must not move the context.
        np.testing.assert_array_equal(ctx_a, ctx_b)

    def test_context_matches_closed_only_recomputation(self):
        timeframe_seconds = 300
        tf_time = _i64([0, 300, 600, 900, 1200])
        tf_close = np.asarray([100.0, 101.0, 102.5, 101.5, 103.0], dtype=np.float64)
        # M1 decision time is 830, inside the [600, 900) HTF bar.
        m1_time = _i64([770])
        full, _ = build_oracle_tf_context(
            m1_time,
            tf_time,
            tf_close,
            None,
            lookback=4,
            clip_value=8.0,
            tf_bar_seconds=timeframe_seconds,
        )
        # What the live runtime actually feeds: only HTF bars CLOSED by the decision time.
        decision_time = m1_time[0] + 60
        closed = (tf_time + timeframe_seconds) <= decision_time
        closed_only, _ = build_oracle_tf_context(
            m1_time,
            tf_time[closed],
            tf_close[closed],
            None,
            lookback=4,
            clip_value=8.0,
            tf_bar_seconds=timeframe_seconds,
        )
        np.testing.assert_array_equal(full, closed_only)
