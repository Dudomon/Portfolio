import numpy as np
import pytest

from ptgpt.scaling import fit_power_law


def test_fit_recovers_known_power_law():
    n = np.array([1e6, 3e6, 1e7, 3e7, 1e8])
    loss = 40.0 * n ** -0.25 + 2.0
    fit = fit_power_law(n, loss)
    assert fit["alpha"] == pytest.approx(0.25, abs=0.02)
    assert fit["c"] == pytest.approx(2.0, abs=0.05)
