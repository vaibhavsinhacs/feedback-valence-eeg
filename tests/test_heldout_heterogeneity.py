"""Checks for session-specific PE effects and random-slope prediction."""

import numpy as np

from fbeeg.heldout_heterogeneity import heterogeneity, null_moments, simulate
from fbeeg.population_models import _joint_minus_valence


def test_equal_precision():
    result = heterogeneity(np.array([-2., 0., 2.]), np.ones(3))
    assert result["q"] == 8 and result["df"] == 2
    assert result["i2"] == 75 and result["tau2"] == 3
    assert result["mean"] == 0
    assert heterogeneity(np.ones(3), np.ones(3))["tau2"] == 0


def test_shifted_random_slopes_match_direct_scores():
    rng = np.random.default_rng(177)
    blocks = [rng.normal(size=(n, 3)) for n in (15, 19, 12, 14)]
    blocks = [b - b.mean(axis=0) for b in blocks]
    shifts = np.array([[2, 3, 0, 1]])
    slopes = rng.normal(size=shifts.shape)
    outcomes = []
    for block, shift, slope in zip(blocks, shifts[0], slopes[0]):
        y, v, pe = block.T
        fit = v * ((v @ y) / (v @ v))
        outcomes.append(fit + np.roll(y - fit, shift) + pe * slope)
    direct = _joint_minus_valence(blocks, outcomes, np.empty((0, len(blocks))))[0]
    result = simulate(null_moments(blocks, shifts, "session_slope"), slopes)
    np.testing.assert_allclose(result[0], direct, atol=1e-12, rtol=0)
