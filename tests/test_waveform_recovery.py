"""Analytical and numerical checks for finite-sample waveform recovery."""
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from fbeeg import waveform_recovery as w


def test_two_trials():
    q = np.array([0., 1.])
    weights = np.stack([w.weights(q), w.weights(-q)])
    ans = w.expectation(q, weights, [0., 1.], np.ones(51))
    target = 2*norm.cdf(1/np.sqrt(2))-1
    np.testing.assert_allclose(ans, [[0., 0.], [target, -target]])


def test_ties_and_cancellation():
    q = np.array([1., 1., 3., 4.])
    weights = w.weights(q)[None, :]
    v = np.array([[[1., 3.], [2., 2.], [4., 1.], [3., 1.]]])
    check = np.mean([spearmanr(q, y).statistic for y in v[0].T])
    np.testing.assert_allclose(w.measure(v, weights), [[check]])
    ramp = w.profiles(51)["biphasic"]
    np.testing.assert_allclose(np.mean(ramp**2), 1.)
    np.testing.assert_array_equal(w.expectation(q, weights, [100.], ramp), [[0.]])
    assert np.isnan(w.weights(np.ones(4))).all()
    assert np.isnan(w.measure(np.ones_like(v), weights)).all()


def test_constant_reference():
    beta = np.arange(5.)[None, :]
    ans = w.metrics(beta, beta[0], beta*0, beta*0, beta)
    assert np.isnan(ans.expected_observed_pearson[0])
    assert np.isnan(ans.expected_observed_spearman[0])
    assert np.isnan(ans.expected_sign[0])
    assert ans.expected_sign_n[0] == 0
    assert ans.slope_sign[0] == 1.


def test_outer_error():
    frame = pd.DataFrame(dict(outer=[0,0,1,1], draw=[0,1,0,1], x=[0.,2.,4.,6.]))
    ans = w.summarize(frame.assign(design="trajectory", method="oracle", noise=1,
                                   association=0, profile="sustained")).iloc[0]
    assert ans.units == 2 and ans["mean"] == 3 and ans.mcse == 2
