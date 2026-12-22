"""Check random-slope calibration against dense covariance matrices and explicit half regressions."""
import numpy as np
import pandas as pd
import pytest
from scipy.linalg import block_diag

from fbeeg import calibration as cal, stats


def example():
    rng = np.random.default_rng(532)
    groups = []
    for i in range(12):
        n = 21 + i
        valence = np.resize([0, 1, 1, 0], n)
        z = stats.zscore(valence)
        y = (.2 + .25 * rng.normal()) * z + rng.normal(size=n)
        groups.append(pd.DataFrame(dict(participant_id=i, theta=stats.zscore(y), negative=valence, valence_z=z,
                                        rt_z=stats.zscore(rng.normal(size=n)), progression_z=stats.zscore(np.arange(n)))))
    return pd.concat(groups, ignore_index=True)


def test_reml_matches_dense_covariance_including_boundary():
    data = example()
    products = cal.cross_products(data)
    x = np.column_stack([np.ones(len(data)), data.valence_z, data.rt_z, data.progression_z])
    for a, b in [(0, 0), (-.1, .17)]:
        deviance, beta = cal.restricted_deviance(products, .3, .8, a, b)
        blocks = []
        for _, part in data.groupby("participant_id"):
            z = x[part.index, :2] @ np.array([[a, b], [.3, 0.]])
            blocks.append(z @ z.T + .8**2 * np.eye(len(part)))
        v = block_diag(*blocks)
        xtv = np.linalg.solve(v, x).T
        estimate = np.linalg.solve(xtv @ x, xtv @ data.theta)
        residual = data.theta.to_numpy() - x @ estimate
        expected = np.linalg.slogdet(v)[1] + np.linalg.slogdet(xtv @ x)[1] + residual @ np.linalg.solve(v, residual)
        np.testing.assert_allclose(beta, estimate, rtol=0, atol=1e-12)
        assert deviance == pytest.approx(expected, abs=1e-10)


def test_calibration_preserves_total_sd_and_symptom_correlation():
    symptom = np.linspace(-1, 3, 46)
    settings = dict(calibration=dict(symptom_correlation=.4))
    result = cal.calibrated_settings(settings, dict(mean=.2, slope_sd=.15), symptom)
    means = result["base_effect"] + result["symptom_slope"]*symptom
    assert means.mean() == pytest.approx(.2)
    assert np.hypot(means.std(), result["heterogeneity_sd"]) == pytest.approx(.15)
    assert means.std()/.15 == pytest.approx(.4)


def test_chronological_half_checks_with_omitted_trial():
    data = example()
    for minimum in (None, 4):
        checks = cal.split_reliability(data, data.theta.to_numpy()[:, None], minimum)
        for row in checks.itertuples():
            values = []
            for _, part in data.groupby("participant_id"):
                even = part.iloc[:len(part)//2*2]
                halves = [even.iloc[::2], even.iloc[1::2]] if row.split == "odd_even" else [even.iloc[:len(even)//2], even.iloc[len(even)//2:]]
                pair = []
                for h in halves:
                    if minimum is None:
                        x = np.column_stack([np.ones(len(h)), h.negative, h.rt_z, h.progression_z])
                        pair.append(np.linalg.lstsq(x, h.theta, rcond=None)[0][1])
                    else:
                        pair.append(h.theta[h.negative == 1].mean() - h.theta[h.negative == 0].mean())
                values.append(pair)
            r = np.corrcoef(np.array(values).T)[0, 1]
            assert row.observed == pytest.approx(2*r/(1+r))
            assert row.simulated == pytest.approx(row.observed)
