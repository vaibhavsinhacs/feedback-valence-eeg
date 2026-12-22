"""Within-punishment rank, eligibility, convolution and resampling identities."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata, spearmanr

from fbeeg import config, punishment_diagnostics as d, reliability, stats

CONFIG = config.load_analysis_config()
SPEC = CONFIG["punishment_coupling"]


def test_rank_support_and_constants():
    g = d.support(np.array([0., 0., 2e-16, 3e-16]), [1, 2, 4, 10], SPEC)
    assert not g["constant"] and g["low"] and g["tiny"]
    assert g["distinct"] == 3 and g["ties"] == 1 and g["tied_observations"] == 2
    constant = d.support(np.repeat(.1, 9), np.arange(9), SPEC)
    assert constant["constant"] and not constant["low"] and np.isnan(constant["order_rho"])


def test_partial_ranks_separate_from_raw_order():
    time = np.array([1, 2, 4, 7, 10, 30])
    q = np.array([1., 2., 2., 3., 5., 4.])
    v = np.column_stack(([2, 1, 4, 7, 5, 9], [4, 5, 6, 3, 2, 1]))
    design = np.column_stack((np.ones(6), rankdata(time)))
    x = rankdata(np.column_stack((q, v)), axis=0)
    residuals = x-design@np.linalg.lstsq(design, x, rcond=None)[0]
    target = np.corrcoef(residuals.T)[0, 1:].mean()
    result, missing = d.marker_values(q[:, None], time, v, True, SPEC)
    assert result[0] == pytest.approx(target) and missing[0] == 0
    bad, missing = d.marker_values(time[:, None], time, v, True, SPEC)
    assert np.isnan(bad[0]) and missing[0] == 2


def test_fidelity_and_zero_residual():
    t = np.arange(5)
    x = np.array([.2, .4, .1, .2, .5])
    out = d.fidelity(x, 1-x, t, SPEC)
    for key in d.METRICS:
        assert out[key] == pytest.approx(-1.)
    out = d.fidelity(t, t, t, SPEC)
    assert np.isnan(out["partial_pearson"]) and np.isnan(out["partial_spearman"])


def test_full_window_and_concatenation():
    x = np.zeros((2, 2000))
    x[0, 1150] = 1.
    x[1, 0] = 1.
    x[1, 1150] = 1.
    v, bounds = d.concatenated_power(x, CONFIG)
    assert v.shape == (2, 9, 101)
    f = np.logspace(.01, 1.7, 50)[18:27]
    c = np.geomspace(3., 10., 50)[18:27]
    np.testing.assert_allclose(d.source_grid(CONFIG).hz, f)
    assert f[-1] > 8
    t = np.arange(-50, 51)/500.
    expected = np.exp(-(t[None, :]*2*np.pi*f[:, None]/c[:, None])**2)
    np.testing.assert_allclose(v[0], expected, atol=1e-12)
    assert bounds.relative_bound.max() < 1e-14


def test_vectorized_split_bootstrap():
    cfg = dict(CONFIG["reliability"], bootstrap_replicates=199)
    x = np.arange(15.)
    y = (x*5) % 8
    y[3] = 6
    result = d.reliability_intervals(x, y, cfg)
    ix = stats.bootstrap_indices(len(x), 199, cfg["bootstrap_seed"], cfg["bootstrap_index_dtype"])
    boot = reliability.bootstrap_reliability(x, y, ix, cfg["spearman_brown_tolerance"])
    for name in ["pearson", "spearman"]:
        expected = np.quantile(boot["spearman_brown_"+name], [.025, .975])
        np.testing.assert_allclose([result[name+"_lower"], result[name+"_upper"]], expected)
    assert result["spearman_raw"] == pytest.approx(spearmanr(x, y).statistic)


def test_thresholds_and_missing_halves():
    people = pd.DataFrame({"participant_id": list("abcdefghij"), "group": ["elevated"]*10,
                           "STAI": np.arange(10), "BDI": np.arange(10)**2})
    rows = []
    for i, n in enumerate([19, 20, 39, 40, 41, 42, 43, 44, 45, 46]):
        for half in ["whole", "odd", "even", "first", "second"]:
            rows.append(dict(participant_id=people.participant_id[i], marker="erp", estimator="source_ml",
                             n=n if half == "whole" else n//2, half=half,
                             coupling=np.nan if half == "second" and i == 9 else float(i)))
    spec = dict(CONFIG, reliability=dict(CONFIG["reliability"], bootstrap_replicates=99),
                punishment_coupling=dict(SPEC, draws=99))
    r, _ = d.summarize_marker((pd.DataFrame(rows), people, spec))
    assert r.query("cohort=='all' and scheme=='odd_even'").n.tolist() == [10, 9, 7]
    assert r.query("cohort=='all' and scheme=='first_second'").n.tolist() == [9, 8, 6]
