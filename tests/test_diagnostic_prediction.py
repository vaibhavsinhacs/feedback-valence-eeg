"""Compare weighted, grouped calculations to explicit repeated rows and independent fits."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata, spearmanr

from fbeeg import diagnostic_prediction as dp


def test_grouped_refits_with_duplicate_participants():
    rng = np.random.default_rng(9891)
    frame = pd.DataFrame(rng.normal(size=(24, len(dp.SINGLE))), columns=dp.SINGLE)
    frame["vif"] = -frame.r
    frame["mae"] = rng.uniform(size=24)
    frame["rate"] = np.tile([.01, .08, .15, .22], 6)
    check_expanded(frame, np.array([2, 0, 1, 1, 0, 2]))


def check_expanded(frame, counts):
    """Compare all folds with ranks computed directly from the expanded training rows."""
    stats, predictions = dp.evaluate_batch(frame, counts[None, :], dict(threshold=.1, penalty=1), sensitivity=True)
    ids = np.arange(len(frame)) // 4
    repeated = np.repeat(np.arange(len(frame)), counts[ids])
    y = frame.mae.to_numpy()
    event = (frame.rate.to_numpy() > .1).astype(float)
    for key in dp.SINGLE:
        for outcome in ["mae", "rate"]:
            expected = spearmanr(frame[key].to_numpy()[repeated], frame[outcome].to_numpy()[repeated]).statistic
            np.testing.assert_allclose(stats[key, outcome], expected, atol=1e-12)
    for key, features in dp.MODELS.items():
        truth = np.empty(len(y))
        for pid in np.flatnonzero(counts):
            train = repeated[ids[repeated] != pid]
            test = np.flatnonzero(ids == pid)
            ranks = []
            for col in features:
                a = frame[col].to_numpy()
                ordered = np.sort(a[train])
                scores = (np.searchsorted(ordered, a) + np.searchsorted(ordered, a, side="right")) / 2
                ranks.append((scores - scores[train].mean()) / scores[train].std())
            x = np.column_stack([np.ones(len(y)), *ranks])
            z = x[train]
            beta = np.linalg.lstsq(z, y[train], rcond=None)[0]

            ordered_y = np.sort(y[train])
            quantiles = (np.searchsorted(ordered_y, y) + np.searchsorted(ordered_y, y, side="right")) / (2 * len(train))
            truth[test] = quantiles[test]
            for index, target in enumerate([np.log(y), quantiles], 2):
                slope = np.linalg.lstsq(z, target[train], rcond=None)[0]
                np.testing.assert_allclose(predictions[key][index][0, test], x[test] @ slope, atol=1e-9)

            def objective(b):
                eta = z @ b
                loss = np.logaddexp(0, eta).sum() - event[train] @ eta + .5 * b[1:] @ b[1:]
                return loss, z.T @ (expit(eta) - event[train]) + np.r_[0, b[1:]]

            fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="BFGS", tol=1e-10)
            np.testing.assert_allclose(predictions[key][0][0, test], x[test] @ beta, atol=1e-6)
            np.testing.assert_allclose(predictions[key][1][0, test], expit(x[test] @ fit.x), atol=1e-6)
        for idx, (label, target) in enumerate([("log_r2", np.log(y)), ("rank_r2", truth)], 2):
            data = target[repeated]
            residuals = data - predictions[key][idx][0, repeated]
            expected = 1 - residuals @ residuals / np.sum((data - data.mean())**2)
            np.testing.assert_allclose(stats[key, label], expected, atol=1e-12)
        risk = predictions[key][1][0, repeated]
        pos = event[repeated].astype(bool)
        auc = (rankdata(risk)[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum())
        np.testing.assert_allclose(stats[key, "auc"], auc)


def test_trajectory_associations_resample_all_methods_together():
    from fbeeg.trajectory import fidelity_associations

    rng = np.random.default_rng(65)
    methods = ["a", "b", "c", "d"]
    designs = pd.DataFrame(dict(participant_id=np.repeat(np.arange(8), 4), method=methods * 8,
                                rho=rng.normal(size=32), f=rng.normal(size=32), difference=rng.normal(size=32)))
    spec = dict(procedures=methods, seed=73, replicates=10, batch=4, interval=[.025, .975])
    summary, draws = fidelity_associations(designs, spec)
    for ids, (_, row) in zip(np.random.default_rng(73).integers(0, 8, (10, 8)), draws.iterrows()):
        frame = designs.set_index("participant_id").loc[ids]
        assert np.isclose(row.overall, spearmanr(frame.f, frame.difference).statistic)
        assert np.isclose(row.residual, spearmanr(frame.rho, frame.difference).statistic)
    assert not {"f", "rho"}.intersection(dp.SINGLE)
