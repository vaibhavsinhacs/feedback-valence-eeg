"""Predict joint PE slope errors across repeated participant designs."""
import numpy as np
import pandas as pd
from scipy.special import expit

from fbeeg.identifiability import prepare_exact_design, simulate_exact_design

SINGLE = ["r", "vif", "partial_vif", "condition_number", "residual_pe_sd"]
MODELS = {name: [name] for name in SINGLE}
MODELS.update(marginal=["vif", "r"], adjusted=["residual_pe_sd", "condition_number"])


def design_outcomes(trials, analysis):
    """Adjusted signed-PE slope errors per design at the target noise level, replaying the simulation stream.

    The same PE is used in generation and estimation.
    """
    settings = analysis["identifiability"]
    design, frame, rng = prepare_exact_design(trials, analysis["datasets"]["ds003474"]["symptom_sample"],
                                               analysis["geometry"], settings)
    target = analysis["diagnostic_prediction"]["noise"]
    for noise, sd in settings["noise_levels"].items():
        for mechanism in settings["mechanisms"]:
            batch = simulate_exact_design(design, mechanism, sd, settings["replicates"], rng, settings)
            if noise == target and mechanism == "signed_pe":
                slope = batch["latent"] / batch["response_sd"]
                estimates = batch["estimates"]["signed_pe_adjusted_for_valence"]
                frame["mae"] = np.abs(estimates - slope).mean(axis=1)
                frame["positive"] = (slope > 0).sum(axis=1)
                frame["reversals"] = ((slope > 0) & (estimates < 0)).sum(axis=1)
                frame["rate"] = frame.reversals / frame.positive
                frame["vif"] = 1 / (1 - frame.r**2)
                frame["recovery_check"] = next(r["recovery_median"] for r in batch["rows"]
                                                if r["estimator_id"] == "signed_pe_adjusted_for_valence")
                return frame
    raise ValueError("Missing target condition")


def midrank_matrix(x):
    """Pairwise comparisons whose weighted sum gives the empirical mid-distribution."""
    return (x[:, None] > x).astype(float) + 0.5 * (x[:, None] == x)


def standardize(x, weights):
    """Center and scale each rank vector over training observations with multiplicities."""
    n = weights.sum(axis=1, keepdims=True)
    centered = x - (weights * x).sum(axis=1, keepdims=True) / n
    return centered / np.sqrt((weights * centered**2).sum(axis=1, keepdims=True) / n)


def fit_folds(x, weights, y, event, penalty):
    """Batched frequency-weighted OLS and logistic Newton fits, with unpenalized intercepts."""
    xt = x.swapaxes(1, 2)
    gram = (xt * weights[:, None, :]) @ x
    rhs = (xt * weights[:, None, :]) @ y
    # The two marginal ranks can span the same column space.
    beta = (np.linalg.pinv(gram, hermitian=True) @ rhs[..., None])[..., 0]
    ridge = np.eye(x.shape[-1]) * penalty
    ridge[0, 0] = 0
    coefs = np.zeros_like(beta)
    for _ in range(50):
        prob = expit((x @ coefs[..., None])[..., 0])
        curvature = weights * prob * (1 - prob)
        h = (xt * curvature[:, None, :]) @ x + ridge
        gradient = (xt @ (weights * (prob - event))[..., None])[..., 0] + coefs @ ridge
        step = np.linalg.solve(h, gradient[..., None])[..., 0]
        coefs -= step
        if np.max(np.abs(step)) < 1e-10:
            return beta, coefs
    raise RuntimeError("Logistic regression failed to converge")


def evaluate_batch(frame, counts, spec, sensitivity=False):
    """Refit leave-one-participant-out models for each bootstrap multiplicity vector.

    Rows are sorted by participant then method. Every duplicate of the test
    participant is excluded from the rank transform and both fits.
    """
    b, g = counts.shape
    n = len(frame)
    m = n // g
    groups = np.arange(n) // m
    w = counts[:, groups].astype(float)
    sample, held = np.nonzero(counts)
    train = w[sample] * (groups != held[:, None])
    test = held[:, None] * m + np.arange(m)
    y = frame.mae.to_numpy()
    rate = frame.rate.to_numpy()
    event = (rate > spec["threshold"]).astype(float)
    if np.any((train @ event == 0) | (train @ (1 - event) == 0)):
        raise ValueError("A training fold lacks one class")
    stats = {}
    ranks = {}
    for name in SINGLE + ["mae", "rate"]:
        rank = midrank_matrix(frame[name].to_numpy())
        ranks[name] = standardize(w @ rank.T, w)
    features = {}
    for name in SINGLE:
        for outcome in ("mae", "rate"):
            stats[name, outcome] = np.sum(w * ranks[name] * ranks[outcome], axis=1) / n
        features[name] = standardize(train @ midrank_matrix(frame[name].to_numpy()).T, train)
    predictions = {}
    scores = ["r2", "auc"]
    if sensitivity:
        if (y <= 0).any():
            raise ValueError("Log error requires strictly positive MAE")
        # The mid-distribution uses only training outcomes, including for test scores.
        rank_y = (train @ midrank_matrix(y).T) / train.sum(axis=1, keepdims=True)
        targets = np.stack([np.broadcast_to(np.log(y), train.shape), rank_y], axis=2)
        fold = np.arange(len(sample))[:, None]
        observed = np.zeros((b, n, 2))
        observed[sample[:, None], test] = targets[fold, test]
        avg = (w[..., None] * observed).sum(axis=1, keepdims=True) / n
        total_y = (w[..., None] * (observed - avg)**2).sum(axis=1)
        scores.extend(["log_r2", "rank_r2"])
    for model, names in MODELS.items():
        x = np.stack([np.ones_like(train)] + [features[k] for k in names], axis=-1)
        beta, coef = fit_folds(x, train, y, event, spec["penalty"])
        x_test = x[np.arange(len(sample))[:, None], test]
        error, risk = np.zeros((2, b, n))
        error[sample[:, None], test] = (x_test @ beta[..., None])[..., 0]
        risk[sample[:, None], test] = expit((x_test @ coef[..., None])[..., 0])
        predictions[model] = (error, risk)
        total = np.sum(w * (y - (w @ y / n)[:, None])**2, axis=1)
        stats[model, "r2"] = 1 - np.sum(w * (y - error)**2, axis=1) / total
        if sensitivity:
            xtw = x.swapaxes(1, 2) * train[:, None, :]
            coefficients = np.linalg.pinv(xtw @ x, hermitian=True) @ (xtw @ targets)
            fitted = np.zeros_like(observed)
            fitted[sample[:, None], test] = x_test @ coefficients
            values = 1 - (w[..., None] * (observed - fitted)**2).sum(axis=1) / total_y
            stats[model, "log_r2"], stats[model, "rank_r2"] = values.T
            predictions[model] = (error, risk, fitted[:, :, 0], fitted[:, :, 1])
        # Weighted Mann-Whitney probability, giving half credit to tied scores.
        win = risk[:, event == 1, None] - risk[:, None, event == 0]
        pairs = w[:, event == 1, None] * w[:, None, event == 0]
        stats[model, "auc"] = (pairs * ((win > 0) + .5 * (win == 0))).sum(axis=(1, 2)) / pairs.sum(axis=(1, 2))
    for model in [*SINGLE, "adjusted"]:
        for reference in (["marginal"] if model == "adjusted" else ["r", "vif"]):
            for score in scores:
                stats[model, score + "_minus_" + reference] = stats[model, score] - stats[reference, score]
    return stats, predictions


def evaluate(frame, spec, sensitivity=False):
    """Point predictions and paired participant-bootstrap percentile intervals, refitting per replicate."""
    frame = frame.sort_values(["participant_id", "method"]).reset_index(drop=True)
    groups = frame.groupby("participant_id").method.apply(list)
    if len(groups) != 46 or any(names != sorted(spec["procedures"]) for names in groups):
        raise ValueError("Incomplete participant-by-procedure designs")
    if not np.isfinite(frame[SINGLE + ["mae", "rate"]]).all().all():
        raise ValueError("Missing or non-finite design data")
    g = len(groups)
    point, predicted = evaluate_batch(frame, np.ones((1, g), int), spec, sensitivity)
    for name, (error, risk, *extra) in predicted.items():
        frame[f"{name}_mae"] = error[0]
        frame[f"{name}_risk"] = risk[0]
        if sensitivity:
            frame[f"{name}_log_mae"] = extra[0][0]
            frame[f"{name}_rank_mae"] = extra[1][0]
    rng = np.random.default_rng(spec["seed"])
    counts = rng.multinomial(g, np.full(g, 1 / g), size=spec["replicates"])
    draws = []
    for start in range(0, len(counts), spec["batch"]):
        batch, _ = evaluate_batch(frame, counts[start:start + spec["batch"]], spec, sensitivity)
        draws.append(pd.DataFrame(batch))
    dist = pd.concat(draws, ignore_index=True)
    if not np.isfinite(dist).all().all():
        raise ValueError("Non-finite bootstrap results")
    records = []
    for (name, metric), estimate in point.items():
        lo, hi = np.quantile(dist[name, metric], spec["interval"])
        records.append(dict(model=name, metric=metric, estimate=estimate.item(), lower=lo, upper=hi))
    dist.columns = ["__".join(key) for key in dist]
    return dict(summary=pd.DataFrame(records), predictions=frame, bootstrap=dist)


def error_diagnostics(frame, spec):
    """Decompose raw MAE variation and SSE, and score the training-prevalence-only classifier."""
    from scipy.stats import skew

    extreme = (frame.method == "unconstrained_ml") & (frame.condition_number > spec["extreme_condition"])
    event = (frame.rate > spec["threshold"]).astype(int)
    group = event.groupby(frame.participant_id)
    prob = (event.sum() - group.transform("sum")) / (len(event) - group.transform("size"))
    auc = midrank_matrix(prob.to_numpy())[np.ix_(event == 1, event == 0)].mean()
    row = dict(n_extreme=extreme.sum(), skewness=skew(frame.mae, bias=False),
               prevalence_auc=auc)
    for label, pred in [("centered", frame.mae.mean()), ("marginal", frame.marginal_mae),
                        ("adjusted", frame.adjusted_mae)]:
        squared = (frame.mae - pred)**2
        row[label + "_share"] = squared[extreme].sum() / squared.sum()
    return pd.DataFrame([row])
