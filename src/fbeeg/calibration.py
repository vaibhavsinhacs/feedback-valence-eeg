"""Calibrate exact-design simulations to random valence slopes and trial residuals."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.stats import chi2

from fbeeg import geometry, stats


def primary_trials(trials, analysis):
    """Keep the symptom sample and match its standardized design and theta columns."""
    frame = geometry.design_trials(trials, analysis["datasets"]["ds003474"]["symptom_sample"],
                                   analysis["geometry"]["columns"])
    measure = analysis["reliability"]["measures"]["direct_theta_gain"]
    return frame.assign(theta=frame[measure["outcome"]], negative=frame[measure["predictor"]])


def study1_trials(features, training, analysis):
    """Match retained events to training stimuli and responses using onset, session and marker."""
    role = analysis["identifiability"]["calibration"]["study1_role"]
    decimals = analysis["external_behavior"]["onset_decimals"]
    eeg = features[features.analysis_role == role].copy()
    events = training[training.analysis_role == role].copy()
    for frame in [eeg, events]:
        frame["onset"] = frame.feedback_onset_s.round(decimals)
    keys = ["participant_id", "session_id", "onset", "feedback_marker"]
    cols = ["response_onset_s", "stimulus_onset_s", "response_time_s", "training_trial_index"]
    data = eeg.merge(events[keys + cols], how="left", on=keys, validate="one_to_one")
    data["rt"] = data.response_onset_s - data.stimulus_onset_s
    if data[cols].isna().any().any() or (data.rt <= 0).any():
        raise ValueError("Unmatched or invalid Study 1 training events")
    np.testing.assert_allclose(data.rt, data.response_time_s, atol=1e-10, rtol=0)
    data = data.sort_values(["participant_id", "session_id", "pooled_event_index"]).reset_index(drop=True)
    data["participant_id"] = data.participant_id + "/" + data.session_id
    for src, dest in [("negative_indicator", "valence_z"), ("rt", "rt_z"), ("training_trial_index", "progression_z")]:
        data[dest] = data.groupby("participant_id")[src].transform(lambda x: stats.zscore(x.to_numpy()))
    return data.assign(theta=data[analysis["external"]["feature"]], negative=data.negative_indicator)


def cross_products(frame):
    """Per-group cross products [X, y]'[X, y] with X = [1, valence, RT, progression]."""
    matrices = []
    for _, block in frame.groupby("participant_id"):
        z = block[["valence_z", "rt_z", "progression_z", "theta"]].to_numpy(float)
        np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-10)
        np.testing.assert_allclose(z.std(axis=0, ddof=1), 1, atol=1e-10)
        x = np.column_stack([np.ones(len(z)), z])
        matrices.append(x.T @ x)
    return np.stack(matrices)


def restricted_deviance(products, slope, residual, shared=0., independent=0.):
    """REML deviance (-2 restricted log likelihood up to a constant) and GLS coefficients.

    V = residual² I + Z L L' Z', Z = [1, valence], L = [[shared, independent], [slope, 0]] (intercept
    loadings default to zero). The determinant lemma and Woodbury identity allow singular L L'.
    """
    if residual <= 0:
        raise ValueError("Positive residual SD required")
    scale = residual**2
    factor = np.array([[shared, independent], [slope, 0.]])
    w = products[:, :, :2] @ factor
    small = np.eye(2) + factor.T @ w[:, :2] / scale
    info = (products - w @ np.linalg.solve(small, w.swapaxes(1, 2)) / scale).sum(axis=0) / scale
    beta = np.linalg.solve(info[:-1, :-1], info[:-1, -1])
    logdet = products[:, 0, 0].sum() * np.log(scale) + np.linalg.slogdet(small)[1].sum()
    return logdet + np.linalg.slogdet(info[:-1, :-1])[1] + info[-1, -1] - beta @ info[:-1, -1], beta


def fit_calibration(frame, level):
    """Slope-only REML with profile likelihood-ratio intervals and an unrestricted covariance check."""
    products = cross_products(frame)

    def objective(pair):
        return restricted_deviance(products, *pair)[0]

    bounds = [(0, None), (1e-6, None)]
    fit = minimize(objective, [.1, 1.], method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-14})
    if not fit.success:
        raise RuntimeError(fit.message)
    slope, residual = fit.x
    best, beta = restricted_deviance(products, *fit.x)
    target = best + chi2.ppf(level, 1)
    row = dict(groups=len(products), trials=len(frame), mean=beta[1], rt=beta[2], progression=beta[3],
               slope_sd=slope, residual_sd=residual, restricted_deviance=best)
    for j, name in enumerate(["slope", "residual"]):
        def profile(x):
            def cost(other):
                return objective((other, x) if j else (x, other))
            nuisance = minimize_scalar(cost, method="bounded", bounds=(bounds[1-j][0], 4.),
                                       options={"xatol": 1e-10})
            if not nuisance.success or nuisance.x > 3.99:
                raise RuntimeError("Profile optimization failed")
            return nuisance.fun - target

        low = bounds[j][0]
        row[name + "_lower"] = low if profile(low) <= 0 else brentq(profile, low, fit.x[j])
        row[name + "_upper"] = brentq(profile, fit.x[j], 4.)
    full = minimize(objective, [slope, residual, .01, .02], method="L-BFGS-B",
                    bounds=bounds + [(None, None), (0, None)], options={"ftol": 1e-14})
    if not full.success or abs(full.fun - best) > 1e-6 or np.hypot(*full.x[2:]) > 1e-6:
        raise RuntimeError(f"Full covariance check failed: {full}")
    return dict(**row, full_intercept_sd=np.hypot(*full.x[2:]), full_slope_sd=full.x[0],
                full_residual_sd=full.x[1], full_covariance=full.x[0]*full.x[2], full_deviance=full.fun)


def calibrated_settings(settings, fit, symptom):
    """Set mean and marginal SD on the empirical symptom distribution without adding variance twice."""
    target = settings["calibration"]["symptom_correlation"]
    slope = target * fit["slope_sd"] / symptom.std()
    return dict(settings, base_effect=fit["mean"] - slope * symptom.mean(), symptom_slope=slope,
                heterogeneity_sd=fit["slope_sd"] * np.sqrt(1 - target**2))


def split_reliability(frame, outcomes, minimum=None):
    """Spearman-Brown corrected split-half reliability of marginal valence slopes (odd/even, first/second).

    Outcomes are normalized over the full session. Primary half models include RT and progression;
    Study 1 uses within-session differences and requires ``minimum`` full-session trials per valence.
    Column zero is the observed theta, an independent alignment check.
    """
    data = np.column_stack([frame.theta, outcomes])
    rows = []
    for scheme in ("odd_even", "first_second"):
        values = []
        for _, part in frame.groupby("participant_id"):
            negative = part.negative.to_numpy()
            if minimum is not None and min(negative.sum(), len(part)-negative.sum()) < minimum:
                continue
            x = np.column_stack([np.ones(len(part)), negative])
            if minimum is None:
                x = np.column_stack([x, part.rt_z, part.progression_z])
            take = np.arange(2 * (len(part) // 2))
            halves = [take[::2], take[1::2]] if scheme == "odd_even" else np.split(take, 2)
            if any(np.linalg.matrix_rank(x[h]) != x.shape[1] for h in halves):
                raise ValueError("Non-estimable marginal half slope")
            values.append([np.linalg.pinv(x[h])[1] @ data[part.index[h]] for h in halves])
        v = np.array(values)
        corr = stats.pearson_columns(v[:, 0], v[:, 1])
        corrected = 2*corr / (1+corr)
        rows.append(pd.DataFrame(dict(split=scheme, groups=len(v), observed=corrected[0],
                                      replicate=np.arange(outcomes.shape[1]), simulated=corrected[1:])))
    return pd.concat(rows, ignore_index=True)


def study1_reliability(frame, fit, settings, minimum):
    """Simulate Study 1 using marginal Gaussian slopes, independent trial noise and no symptom proxy."""
    rng = np.random.default_rng([settings["calibration"]["seed"], 1])
    blocks = []
    for _, part in frame.groupby("participant_id"):
        slope = rng.normal(fit["mean"], fit["slope_sd"], settings["replicates"])
        noise = rng.normal(0, fit["residual_sd"], (len(part), len(slope)))
        blocks.append(stats.zscore_columns(part.valence_z.to_numpy()[:, None] * slope + noise))
    return split_reliability(frame, np.vstack(blocks), minimum)


def simulate_method(trials, analysis, fits, method):
    """Compare workflow 03 noise levels with both REML calibrations on the fixed primary design.

    Fitting procedures and the two calibrations share streams; the three benchmark levels keep
    their own workflow 03 stream.
    """
    from fbeeg import identifiability as sim
    from fbeeg.generator_comparison import ESTIMATORS, median_interval
    from scipy.stats import rankdata

    settings = analysis["identifiability"]
    spec = settings["calibration"]
    design, _, rng = sim.prepare_exact_design(trials, analysis["datasets"]["ds003474"]["symptom_sample"],
                                              analysis["geometry"], settings)
    records, outcomes, selections, summaries = [], {}, [], []
    for label in [*settings["noise_levels"], *fits]:
        if label in fits:
            cfg = calibrated_settings(settings, fits[label], design["symptom"])
            sd = fits[label]["residual_sd"]
            stream = np.random.default_rng([spec["seed"], 0])
        else:
            cfg, sd, stream = settings, settings["noise_levels"][label], rng
        for generator in settings["mechanisms"]:
            save = label in fits and generator == "valence"
            batch = sim.simulate_exact_design(design, generator, sd, cfg["replicates"], stream, cfg, return_outcome=save)
            if save:
                outcomes[label] = batch["outcome"]
            if label in fits:
                selections.append(dict(method=method, level=label, **batch["selection"]))
                summaries.extend(dict(method=method, level=label, **r) for r in batch["rows"])
            if generator not in ESTIMATORS:
                continue
            truth = batch["latent"]
            for kind, key in zip(["marginal", "joint"], ESTIMATORS[generator]):
                y = batch["estimates"][key]
                row = dict(method=method, level=label, noise_sd=sd, generator=generator, estimator=kind,
                           draws=cfg["replicates"], groups=len(truth))
                for name, values in [("pearson", stats.pearson_columns(truth, y)),
                                     ("spearman", stats.pearson_columns(rankdata(truth, axis=0), rankdata(y, axis=0)))]:
                    median, lo, hi = median_interval(values, spec["confidence_level"])
                    row.update({name: median, name+"_lower": lo, name+"_upper": hi})
                records.append(row)
    return pd.DataFrame(records), pd.DataFrame(summaries), pd.DataFrame(selections), outcomes
