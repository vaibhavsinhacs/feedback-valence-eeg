"""Compare pooled BIC selection with recovery of each generating participant slope."""
import numpy as np
import pandas as pd
from scipy.stats import binom, rankdata

from fbeeg import identifiability as sim, stats

JOINT = "joint_valence_signed_pe"
ESTIMATORS = {
    "valence": ("valence_direct", "valence_adjusted_for_pe"),
    "signed_pe": ("signed_pe_only", "signed_pe_adjusted_for_valence"),
}


def mixed_slopes(symptom, settings, correlation, rng):
    """Draw correlated normal slope pairs matching the marginal moments over observed symptom scores.

    Var(b) = s² Var(S) + h² for a uniform participant index; the slopes use u and r u + sqrt(1 - r²) v
    for independent normals u, v.
    """
    mean = settings["base_effect"] + settings["symptom_slope"] * symptom.mean()
    sd = np.hypot(settings["symptom_slope"] * symptom.std(), settings["heterogeneity_sd"])
    u, v = rng.normal(size=(2, len(symptom), settings["replicates"]))
    wv, wp = settings["mixed_weights"]
    return {"valence": wv * (mean + sd * u),
            "signed_pe": wp * (mean + sd * (correlation * u + np.sqrt(1 - correlation**2) * v))}


def mixed_batch(design, settings, correlation, noise, rng):
    """Generate bV*V + bPE*PE, add trial noise and fit the same standardized outcomes as workflow 03."""
    slopes = mixed_slopes(design["symptom"], settings, correlation, rng)
    signal = sum(sim.mechanism_signal(design["trials"], b, key, settings["mixed_weights"])
                 for key, b in slopes.items())
    y = sim.standardize_within_participant(signal + noise * rng.normal(size=signal.shape),
                                           design["participant_slices"])
    return slopes, dict(selected=sim.select_model_bic(design, y, settings["models"], settings["bic_floor"]),
                        signal_rms=np.sqrt(np.mean(signal**2, axis=0)),
                        estimates=sim.participant_coefficients(design, y))


def recovery_draws(slopes, batch, models):
    """One row per draw and active target; selected recovery is NaN when BIC omits the target slope."""
    winner = np.asarray(models)[batch["selected"]]
    rows = []
    for target, truth in slopes.items():
        single, joint = ESTIMATORS[target]
        both = batch["estimates"][joint]
        included = (winner == target) | (winner == JOINT)
        selected = np.where(winner == target, batch["estimates"][single], both)
        data = dict(draw=np.arange(len(winner)), winner=winner, target=target,
                    included=included, signal_rms=batch["signal_rms"])
        fits = {"joint": both, "selected": selected}
        if len(slopes) == 2:
            fits.update({key: batch["estimates"][name] for key, (name, _) in ESTIMATORS.items()})
        for label, values in fits.items():
            for metric, a, b in [("pearson", truth, values),
                                 ("spearman", rankdata(truth, axis=0), rankdata(values, axis=0))]:
                result = stats.pearson_columns(a, b)
                if not np.isfinite(result).all():
                    raise ValueError("Undefined correlation for a fitted coefficient")
                if label == "selected":
                    result[~included] = np.nan
                data[f"{label}_{metric}"] = result
        rows.append(pd.DataFrame(data))
    return pd.concat(rows, ignore_index=True)


def run_method(trials, analysis, method):
    """Replay the full simulation stream for pure cases and generate paired mixed cases across methods."""
    settings = analysis["identifiability"]
    spec = settings["generator_comparison"]
    design, _, rng = sim.prepare_exact_design(trials, analysis["datasets"]["ds003474"]["symptom_sample"],
                                             analysis["geometry"], settings)
    blocks = []
    for i, (noise_id, noise) in enumerate(settings["noise_levels"].items()):
        for mechanism in settings["mechanisms"]:
            batch = sim.simulate_exact_design(design, mechanism, noise, settings["replicates"], rng, settings)
            if mechanism in ESTIMATORS:
                rows = recovery_draws({mechanism: batch["latent"]}, batch, settings["models"])
                blocks.append(rows.assign(generator=mechanism, noise_id=noise_id))
        for j, r in enumerate(spec["correlations"]):
            stream = np.random.default_rng([spec["seed"], i, j])
            slopes, batch = mixed_batch(design, settings, r, noise, stream)
            rows = recovery_draws(slopes, batch, settings["models"])
            blocks.append(rows.assign(generator=f"mixed_{r:+.1f}", noise_id=noise_id))
    return pd.concat(blocks, ignore_index=True).assign(method=method, n=design["n_participants"])


def median_interval(x, level):
    """Median and distribution-free Monte Carlo interval by inverting the binomial sign test."""
    ordered = np.sort(x)
    n = len(ordered)
    if not n:
        return np.nan, np.nan, np.nan
    k = int(binom.ppf((1 - level) / 2, n, .5))
    if k == 0:
        return np.median(ordered), -1., 1.
    return np.median(ordered), ordered[k - 1], ordered[-k]


def summarize(draws, settings):
    """Summarize BIC counts once per draw and compare selected, matched joint and all joint medians."""
    keys = ["method", "noise_id", "generator"]
    selection, recovery = [], []
    for values, frame in draws.groupby(keys, sort=False):
        cell = dict(zip(keys, values))
        unique = frame.drop_duplicates("draw")
        n = settings["replicates"]
        if len(unique) != n or frame.groupby("draw").winner.nunique().max() != 1:
            raise ValueError("Incomplete or inconsistent BIC draws")
        for model in settings["models"]:
            wins = (unique.winner == model).sum()
            rate = wins / n
            selection.append(dict(**cell, model=model, count=wins, draws=n, rate=rate,
                                  mcse=np.sqrt(rate * (1 - rate) / n), mean_signal_rms=unique.signal_rms.mean()))
        for target, data in frame.groupby("target", sort=False):
            if len(data) != n:
                raise ValueError("Incomplete target")
            for label in ["selected", "matched", "joint"]:
                subset = data if label == "joint" else data[data.included]
                row = dict(**cell, target=target, estimator=label, draws=len(subset))
                for metric in ("pearson", "spearman"):
                    col = ("selected" if label == "selected" else "joint") + "_" + metric
                    mid, lo, hi = median_interval(subset[col], settings["generator_comparison"]["confidence_level"])
                    row.update({metric: mid, metric + "_lower": lo, metric + "_upper": hi})
                recovery.append(row)
    return pd.DataFrame(selection), pd.DataFrame(recovery)


def single_recovery(draws, settings):
    """Cross each mixed generating slope with each single-predictor fit over all BIC outcomes."""
    keys = ["method", "noise_id", "generator", "target"]
    mixed = draws[draws.generator.str.startswith("mixed_")]
    rows = []
    for values, frame in mixed.groupby(keys, sort=False):
        if len(frame) != settings["replicates"] or frame.draw.duplicated().any():
            raise ValueError("Incomplete mixed generator draws")
        for fit in ESTIMATORS:
            row = dict(zip(keys, values), estimator=fit, draws=len(frame))
            for metric in ("pearson", "spearman"):
                x = frame[fit + "_" + metric]
                if not np.isfinite(x).all():
                    raise ValueError("Invalid single-predictor recovery")
                mid, lo, hi = median_interval(x, settings["generator_comparison"]["confidence_level"])
                row.update({metric: mid, metric + "_lower": lo, metric + "_upper": hi})
            rows.append(row)
    return pd.DataFrame(rows)
