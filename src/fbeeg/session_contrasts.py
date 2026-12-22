"""Session-level feedback-valence effects (session fixed effects with CR1 errors; mean session contrast
by sign flip and session bootstrap) and split-half contrast reliability (ds004532). Trial tables
passed here must be ordered by session and, within session, by trial order.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sps

from fbeeg import regression, stats

SESSION = ["participant_id", "session_id"]


def session_label(participant_id: Any, session_id: Any) -> str:
    """Cluster label of a participant-session."""
    return f"{participant_id}::{session_id}"


def session_valence_counts(trials: pd.DataFrame, thresholds: Mapping[str, int], cohort_column: str = "analysis_role") -> pd.DataFrame:
    """Positive and negative trial counts per session, with a flag per ``thresholds`` name -> n.

    A flag is True when the session has at least n trials of each valence.
    """
    rows = []
    for (participant, session), frame in trials.groupby(SESSION, sort=True):
        valence = frame["feedback_valence"].astype(str)
        positive = int(valence.eq("positive").sum())
        negative = int(valence.eq("negative").sum())
        row = {
            cohort_column: str(frame[cohort_column].iloc[0]),
            "participant_id": str(participant),
            "session_id": str(session),
            "positive_trials": positive,
            "negative_trials": negative,
        }
        for name, n in thresholds.items():
            row[name] = bool(positive >= n and negative >= n)
        rows.append(row)
    return pd.DataFrame(rows)


def session_contrasts(trials: pd.DataFrame, outcome: str, cohort_column: str = "analysis_role") -> pd.DataFrame:
    """Session contrast c_s = mean(outcome | negative) - mean(outcome | positive).

    Sessions in sorted (participant, session) order; raises if a session lacks either valence.
    """
    rows = []
    for (participant, session), frame in trials.groupby(SESSION, sort=True):
        valence = frame["feedback_valence"]
        positive = pd.to_numeric(frame.loc[valence.eq("positive"), outcome], errors="raise").to_numpy(dtype=float)
        negative = pd.to_numeric(frame.loc[valence.eq("negative"), outcome], errors="raise").to_numpy(dtype=float)
        if len(positive) == 0 or len(negative) == 0:
            raise RuntimeError(f"Session {participant} {session} lacks one valence.")
        rows.append(
            {
                cohort_column: str(frame[cohort_column].iloc[0]),
                "participant_id": str(participant),
                "session_id": str(session),
                "positive_trials": int(len(positive)),
                "negative_trials": int(len(negative)),
                "positive_mean": float(np.mean(positive)),
                "negative_mean": float(np.mean(negative)),
                "contrast": float(np.mean(negative) - np.mean(positive)),
            }
        )
    return pd.DataFrame(rows)


def session_fixed_effect_cr1(
    trials: pd.DataFrame,
    outcome: np.ndarray,
    level: float = 0.95,
    indicator: str = "negative_indicator",
    covariates: Sequence[str] = (),
) -> dict[str, Any]:
    """Valence effect with session fixed effects and CR1 cluster-robust errors.

    y_i = a_s(i) + b neg_i + z_i'gamma + e_i, one intercept per session; b_hat by
    ``numpy.linalg.solve`` of the normal equations. V = c (X'X)^-1 [sum_s X_s'u_s u_s'X_s] (X'X)^-1,
    c = G/(G-1) (N-1)/(N-K), K = G + 1 + covariates (Cameron and Miller 2015); t test with G - 1
    df, interval b_hat +/- t_q SE, q = 1 - (1 - level)/2. The within-session (demeaned) estimate
    of b is reported as a check.
    """
    frame = trials.reset_index(drop=True)
    y = np.asarray(outcome, dtype=float)
    if len(y) != len(frame) or not np.isfinite(y).all():
        raise RuntimeError("Invalid fixed-effects outcome.")
    negative = pd.to_numeric(frame[indicator], errors="raise").to_numpy(dtype=float)
    labels = np.asarray(
        [session_label(p, s) for p, s in zip(frame["participant_id"].astype(str), frame["session_id"].astype(str))],
        dtype=object,
    )
    levels = np.asarray(sorted(set(labels.tolist())), dtype=object)
    mapping = {label: i for i, label in enumerate(levels)}
    codes = np.asarray([mapping[label] for label in labels], dtype=int)
    n, g = len(frame), len(levels)
    k = g + 1 + len(covariates)
    x = np.zeros((n, k), dtype=float)
    x[np.arange(n), codes] = 1.0
    if covariates:
        x[:, g:-1] = frame[list(covariates)].to_numpy(dtype=float)
    x[:, -1] = negative
    rank = int(np.linalg.matrix_rank(x))
    if rank != k:
        raise RuntimeError("The fixed-effects design is rank deficient.")
    if g <= 1 or n <= k:
        raise RuntimeError("CR1 correction is not estimable.")
    xtx = x.T @ x
    beta = np.linalg.solve(xtx, x.T @ y)
    residual = y - x @ beta
    bread = np.linalg.inv(xtx)
    meat = regression.cluster_meat(x, residual, codes, stacked=True)
    factor = float((g / (g - 1)) * ((n - 1) / (n - k)))
    covariance = factor * bread @ meat @ bread
    estimate = float(beta[-1])
    variance = float(covariance[-1, -1])
    if not np.isfinite(variance) or variance < 0.0:
        raise RuntimeError("Invalid CR1 variance.")
    se = float(math.sqrt(max(variance, 0.0)))
    if not np.isfinite(se) or se <= 0.0:
        raise RuntimeError("Invalid CR1 standard error.")
    df = int(g - 1)
    t_value = float(estimate / se)
    p_value = float(2.0 * sps.t.sf(abs(t_value), df=df))
    q = stats.central_probabilities(level)[1]
    critical = float(sps.t.ppf(q, df=df))

    y_within = regression.demean_by_group(y, codes)
    x_within = regression.demean_by_group(negative, codes)
    if covariates:
        predictors = regression.demean_by_group(x[:, g:], codes)
        within_estimate = float(np.linalg.lstsq(predictors, y_within, rcond=None)[0][-1])
    else:
        within_estimate = float(np.dot(x_within, y_within) / float(np.dot(x_within, x_within)))
    return {
        "n_trials": n,
        "n_sessions": g,
        "n_parameters": k,
        "rank": rank,
        "xtx_condition_number": float(np.linalg.cond(xtx)),
        "estimate": estimate,
        "within_estimate": within_estimate,
        "estimate_minus_within": float(estimate - within_estimate),
        "cr1_factor": factor,
        "se": se,
        "t": t_value,
        "df": df,
        "p": p_value,
        "ci_lower": float(estimate - critical * se),
        "ci_upper": float(estimate + critical * se),
    }


def contrast_randomization(
    contrasts: np.ndarray,
    signflip_seed: int,
    signflip_replicates: int,
    bootstrap_seed: int,
    bootstrap_replicates: int,
    level: float,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Sign-flip test and session bootstrap of the mean session contrast.

    The summary also holds the contrast SD (ddof=1) and SE = SD / sqrt(G). Returns
    (summary, sign-flip means, bootstrap means).
    """
    contrasts = np.asarray(contrasts, dtype=float)
    if len(contrasts) < 2 or not np.isfinite(contrasts).all():
        raise RuntimeError("Invalid session contrast vector.")
    signflip, signflip_draws = stats.sign_flip_test(contrasts, signflip_seed, signflip_replicates)
    bootstrap, bootstrap_draws = stats.bootstrap_mean(contrasts, bootstrap_seed, bootstrap_replicates, level)
    summary = {
        "n_sessions": signflip["n"],
        "mean_contrast": signflip["mean"],
        "contrast_sd": float(np.std(contrasts, ddof=1)),
        "contrast_se": float(sps.sem(contrasts, ddof=1)),
        **{k: v for k, v in signflip.items() if k.startswith("signflip")},
        **bootstrap,
        "confidence_level": level,
    }
    return summary, signflip_draws, bootstrap_draws


def session_half_contrasts(
    trials: pd.DataFrame,
    outcome: str,
    scheme: str,
    order_column: str = "pooled_event_index",
    cohort_column: str = "analysis_role",
) -> pd.DataFrame:
    """Session contrasts in two halves of each session's trials.

    Trials ordered by ``order_column``; the first n_even = 2 floor(n/2) are split by rank k into
    odd/even or first/second (k <= n_even/2 vs later). Half contrast = mean(negative) -
    mean(positive); raises if a half lacks either valence.
    """
    if scheme not in {"odd_even", "first_second"}:
        raise ValueError(f"Unknown split scheme: {scheme}")
    rows = []
    for (participant, session), frame in trials.groupby(SESSION, sort=True):
        frame = frame.sort_values(order_column).reset_index(drop=True)
        split_n = int(2 * (len(frame) // 2))
        frame = frame.iloc[:split_n]
        rank = np.arange(1, split_n + 1, dtype=int)
        if scheme == "odd_even":
            halves = [("odd", rank % 2 == 1), ("even", rank % 2 == 0)]
        else:
            halves = [("first", rank <= split_n // 2), ("second", rank > split_n // 2)]
        row: dict[str, Any] = {
            cohort_column: str(frame[cohort_column].iloc[0]),
            "participant_id": str(participant),
            "session_id": str(session),
            "split_scheme": scheme,
            "split_trials": split_n,
        }
        for position, (name, mask) in enumerate(halves, start=1):
            half = frame.loc[mask]
            valence = half["feedback_valence"]
            positive = pd.to_numeric(half.loc[valence.eq("positive"), outcome], errors="raise").to_numpy(dtype=float)
            negative = pd.to_numeric(half.loc[valence.eq("negative"), outcome], errors="raise").to_numpy(dtype=float)
            if len(positive) == 0 or len(negative) == 0:
                raise RuntimeError(f"{participant} {session}: one valence absent in {scheme} {name}.")
            row.update(
                {
                    f"half_{position}": name,
                    f"half_{position}_positive_trials": int(len(positive)),
                    f"half_{position}_negative_trials": int(len(negative)),
                    f"half_{position}_contrast": float(np.mean(negative) - np.mean(positive)),
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def half_contrast_reliability(
    half_contrasts: pd.DataFrame,
    indices: np.ndarray,
    point_sb_tolerance: float,
    bootstrap_sb_tolerance: float,
    level: float = 0.95,
    probabilities: Sequence[float] | None = None,
    minimum_valid: int = 0,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Split-half reliability of session contrasts with a session bootstrap.

    r = Pearson r of half-1 and half-2 contrasts (inner-product form), r_SB = 2r/(1+r); the
    Spearman point estimate steps up the average-rank correlation the same way. Pearson bootstrap
    resamples are the rows of ``indices`` (replicates, n_sessions); percentile intervals at
    ``level`` or ``probabilities``. Raises if fewer than ``minimum_valid`` bootstrap r_SB are
    finite. Returns (summary, bootstrap r, bootstrap r_SB).
    """
    x = half_contrasts["half_1_contrast"].to_numpy(dtype=float)
    y = half_contrasts["half_2_contrast"].to_numpy(dtype=float)
    r = stats.pearson(x, y, stats.TINY, inner_product=True)
    rho = stats.spearman(x, y)
    r_sb = stats.spearman_brown(r, point_sb_tolerance)
    boot_r = stats.pearson_rows(x[indices], y[indices], stats.TINY)
    boot_sb = stats.spearman_brown(boot_r, bootstrap_sb_tolerance)
    interval_r = stats.percentile_interval(boot_r, level, probabilities)
    interval_sb = stats.percentile_interval(boot_sb, level, probabilities)
    if interval_sb["n_valid"] < minimum_valid:
        raise RuntimeError("Too few valid reliability bootstrap replicates.")
    summary = {
        "n_sessions": int(len(half_contrasts)),
        "pearson_r": r,
        "spearman_brown": r_sb,
        "spearman_r": rho,
        "spearman_brown_spearman": stats.spearman_brown(rho, point_sb_tolerance),
        "bootstrap_replicates": int(indices.shape[0]),
        "pearson_valid": interval_r["n_valid"],
        "pearson_ci_lower": interval_r["lower"],
        "pearson_ci_upper": interval_r["upper"],
        "spearman_brown_valid": interval_sb["n_valid"],
        "spearman_brown_valid_fraction": interval_sb["valid_fraction"],
        "spearman_brown_ci_lower": interval_sb["lower"],
        "spearman_brown_ci_upper": interval_sb["upper"],
    }
    return summary, boot_r, boot_sb


def fixed_count_reliability(
    trials: pd.DataFrame,
    cohorts: Mapping[int, Sequence[tuple[str, str]]],
    outcome: str,
    draws: int,
    seed: int,
    valence_order: Sequence[str],
    sb_tolerance: float,
    order_column: str = "pooled_event_index",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split-half reliability of session contrasts at fixed balanced trial counts.

    One ``default_rng(seed)`` serves all counts in ``cohorts`` order (count -> sorted session
    keys). Per draw, session and valence in ``valence_order``: :func:`fbeeg.stats.shuffled_sample`
    of ``count`` trials, the first count//2 forming half 1. r is the Pearson r of the half
    contrasts mean(negative) - mean(positive) across sessions, r_SB its Spearman-Brown step-up.
    Returns (draw table, summary with medians and 2.5/97.5 percentiles).
    """
    rng = np.random.default_rng(seed)
    draw_rows = []
    summary_rows = []
    for count, keys in cohorts.items():
        values: dict[tuple[str, str], dict[str, np.ndarray]] = {}
        for key in keys:
            participant, session = key
            frame = trials.loc[
                trials["participant_id"].astype(str).eq(participant) & trials["session_id"].astype(str).eq(session)
            ].sort_values(order_column)
            valence = frame["feedback_valence"]
            entry = {
                v: pd.to_numeric(frame.loc[valence.eq(v), outcome], errors="raise").to_numpy(dtype=float)
                for v in ("positive", "negative")
            }
            if len(entry["positive"]) < count or len(entry["negative"]) < count:
                raise RuntimeError(f"{participant} {session} has fewer than {count} trials of a valence.")
            values[key] = entry
        if len(keys) < 2:
            raise RuntimeError(f"Count {count} has fewer than two sessions.")
        half_count = int(count // 2)
        level_r, level_sb = [], []
        for draw in range(1, draws + 1):
            half_1, half_2 = [], []
            for key in keys:
                halves = {}
                for valence in valence_order:
                    pool = values[key][valence]
                    selected = stats.shuffled_sample(pool, count, rng)
                    halves[valence] = (selected[:half_count], selected[half_count:])
                half_1.append(float(np.mean(halves["negative"][0]) - np.mean(halves["positive"][0])))
                half_2.append(float(np.mean(halves["negative"][1]) - np.mean(halves["positive"][1])))
            r = stats.pearson(np.asarray(half_1, dtype=float), np.asarray(half_2, dtype=float), stats.TINY, inner_product=True)
            r_sb = stats.spearman_brown(r, sb_tolerance)
            level_r.append(r)
            level_sb.append(r_sb)
            draw_rows.append(
                {
                    "count_per_valence": count,
                    "draw": draw,
                    "n_sessions": len(keys),
                    "pearson_r": r,
                    "spearman_brown": r_sb,
                }
            )
        r_valid = np.asarray(level_r, dtype=float)
        r_valid = r_valid[np.isfinite(r_valid)]
        sb_valid = np.asarray(level_sb, dtype=float)
        sb_valid = sb_valid[np.isfinite(sb_valid)]
        if len(r_valid) == 0 or len(sb_valid) == 0:
            raise RuntimeError(f"Count {count} has no defined reliability draws.")
        summary_rows.append(
            {
                "count_per_valence": count,
                "n_sessions": len(keys),
                "draws": draws,
                "seed": seed,
                "pearson_valid": len(r_valid),
                "pearson_median": float(np.median(r_valid)),
                "pearson_2p5": float(np.quantile(r_valid, 0.025)),
                "pearson_97p5": float(np.quantile(r_valid, 0.975)),
                "spearman_brown_valid": len(sb_valid),
                "spearman_brown_median": float(np.median(sb_valid)),
                "spearman_brown_2p5": float(np.quantile(sb_valid, 0.025)),
                "spearman_brown_97p5": float(np.quantile(sb_valid, 0.975)),
            }
        )
    return pd.DataFrame(draw_rows), pd.DataFrame(summary_rows)


def feature_validation(
    trials: pd.DataFrame,
    reliability_sessions: Sequence[tuple[str, str]],
    cohorts: Sequence[str],
    columns: Mapping[str, str],
    reference_feature: str,
    families: Mapping[str, Sequence[str]],
    contrasts: Mapping[str, Sequence[str]],
    reliability_features: Sequence[str],
    comparison: Sequence[str],
    signflip_seed: int,
    signflip_replicates: int,
    bootstrap_seed: int,
    bootstrap_replicates: int,
    interval_probabilities: Sequence[float],
    sb_tolerance: float,
    minimum_valid_fraction: float,
    cohort_column: str = "analysis_role",
) -> dict[str, pd.DataFrame]:
    """Valence effects and split-half reliability for a set of trial features.

    For cohort i in order: fixed-effects CR1 fits (:func:`session_fixed_effect_cr1`) of the
    reference and every ``families`` feature, Holm-adjusted (Holm 1979) within family; a sign-flip
    test of each family feature's mean session contrast with seed ``signflip_seed + i``; and fits of
    each left-minus-right ``contrasts`` difference, Holm-adjusted across contrasts. Reliability:
    one ``default_rng(bootstrap_seed)`` draws an index matrix per cohort x split scheme (in that
    order), shared by all ``reliability_features``; ``comparison`` = (a, b) gives the paired
    bootstrap interval of r_SB(a) - r_SB(b).
    """
    results, signflip_rows, signflip_draws, contrast_rows, session_parts = [], [], [], [], []
    for cohort_index, cohort in enumerate(cohorts):
        frame = trials.loc[trials[cohort_column].eq(cohort)].copy()
        anchor = session_fixed_effect_cr1(frame, frame[columns[reference_feature]].to_numpy(dtype=float))
        results.append({cohort_column: cohort, "family": "reference", "feature": reference_feature, **anchor})
        feature_fits = {}
        for family, features in families.items():
            positions = []
            for feature in features:
                if feature not in feature_fits:
                    feature_fits[feature] = session_fixed_effect_cr1(frame, frame[columns[feature]].to_numpy(dtype=float))
                    session_table = session_contrasts(frame, columns[feature], cohort_column)
                    session_table["feature"] = feature
                    session_parts.append(session_table)
                    summary, draws = stats.sign_flip_test(
                        session_table["contrast"].to_numpy(dtype=float), signflip_seed + cohort_index, signflip_replicates
                    )
                    signflip_rows.append({cohort_column: cohort, "feature": feature, **summary})
                    signflip_draws.append(pd.DataFrame({cohort_column: cohort, "feature": feature,
                                                       "draw": np.arange(1, len(draws) + 1), "mean": draws}))
                positions.append(len(results))
                results.append({cohort_column: cohort, "family": family, "feature": feature, **feature_fits[feature]})
            adjusted = stats.holm_adjust(np.asarray([results[p]["p"] for p in positions]))
            for p, value in zip(positions, adjusted):
                results[p]["p_holm_family"] = float(value)
        positions = []
        for contrast, (left, right) in contrasts.items():
            values = frame[columns[left]].to_numpy(dtype=float) - frame[columns[right]].to_numpy(dtype=float)
            fit = session_fixed_effect_cr1(frame, values)
            positions.append(len(contrast_rows))
            contrast_rows.append({cohort_column: cohort, "contrast": contrast, "left": left, "right": right, **fit})
        adjusted = stats.holm_adjust(np.asarray([contrast_rows[p]["p"] for p in positions]))
        for p, value in zip(positions, adjusted):
            contrast_rows[p]["p_holm_contrasts"] = float(value)

    keys = set((str(p), str(s)) for p, s in reliability_sessions)
    reliability_trials = trials.loc[
        [(str(p), str(s)) in keys for p, s in zip(trials["participant_id"], trials["session_id"])]
    ].copy()
    rng = np.random.default_rng(bootstrap_seed)
    reliability_rows, half_parts, draw_parts, paired = [], [], [], {}
    for cohort in cohorts:
        frame = reliability_trials.loc[reliability_trials[cohort_column].eq(cohort)].copy()
        n_sessions = frame.groupby(SESSION).ngroups
        for scheme in ("odd_even", "first_second"):
            indices = stats.bootstrap_indices(n_sessions, bootstrap_replicates, rng)
            for feature in reliability_features:
                halves = session_half_contrasts(frame, columns[feature], scheme, cohort_column=cohort_column)
                if len(halves) != n_sessions:
                    raise RuntimeError(f"Session count mismatch for {cohort} {scheme} {feature}.")
                halves["feature"] = feature
                half_parts.append(halves)
                summary, _, boot_sb = half_contrast_reliability(
                    halves,
                    indices,
                    sb_tolerance,
                    sb_tolerance,
                    probabilities=interval_probabilities,
                    minimum_valid=int(minimum_valid_fraction * bootstrap_replicates),
                )
                paired[(cohort, scheme, feature)] = boot_sb
                reliability_rows.append({cohort_column: cohort, "feature": feature, "split_scheme": scheme, **summary})
                draw_parts.append(
                    pd.DataFrame(
                        {cohort_column: cohort, "feature": feature, "split_scheme": scheme, "draw": np.arange(1, len(boot_sb) + 1), "spearman_brown": boot_sb}
                    )
                )
    reliability = pd.DataFrame(reliability_rows)
    first, second = comparison
    comparison_rows = []
    for cohort in cohorts:
        for scheme in ("odd_even", "first_second"):
            select = reliability[cohort_column].eq(cohort) & reliability["split_scheme"].eq(scheme)
            point_first = reliability.loc[select & reliability["feature"].eq(first), "spearman_brown"].iloc[0]
            point_second = reliability.loc[select & reliability["feature"].eq(second), "spearman_brown"].iloc[0]
            differences = paired[(cohort, scheme, first)] - paired[(cohort, scheme, second)]
            finite = differences[np.isfinite(differences)]
            low, high = np.quantile(finite, list(interval_probabilities))
            comparison_rows.append(
                {
                    cohort_column: cohort,
                    "split_scheme": scheme,
                    "feature_a": first,
                    "feature_b": second,
                    "difference": float(point_first - point_second),
                    "ci_lower": float(low),
                    "ci_upper": float(high),
                }
            )
    return {
        "fixed_effects": pd.DataFrame(results),
        "contrasts": pd.DataFrame(contrast_rows),
        "signflip": pd.DataFrame(signflip_rows),
        "signflip_draws": pd.concat(signflip_draws, ignore_index=True),
        "session_contrasts": pd.concat(session_parts, ignore_index=True),
        "reliability": reliability,
        "half_contrasts": pd.concat(half_parts, ignore_index=True),
        "reliability_draws": pd.concat(draw_parts, ignore_index=True),
        "reliability_comparison": pd.DataFrame(comparison_rows),
    }


def run_session_reliability(
    trials: pd.DataFrame,
    feature_trials: pd.DataFrame | None,
    dataset: Mapping[str, Any],
    settings: Mapping[str, Any],
) -> dict[str, pd.DataFrame]:
    """Valence effects and reliability for ds004532, from trial tables to result tables.

    ``trials`` holds valence labels and FCz theta; ``feature_trials`` the supporting features (None
    skips them); ``dataset`` is ``datasets.ds004532`` and ``settings`` the ``external`` section of
    analysis.yaml.
    """
    cohort_column = dataset["cohort_column"]
    order = dataset["trial_order_column"]
    cohorts = list(dataset["cohorts"])
    feature = settings["feature"]
    level = float(settings["confidence_level"])
    trials = trials.sort_values(list(settings["trial_keys"])).reset_index(drop=True)

    minimum = int(settings["reliability_minimum_per_valence"])
    counts_needed = {"reliability": minimum, **{f"count_{n}": int(n) for n in settings["fixed_count"]["counts"]}}
    counts = session_valence_counts(trials, counts_needed, cohort_column)

    contrast_parts, fixed_rows, randomization_rows, signflip_parts, bootstrap_parts = [], [], [], [], []
    for cohort in cohorts:
        frame = trials.loc[trials[cohort_column].eq(cohort)].copy()
        contrasts = session_contrasts(frame, feature, cohort_column)
        contrast_parts.append(contrasts)
        fit = session_fixed_effect_cr1(frame, pd.to_numeric(frame[feature], errors="raise").to_numpy(dtype=float), level)
        fixed_rows.append({cohort_column: cohort, **fit})
        summary, signflip_draws, bootstrap_draws = contrast_randomization(
            contrasts["contrast"].to_numpy(dtype=float),
            int(settings["signflip_seed"]),
            int(settings["signflip_replicates"]),
            int(settings["participant_bootstrap_seed"]),
            int(settings["participant_bootstrap_replicates"]),
            level,
        )
        randomization_rows.append({cohort_column: cohort, **summary})
        signflip_parts.append(pd.DataFrame({cohort_column: cohort, "draw": np.arange(1, len(signflip_draws) + 1), "mean": signflip_draws}))
        bootstrap_parts.append(pd.DataFrame({cohort_column: cohort, "draw": np.arange(1, len(bootstrap_draws) + 1), "mean": bootstrap_draws}))

    reliable = counts.loc[counts["reliability"]]
    reliability_keys = set(zip(reliable["participant_id"], reliable["session_id"]))
    reliability_trials = trials.loc[
        [(str(p), str(s)) in reliability_keys for p, s in zip(trials["participant_id"], trials["session_id"])]
    ]
    half_parts, reliability_rows, reliability_draw_parts = [], [], []
    for cohort in cohorts:
        frame = reliability_trials.loc[reliability_trials[cohort_column].eq(cohort)].copy()
        for scheme in ("odd_even", "first_second"):
            halves = session_half_contrasts(frame, feature, scheme, order, cohort_column)
            if (halves["split_trials"] < 4).any():
                raise RuntimeError("A reliability session has fewer than four trials.")
            half_parts.append(halves)
            indices = stats.bootstrap_indices(len(halves), int(settings["split_half_bootstrap_replicates"]), int(settings["split_half_bootstrap_seed"]))
            summary, boot_r, boot_sb = half_contrast_reliability(
                halves,
                indices,
                float(settings["spearman_brown_tolerance"]),
                float(settings["bootstrap_spearman_brown_tolerance"]),
                level,
            )
            reliability_rows.append({cohort_column: cohort, "split_scheme": scheme, **summary})
            reliability_draw_parts.append(
                pd.DataFrame({cohort_column: cohort, "split_scheme": scheme, "draw": np.arange(1, len(boot_r) + 1), "pearson_r": boot_r, "spearman_brown": boot_sb})
            )

    fixed = settings["fixed_count"]
    count_draw_parts, count_summary_parts = [], []
    for cohort in cohorts:
        cohort_counts = counts.loc[counts[cohort_column].eq(cohort) & counts["reliability"]]
        cohorts_by_count = {
            int(n): sorted(zip(cohort_counts.loc[cohort_counts[f"count_{n}"], "participant_id"], cohort_counts.loc[cohort_counts[f"count_{n}"], "session_id"]))
            for n in fixed["counts"]
        }
        draws, summary = fixed_count_reliability(
            trials.loc[trials[cohort_column].eq(cohort)],
            cohorts_by_count,
            feature,
            int(fixed["draws"]),
            int(fixed["seed"]),
            fixed["valence_order"],
            float(settings["spearman_brown_tolerance"]),
            order,
        )
        draws.insert(0, cohort_column, cohort)
        summary.insert(0, cohort_column, cohort)
        count_draw_parts.append(draws)
        count_summary_parts.append(summary)

    output = {
        "session_counts": counts,
        "session_contrasts": pd.concat(contrast_parts, ignore_index=True),
        "fixed_effects": pd.DataFrame(fixed_rows),
        "randomization": pd.DataFrame(randomization_rows),
        "signflip_draws": pd.concat(signflip_parts, ignore_index=True),
        "bootstrap_draws": pd.concat(bootstrap_parts, ignore_index=True),
        "half_contrasts": pd.concat(half_parts, ignore_index=True),
        "reliability": pd.DataFrame(reliability_rows),
        "reliability_draws": pd.concat(reliability_draw_parts, ignore_index=True),
        "fixed_count_draws": pd.concat(count_draw_parts, ignore_index=True),
        "fixed_count_summary": pd.concat(count_summary_parts, ignore_index=True),
    }
    if feature_trials is not None:
        spec = settings["features"]
        for canonical, alias in spec.get("equivalent_columns", {}).items():
            if alias in feature_trials and not feature_trials[canonical].equals(feature_trials[alias]):
                raise ValueError(f"Shared feature columns differ: {canonical}, {alias}.")
        feature_trials = feature_trials.sort_values(list(settings["trial_keys"])).reset_index(drop=True)
        results = feature_validation(
            feature_trials,
            sorted(reliability_keys),
            cohorts,
            spec["columns"],
            spec["reference"],
            spec["families"],
            spec["contrasts"],
            spec["reliability_features"],
            spec["reliability_comparison"],
            int(spec["signflip_seed"]),
            int(spec["signflip_replicates"]),
            int(spec["split_half_bootstrap_seed"]),
            int(spec["split_half_bootstrap_replicates"]),
            spec["interval_probabilities"],
            float(spec["spearman_brown_tolerance"]),
            float(spec["minimum_valid_fraction"]),
            cohort_column,
        )
        output.update({f"features_{name}": table for name, table in results.items()})
    return output
