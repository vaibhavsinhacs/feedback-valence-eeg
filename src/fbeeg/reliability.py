"""Split-half reliability of participant feedback markers (ds003474): within-participant regression
coefficients or a NoGo-Go accuracy difference, compared across halves by Pearson/Spearman with
Spearman-Brown step-up and ICC(3,1)/ICC(3,2), with bootstrap intervals and a trial-count analysis.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from fbeeg import stats
from fbeeg.analysis_table import participant_label

STATISTICS = [
    "pearson_r",
    "spearman_brown_pearson",
    "spearman_r",
    "spearman_brown_spearman",
    "icc_3_1",
    "icc_3_2",
]


def select_participants(
    trials: pd.DataFrame, score_column: str, minimum_score: float, participant_column: str = "participant_id"
) -> list[str]:
    """Sorted participants whose score (repeated on every trial row) is at least ``minimum_score``."""
    scores = trials.groupby(participant_column)[score_column].first()
    return sorted(scores.index[scores >= minimum_score].astype(str))


def split_half_assignments(
    trials: pd.DataFrame, sort_keys: Sequence[str], participant_column: str = "participant_id"
) -> pd.DataFrame:
    """Assign each participant's trials to odd/even and first/second halves.

    Within participant, trials are stably sorted by ``sort_keys`` and ranked k = 1..n; only the
    first n_even = 2 floor(n/2) enter the split. Odd/even: k odd or even; first/second:
    k <= n_even/2 or later; an excluded trial is labelled ``omitted_final_odd_trial``. Returns the
    rows in sorted order with ``split_rank``, ``split_n``, ``split_included`` and the half labels.
    """
    parts = []
    for _, frame in trials.groupby(participant_column, sort=True):
        ordered = frame.sort_values(list(sort_keys), kind="mergesort").copy()
        rank = np.arange(1, len(ordered) + 1)
        even_n = 2 * (len(ordered) // 2)
        included = rank <= even_n
        ordered["split_rank"] = rank
        ordered["split_n"] = even_n
        ordered["split_included"] = included
        omitted = "omitted_final_odd_trial"
        ordered["odd_even_half"] = pd.Series(
            np.where(~included, omitted, np.where(rank % 2 == 1, "odd", "even")),
            index=ordered.index,
            dtype="string",
        )
        ordered["first_second_half"] = pd.Series(
            np.where(~included, omitted, np.where(rank <= even_n / 2, "first", "second")),
            index=ordered.index,
            dtype="string",
        )
        parts.append(ordered)
    return pd.concat(parts, ignore_index=True)


def go_nogo_test_trials(
    behavior_trials: pd.DataFrame,
    participants: Sequence[str],
    usable_column: str = "usable_for_test_behavior",
) -> pd.DataFrame:
    """Classify transfer-phase trials as Go or NoGo and score accuracy.

    Go: the pair contains A but not B; NoGo: B but not A; other pairs are dropped. Accuracy is 1
    for choosing A on Go or avoiding B on NoGo (Frank et al. 2004). Keeps usable trials with both
    options, a choice, a trial number and an onset; adds ``behavior_class`` and ``behavior_accuracy``.
    """
    frame = behavior_trials.copy()
    frame["participant_id"] = frame["participant_id"].map(participant_label)
    frame = frame.loc[frame["participant_id"].isin(set(participants))].copy()
    eligible = frame[usable_column].fillna(False).astype(bool)
    for column in ["chosen_option", "option_1", "option_2", "trial_number_phase", "stimulus_onset_sec"]:
        eligible &= frame[column].notna()
    frame = frame.loc[eligible].copy()
    option_sets = [{str(a), str(b)} for a, b in zip(frame["option_1"], frame["option_2"], strict=True)]
    frame["behavior_class"] = pd.Series(
        [
            "Go"
            if "A" in options and "B" not in options
            else "NoGo"
            if "B" in options and "A" not in options
            else "other"
            for options in option_sets
        ],
        index=frame.index,
        dtype="string",
    )
    frame = frame.loc[frame["behavior_class"].isin(["Go", "NoGo"])].copy()
    frame["behavior_accuracy"] = np.where(
        frame["behavior_class"].eq("Go"),
        frame["chosen_option"].astype(str).eq("A"),
        ~frame["chosen_option"].astype(str).eq("B"),
    ).astype(float)
    return frame


def valence_counts(
    trials: pd.DataFrame,
    participants: Sequence[str],
    required_columns: Sequence[str],
    valence_column: str = "feedback_valence",
) -> pd.DataFrame:
    """Negative and positive trial counts per participant, and their minimum ``minimum_valence_count``.

    Only trials with finite values in all ``required_columns`` are counted.
    """
    values = trials[list(required_columns)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    counted = trials.loc[np.isfinite(values).all(axis=1)]
    table = (
        counted.groupby(["participant_id", valence_column])
        .size()
        .unstack(valence_column, fill_value=0)
        .reindex(list(participants), fill_value=0)
        .reset_index()
    )
    table["minimum_valence_count"] = table[["negative", "positive"]].min(axis=1)
    return table


def participant_marker(
    frame: pd.DataFrame,
    predictor: str,
    outcome: str,
    covariates: Sequence[str],
    multiplier: float = 1.0,
) -> dict[str, Any]:
    """Participant marker from a within-participant linear regression.

    y = b0 + b1 x + sum_k c_k z_k + e by ``numpy.linalg.lstsq`` (rcond=None), x = ``predictor``,
    z = ``covariates``; marker = ``multiplier`` b1. Invalid (with ``failure_reason``) if any input
    is non-finite or the design is rank deficient; valid fits also report the intercept, RSS and
    sample variances (ddof=1) of predictor and outcome.
    """
    required = [predictor, outcome, *covariates]
    numeric = frame[required].apply(pd.to_numeric, errors="coerce")
    finite = bool(np.isfinite(numeric.to_numpy(dtype=float)).all())
    x = np.column_stack(
        [np.ones(len(frame), dtype=float), numeric[predictor].to_numpy(dtype=float)]
        + [numeric[c].to_numpy(dtype=float) for c in covariates]
    )
    y = numeric[outcome].to_numpy(dtype=float)
    rank = int(np.linalg.matrix_rank(x)) if finite else -1
    condition_number = float(np.linalg.cond(x)) if finite and len(frame) >= x.shape[1] else math.nan
    base = {"n_rows": int(len(frame)), "rank": rank, "condition_number": condition_number}
    if not finite:
        return {"valid": False, "failure_reason": "nonfinite_input", **base}
    if rank != x.shape[1]:
        return {"valid": False, "failure_reason": "singular_design", **base}
    coefficients, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
    if not np.isfinite(coefficients).all():
        return {"valid": False, "failure_reason": "nonfinite_coefficient", **base}
    residuals = y - x @ coefficients
    coefficient = float(coefficients[1])
    return {
        "valid": True,
        "failure_reason": None,
        **base,
        "intercept": float(coefficients[0]),
        "coefficient": coefficient,
        "multiplier": float(multiplier),
        "marker": float(multiplier * coefficient),
        "residual_sum_squares": float(np.sum(residuals**2)),
        "predictor_variance": float(numeric[predictor].var(ddof=1)),
        "outcome_variance": float(numeric[outcome].var(ddof=1)),
    }


def split_half_markers(
    trials: pd.DataFrame,
    participants: Sequence[str],
    measures: Mapping[str, Mapping[str, Any]],
    split_schemes: Mapping[str, Sequence[str]],
    covariates: Sequence[str],
    *,
    strict: bool = True,
) -> pd.DataFrame:
    """Regression markers for every participant, split scheme, half and measure.

    ``trials`` carries ``split_included`` and a ``<scheme>_half`` label column per scheme and keeps
    its row order; ``measures`` maps names to {predictor, outcome, multiplier}. One row per
    participant x scheme x half x measure with the :func:`participant_marker` fields; an invalid
    fit raises, or with strict=False is kept with its failure reason.
    """
    included = trials.loc[trials["split_included"].astype(bool)]
    rows = []
    for participant in participants:
        participant_frame = included.loc[included["participant_id"].eq(participant)]
        for scheme, halves in split_schemes.items():
            for half in halves:
                half_frame = participant_frame.loc[participant_frame[f"{scheme}_half"].eq(half)]
                for measure, definition in measures.items():
                    fit = participant_marker(
                        half_frame,
                        definition["predictor"],
                        definition["outcome"],
                        covariates,
                        float(definition["multiplier"]),
                    )
                    if strict and not fit["valid"]:
                        raise RuntimeError(
                            f"Marker not estimable: {participant} {scheme} {half} {measure}: {fit['failure_reason']}"
                        )
                    rows.append(
                        {
                            "participant_id": participant,
                            "measure": measure,
                            "split_scheme": scheme,
                            "half": half,
                            "predictor": definition["predictor"],
                            "outcome": definition["outcome"],
                            **fit,
                        }
                    )
    return pd.DataFrame(rows)


def behavior_split_half_markers(
    behavior_trials: pd.DataFrame,
    participants: Sequence[str],
    split_schemes: Mapping[str, Sequence[str]],
    measure: str = "behavior",
    *,
    strict: bool = True,
) -> pd.DataFrame:
    """NoGo minus Go accuracy for every participant, split scheme and half.

    Marker = mean(accuracy | NoGo) - mean(accuracy | Go) within the half (pandas means). An
    invalid half raises, or with strict=False is recorded.
    """
    included = behavior_trials.loc[behavior_trials["split_included"].astype(bool)]
    rows = []
    for participant in participants:
        participant_frame = included.loc[included["participant_id"].eq(participant)]
        for scheme, halves in split_schemes.items():
            for half in halves:
                half_frame = participant_frame.loc[participant_frame[f"{scheme}_half"].eq(half)]
                classes = half_frame["behavior_class"].astype(str)
                go = half_frame.loc[classes.eq("Go"), "behavior_accuracy"]
                nogo = half_frame.loc[classes.eq("NoGo"), "behavior_accuracy"]
                go_values = pd.to_numeric(go, errors="coerce")
                nogo_values = pd.to_numeric(nogo, errors="coerce")
                valid = not (
                    len(go) == 0
                    or len(nogo) == 0
                    or not np.isfinite(go_values.to_numpy(dtype=float)).all()
                    or not np.isfinite(nogo_values.to_numpy(dtype=float)).all()
                )
                if strict and not valid:
                    raise RuntimeError(f"Behavior marker not estimable: {participant} {scheme} {half}")
                go_accuracy = float(go_values.mean())
                nogo_accuracy = float(nogo_values.mean())
                rows.append(
                    {
                        "participant_id": participant,
                        "measure": measure,
                        "split_scheme": scheme,
                        "half": half,
                        "predictor": "behavior_class",
                        "outcome": "behavior_accuracy",
                        "valid": valid,
                        "n_rows": int(len(half_frame)),
                        "multiplier": 1.0,
                        "marker": float(nogo_accuracy - go_accuracy) if valid else math.nan,
                        "outcome_variance": float(
                            pd.to_numeric(half_frame["behavior_accuracy"], errors="coerce").var(ddof=1)
                        ),
                        "go_trials": int(len(go)),
                        "nogo_trials": int(len(nogo)),
                        "go_accuracy": go_accuracy,
                        "nogo_accuracy": nogo_accuracy,
                    }
                )
    return pd.DataFrame(rows)


def icc_consistency(x: np.ndarray, y: np.ndarray, zero_tolerance: float = 1e-15) -> tuple[float, float, float, float]:
    """ICC(3,1) and ICC(3,2) for two measurements per subject (Shrout and Fleiss 1979).

    With n subjects and k = 2 measurements, MS_R = k sum_i (m_i - m)^2 / (n-1)
    and MS_E = sum_ij (x_ij - m_i - m_j + m)^2 / ((n-1)(k-1)).
    ICC(3,1) = (MS_R - MS_E) / (MS_R + (k-1) MS_E); ICC(3,2) = (MS_R - MS_E) / MS_R.
    NaN when the denominator is within ``zero_tolerance`` of zero, or for fewer than two subjects
    or non-finite input. Returns (icc_3_1, icc_3_2, ms_rows, ms_error).
    """
    matrix = np.column_stack([np.asarray(x, dtype=float), np.asarray(y, dtype=float)])
    if matrix.ndim != 2 or matrix.shape[1] != 2 or matrix.shape[0] < 2 or not np.isfinite(matrix).all():
        return math.nan, math.nan, math.nan, math.nan
    return tuple(float(v[0]) for v in _icc_components(matrix[None, :, :], zero_tolerance))


def icc_consistency_rows(x: np.ndarray, y: np.ndarray, zero_tolerance: float = 1e-15) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise :func:`icc_consistency` for (replicates, n) arrays; returns (icc_3_1, icc_3_2)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return _icc_components(np.stack([x, y], axis=2), zero_tolerance)[:2]


def _icc_components(matrix: np.ndarray, zero_tolerance: float) -> tuple[np.ndarray, ...]:
    """ICC(3,1), ICC(3,2), MS_R and MS_E for a (replicates, n, k) array."""
    replicates, n, k = matrix.shape
    grand_mean = matrix.mean(axis=(1, 2))
    row_means = matrix.mean(axis=2)
    column_means = matrix.mean(axis=1)
    ms_rows = k * np.sum((row_means - grand_mean[:, None]) ** 2, axis=1) / (n - 1)
    residuals = matrix - row_means[:, :, None] - column_means[:, None, :] + grand_mean[:, None, None]
    ms_error = np.sum(residuals**2, axis=(1, 2)) / ((n - 1) * (k - 1))
    denominator_31 = ms_rows + (k - 1) * ms_error
    icc31 = np.full(replicates, np.nan, dtype=float)
    icc32 = np.full(replicates, np.nan, dtype=float)
    finite = np.isfinite(ms_rows) & np.isfinite(ms_error)
    valid31 = finite & ~np.isclose(denominator_31, 0.0, atol=zero_tolerance, rtol=0.0)
    valid32 = finite & ~np.isclose(ms_rows, 0.0, atol=zero_tolerance, rtol=0.0)
    icc31[valid31] = (ms_rows[valid31] - ms_error[valid31]) / denominator_31[valid31]
    icc32[valid32] = (ms_rows[valid32] - ms_error[valid32]) / ms_rows[valid32]
    return icc31, icc32, ms_rows, ms_error


def reliability_statistics(x: np.ndarray, y: np.ndarray, sb_tolerance: float) -> dict[str, float]:
    """Pearson r, Spearman rho (on average ranks), their Spearman-Brown step-ups, ICC(3,1), ICC(3,2)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    r = stats.pearson(x, y)
    rho = stats.spearman(x, y)
    icc31, icc32, _, _ = icc_consistency(x, y)
    return {
        "pearson_r": r,
        "spearman_brown_pearson": stats.spearman_brown(np.asarray([r]), sb_tolerance)[0].item(),
        "spearman_r": rho,
        "spearman_brown_spearman": stats.spearman_brown(np.asarray([rho]), sb_tolerance)[0].item(),
        "icc_3_1": icc31,
        "icc_3_2": icc32,
    }


def bootstrap_reliability(x: np.ndarray, y: np.ndarray, indices: np.ndarray, sb_tolerance: float) -> dict[str, np.ndarray]:
    """:func:`reliability_statistics` on each participant resample.

    Row b of ``indices`` (replicates, n) selects resample b; half markers stay paired.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    indices = np.asarray(indices, dtype=int)
    sampled_x = x[indices]
    sampled_y = y[indices]
    r = stats.pearson_rows(sampled_x, sampled_y)
    rho = np.full(indices.shape[0], np.nan, dtype=float)
    for b in range(indices.shape[0]):
        rho[b] = stats.pearson(stats.average_ranks(sampled_x[b]), stats.average_ranks(sampled_y[b]))
    icc31, icc32 = icc_consistency_rows(sampled_x, sampled_y)
    return {
        "pearson_r": r,
        "spearman_brown_pearson": stats.spearman_brown(r, sb_tolerance),
        "spearman_r": rho,
        "spearman_brown_spearman": stats.spearman_brown(rho, sb_tolerance),
        "icc_3_1": icc31,
        "icc_3_2": icc32,
    }


def paired_half_markers(markers: pd.DataFrame, measure: str, scheme: str, halves: Sequence[str], participants: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Half-1 and half-2 markers of one measure and scheme, in ``participants`` order."""
    subset = markers.loc[markers["measure"].eq(measure) & markers["split_scheme"].eq(scheme)]
    pivot = subset.pivot(index="participant_id", columns="half", values="marker").reindex(list(participants))
    if pivot[list(halves)].isna().any(axis=None):
        raise RuntimeError(f"Incomplete half markers for {measure}, {scheme}.")
    return pivot[halves[0]].to_numpy(dtype=float), pivot[halves[1]].to_numpy(dtype=float)


def split_half_reliability(
    markers: pd.DataFrame,
    participants: Sequence[str],
    measures: Sequence[str],
    split_schemes: Mapping[str, Sequence[str]],
    indices: np.ndarray,
    level: float,
    sb_tolerance: float,
    minimum_valid_fraction: float,
) -> tuple[pd.DataFrame, dict[tuple[str, str], dict[str, np.ndarray]]]:
    """Point estimates and percentile-bootstrap intervals for every measure and scheme.

    The same ``indices`` serve all measures, schemes and statistics, so differences are paired.
    Returns (table per measure x scheme x statistic, bootstrap draws keyed by (measure, scheme)).
    """
    rows = []
    distributions = {}
    for measure in measures:
        for scheme, halves in split_schemes.items():
            x, y = paired_half_markers(markers, measure, scheme, halves, participants)
            if math.isclose(float(np.var(x, ddof=1)), 0.0, abs_tol=1e-15) or math.isclose(
                float(np.var(y, ddof=1)), 0.0, abs_tol=1e-15
            ):
                raise RuntimeError(f"Constant half markers for {measure}, {scheme}.")
            point = reliability_statistics(x, y, sb_tolerance)
            if not all(np.isfinite(v) for v in point.values()):
                raise RuntimeError(f"Undefined reliability for {measure}, {scheme}: {point}")
            boot = bootstrap_reliability(x, y, indices, sb_tolerance)
            distributions[(measure, scheme)] = boot
            for statistic in STATISTICS:
                interval = stats.percentile_interval(boot[statistic], level)
                if not interval["valid_fraction"] >= minimum_valid_fraction:
                    raise RuntimeError(f"Too few valid bootstrap replicates: {measure} {scheme} {statistic}")
                rows.append(
                    {
                        "measure": measure,
                        "split_scheme": scheme,
                        "half_1": halves[0],
                        "half_2": halves[1],
                        "n_participants": len(participants),
                        "statistic": statistic,
                        "estimate": float(point[statistic]),
                        "confidence_level": level,
                        "ci_lower": interval["lower"],
                        "ci_upper": interval["upper"],
                        "bootstrap_replicates": int(indices.shape[0]),
                        "bootstrap_valid": interval["n_valid"],
                        "bootstrap_invalid": interval["n_invalid"],
                        "bootstrap_valid_fraction": interval["valid_fraction"],
                    }
                )
    return pd.DataFrame(rows), distributions


def paired_reliability_difference(
    distributions: Mapping[tuple[str, str], Mapping[str, np.ndarray]],
    table: pd.DataFrame,
    measure_a: str,
    measure_b: str,
    split_schemes: Sequence[str],
    level: float,
    minimum_valid_fraction: float,
    statistic: str = "spearman_brown_pearson",
) -> pd.DataFrame:
    """Reliability difference between two measures with a paired bootstrap interval.

    Percentile interval of boot_a - boot_b, both computed on the same participant resamples.
    """
    rows = []
    for scheme in split_schemes:
        point_a = table.loc[
            table["measure"].eq(measure_a) & table["split_scheme"].eq(scheme) & table["statistic"].eq(statistic),
            "estimate",
        ].iloc[0]
        point_b = table.loc[
            table["measure"].eq(measure_b) & table["split_scheme"].eq(scheme) & table["statistic"].eq(statistic),
            "estimate",
        ].iloc[0]
        difference = distributions[(measure_a, scheme)][statistic] - distributions[(measure_b, scheme)][statistic]
        interval = stats.percentile_interval(difference, level)
        if not interval["valid_fraction"] >= minimum_valid_fraction:
            raise RuntimeError(f"Too few valid paired replicates for {scheme}.")
        rows.append(
            {
                "measure_a": measure_a,
                "measure_b": measure_b,
                "split_scheme": scheme,
                "statistic": statistic,
                "estimate_a": float(point_a),
                "estimate_b": float(point_b),
                "difference": float(point_a - point_b),
                "confidence_level": level,
                "ci_lower": interval["lower"],
                "ci_upper": interval["upper"],
                "bootstrap_valid": interval["n_valid"],
                "bootstrap_invalid": interval["n_invalid"],
                "bootstrap_valid_fraction": interval["valid_fraction"],
            }
        )
    return pd.DataFrame(rows)


def count_sensitivity_arrays(
    trials: pd.DataFrame,
    participants: Sequence[str],
    order_keys: Sequence[str],
    predictor_valence: str,
    predictor_pe: str,
    covariates: Sequence[str],
    valence_outcomes: Sequence[str],
    pe_outcome: str,
) -> dict[str, dict[str, np.ndarray]]:
    """Per-participant arrays for trial-count subsampling.

    Trials stably sorted by ``order_keys``; arrays of the valence indicator (1 = negative),
    signed PE, covariates and outcomes, plus the row positions of negative and positive trials.
    """
    result = {}
    numeric_columns = [predictor_valence, pe_outcome, predictor_pe, *covariates, *valence_outcomes]
    numeric_columns = list(dict.fromkeys(numeric_columns))
    for participant in participants:
        frame = (
            trials.loc[trials["participant_id"].eq(participant)]
            .sort_values(list(order_keys), kind="mergesort")
            .reset_index(drop=True)
        )
        numeric = frame[numeric_columns].apply(pd.to_numeric, errors="coerce")
        if not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise RuntimeError(f"Non-finite count-sensitivity input for {participant}.")
        negative = numeric[predictor_valence].to_numpy(dtype=int)
        if set(np.unique(negative)) != {0, 1}:
            raise RuntimeError(f"Valence indicator is not binary for {participant}.")
        result[participant] = {
            "trial_id": frame["trial_id"].astype(str).to_numpy(),
            "valence": negative.astype(float),
            "pe": numeric[predictor_pe].to_numpy(dtype=float),
            "covariates": np.column_stack([numeric[c].to_numpy(dtype=float) for c in covariates]),
            "pe_outcome": numeric[pe_outcome].to_numpy(dtype=float),
            "valence_outcomes": np.column_stack([numeric[c].to_numpy(dtype=float) for c in valence_outcomes]),
            "negative": np.flatnonzero(negative == 1),
            "positive": np.flatnonzero(negative == 0),
        }
    return result


def count_half_markers(
    data: Mapping[str, np.ndarray],
    rows: np.ndarray,
    valence_measures: Sequence[str],
    valence_multipliers: Sequence[float],
    pe_measure: str,
) -> tuple[dict[str, float], dict[str, str]]:
    """Markers of all measures on one subsample of a participant's trials.

    Valence measures: multiplier x valence coefficient of one joint ``lstsq`` fit of all valence
    outcomes (matrix right-hand side) on [1, valence, covariates]. PE measure: PE coefficient of
    its outcome on [1, PE, covariates]. Rows enter in the order given. Returns (markers, failures).
    """
    rows = np.asarray(rows, dtype=int)
    covariates = data["covariates"][rows, :]
    outcomes = data["valence_outcomes"][rows, :]
    markers: dict[str, float] = {}
    failures: dict[str, str] = {}
    ones = np.ones(rows.size, dtype=float)

    x_valence = np.column_stack([ones, data["valence"][rows], covariates])
    if not np.isfinite(x_valence).all() or not np.isfinite(outcomes).all():
        failures.update({m: "nonfinite_input" for m in valence_measures})
    elif np.linalg.matrix_rank(x_valence) != x_valence.shape[1]:
        failures.update({m: "singular_design" for m in valence_measures})
    else:
        coefficients, _, _, _ = np.linalg.lstsq(x_valence, outcomes, rcond=None)
        raw = coefficients[1, :]
        if not np.isfinite(raw).all():
            failures.update({m: "nonfinite_coefficient" for m in valence_measures})
        else:
            for column, (measure, multiplier) in enumerate(zip(valence_measures, valence_multipliers)):
                markers[measure] = float(multiplier * raw[column])

    x_pe = np.column_stack([ones, data["pe"][rows], covariates])
    y_pe = data["pe_outcome"][rows]
    if not np.isfinite(x_pe).all() or not np.isfinite(y_pe).all():
        failures[pe_measure] = "nonfinite_input"
    elif np.linalg.matrix_rank(x_pe) != x_pe.shape[1]:
        failures[pe_measure] = "singular_design"
    else:
        coefficients, _, _, _ = np.linalg.lstsq(x_pe, y_pe, rcond=None)
        if not np.isfinite(coefficients).all():
            failures[pe_measure] = "nonfinite_coefficient"
        else:
            markers[pe_measure] = float(coefficients[1])
    return markers, failures


def balanced_random_halves(
    rng: np.random.Generator,
    pools: Sequence[np.ndarray],
    count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw ``count`` trials from each pool and split each draw at random into halves.

    Per pool in order: :func:`fbeeg.stats.shuffled_sample`; the first count//2 go to half 1, the
    rest to half 2. Halves are concatenated in pool order.
    """
    first: list[int] = []
    second: list[int] = []
    midpoint = int(count) // 2
    for pool in pools:
        selected = stats.shuffled_sample(pool, int(count), rng)
        first.extend(int(v) for v in selected[:midpoint])
        second.extend(int(v) for v in selected[midpoint:])
    return np.asarray(first, dtype=int), np.asarray(second, dtype=int)


def count_sensitivity(
    arrays: Mapping[str, Mapping[str, np.ndarray]],
    participants: Sequence[str],
    minimum_counts: Mapping[str, int],
    series: Mapping[str, Mapping[str, Any]],
    draws: int,
    seed: int,
    measures: Sequence[str],
    valence_measures: Sequence[str],
    valence_multipliers: Sequence[float],
    pe_measure: str,
    pool_order: Sequence[str],
    sb_tolerance: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split-half reliability at fixed balanced trial counts.

    For series s (code c_s), count n and draw d = 1..draws, ``default_rng(SeedSequence([seed, n,
    d, c_s]))`` draws, for each participant with >= n trials per valence (participant order), n
    trials per valence in ``pool_order`` split into random halves (:func:`balanced_random_halves`).
    Reliability is the Spearman-Brown-corrected Pearson r of the half markers across participants.
    Returns (draw table, participant marker table).
    """
    draw_rows = []
    marker_rows = []
    for series_name, definition in series.items():
        code = int(definition["code"])
        for count in definition["counts"]:
            eligible = [p for p in participants if int(minimum_counts[p]) >= int(count)]
            for draw in range(1, draws + 1):
                rng = np.random.default_rng(np.random.SeedSequence([seed, int(count), int(draw), code]))
                values = {m: {"half_1": [], "half_2": []} for m in measures}
                invalid: set[str] = set()
                for participant in eligible:
                    data = arrays[participant]
                    half_1, half_2 = balanced_random_halves(rng, [data[k] for k in pool_order], int(count))
                    for half, rows in (("half_1", half_1), ("half_2", half_2)):
                        markers, failures = count_half_markers(
                            data, rows, valence_measures, valence_multipliers, pe_measure
                        )
                        for measure in measures:
                            valid = measure in markers
                            value = markers[measure] if valid else math.nan
                            marker_rows.append(
                                {
                                    "series": series_name,
                                    "count_per_valence": int(count),
                                    "draw": draw,
                                    "participant_id": participant,
                                    "half": half,
                                    "measure": measure,
                                    "marker": value,
                                    "n_rows": int(rows.size),
                                    "valid": valid,
                                    "failure_reason": failures.get(measure),
                                }
                            )
                            if valid:
                                values[measure][half].append(float(value))
                            else:
                                invalid.add(measure)
                for measure in measures:
                    left = np.asarray(values[measure]["half_1"], dtype=float)
                    right = np.asarray(values[measure]["half_2"], dtype=float)
                    valid_draw = bool(
                        measure not in invalid
                        and left.size == len(eligible)
                        and right.size == len(eligible)
                        and np.isfinite(left).all()
                        and np.isfinite(right).all()
                    )
                    if valid_draw:
                        r = stats.pearson(left, right)
                        r_sb = stats.spearman_brown(np.asarray([r]), sb_tolerance)[0].item()
                        valid_draw = bool(np.isfinite(r) and np.isfinite(r_sb))
                    else:
                        r = r_sb = math.nan
                    draw_rows.append(
                        {
                            "series": series_name,
                            "count_per_valence": int(count),
                            "draw": draw,
                            "measure": measure,
                            "n_participants": len(eligible),
                            "pearson_r": r,
                            "spearman_brown_pearson": r_sb,
                            "valid": valid_draw,
                        }
                    )
    return pd.DataFrame(draw_rows), pd.DataFrame(marker_rows)


def summarize_count_sensitivity(draw_table: pd.DataFrame, draws: int, probabilities: Sequence[float]) -> pd.DataFrame:
    """Lower, central and upper quantiles of valid Spearman-Brown draws per series, count and measure.

    ``probabilities`` are passed to ``numpy.quantile`` with linear interpolation.
    """
    rows = []
    for (series_name, count, measure), group in draw_table.groupby(
        ["series", "count_per_valence", "measure"], sort=False
    ):
        valid = group.loc[group["valid"].astype(bool) & np.isfinite(group["spearman_brown_pearson"].astype(float))]
        values = valid["spearman_brown_pearson"].to_numpy(dtype=float)
        if values.size > 0:
            lower, center, upper = np.quantile(values, list(probabilities), method="linear")
        else:
            lower = center = upper = math.nan
        rows.append(
            {
                "series": series_name,
                "count_per_valence": int(count),
                "measure": measure,
                "n_participants": int(group["n_participants"].iloc[0]),
                "draws": int(draws),
                "valid_draws": int(values.size),
                "valid_fraction": float(values.size / draws),
                "spearman_brown_median": float(center),
                "spearman_brown_lower": float(lower),
                "spearman_brown_upper": float(upper),
            }
        )
    return pd.DataFrame(rows)


def marker_inputs(
    trials: pd.DataFrame, features: pd.DataFrame, behavior_trials: pd.DataFrame,
    participants: Sequence[str], settings: Mapping[str, Any], *, strict: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Join EEG features and return analysis trials, split assignments and paired EEG/transfer markers."""
    sample_trials = trials.loc[trials["participant_id"].astype(str).isin(set(participants))].copy()
    analysis = sample_trials.merge(
        features[["participant_id", "trial_id", *settings["feature_columns"]]],
        on=["participant_id", "trial_id"],
        how="left",
        validate="one_to_one",
    )
    split_columns = ["split_included", "odd_even_half", "first_second_half"]
    key_columns = list(dict.fromkeys(["participant_id", "trial_id", *settings["trial_sort_keys"]]))
    assignments = split_half_assignments(analysis[key_columns], settings["trial_sort_keys"])
    analysis = analysis.merge(
        assignments[["participant_id", "trial_id", *split_columns]],
        on=["participant_id", "trial_id"],
        how="left",
        validate="one_to_one",
    )
    measures = settings["measures"]
    schemes = {name: list(halves) for name, halves in settings["split_schemes"].items()}
    covariates = list(settings["covariates"])
    eeg_markers = split_half_markers(analysis, participants, measures, schemes, covariates, strict=strict)
    behavior = split_half_assignments(go_nogo_test_trials(behavior_trials, participants), settings["behavior_sort_keys"])
    behavior_markers = behavior_split_half_markers(behavior, participants, schemes, settings["behavior_measure"], strict=strict)
    markers = pd.concat([eeg_markers, behavior_markers], ignore_index=True)

    return analysis, assignments, behavior, markers


def run_primary_reliability(
    trials: pd.DataFrame,
    features: pd.DataFrame,
    behavior_trials: pd.DataFrame,
    sample: Mapping[str, Any],
    settings: Mapping[str, Any],
) -> dict[str, pd.DataFrame]:
    """Marker reliability for ds003474, from trial tables to result tables.

    ``features`` holds ERP and delta features keyed by participant_id and trial_id; ``sample`` is
    ``datasets.ds003474.reliability_sample`` and ``settings`` the ``reliability`` section of
    analysis.yaml.
    """
    participants = select_participants(trials, sample["score_column"], float(sample["minimum_score"]))
    analysis, assignments, behavior, markers = marker_inputs(trials, features, behavior_trials, participants, settings)
    measures = settings["measures"]
    schemes = settings["split_schemes"]
    covariates = settings["covariates"]
    split_columns = ["split_included", "odd_even_half", "first_second_half"]

    level = float(settings["confidence_level"])
    tolerance = float(settings["spearman_brown_tolerance"])
    minimum_fraction = float(settings["minimum_valid_fraction"])
    indices = stats.bootstrap_indices(
        len(participants), int(settings["bootstrap_replicates"]), int(settings["bootstrap_seed"]), settings["bootstrap_index_dtype"]
    )
    all_measures = [*measures, settings["behavior_measure"]]
    reliability, distributions = split_half_reliability(
        markers, participants, all_measures, schemes, indices, level, tolerance, minimum_fraction
    )
    first, second = settings["paired_comparison"]
    paired = paired_reliability_difference(distributions, reliability, first, second, list(schemes), level, minimum_fraction)

    # Trial-count sensitivity: valence measures share one joint fit; the PE measure has its own.
    valence_predictor = next(iter(measures.values()))["predictor"]
    valence_measures = [m for m, d in measures.items() if d["predictor"] == valence_predictor]
    pe_measures = [m for m, d in measures.items() if d["predictor"] != valence_predictor]
    if len(pe_measures) != 1:
        raise ValueError("Count sensitivity expects exactly one prediction-error measure.")
    pe_measure = pe_measures[0]
    outcome_columns = list(dict.fromkeys(d["outcome"] for d in measures.values()))
    counts = valence_counts(analysis, participants, outcome_columns + [measures[pe_measure]["predictor"]])
    arrays = count_sensitivity_arrays(
        analysis,
        participants,
        settings["trial_sort_keys"][1:],
        valence_predictor,
        measures[pe_measure]["predictor"],
        covariates,
        [measures[m]["outcome"] for m in valence_measures],
        measures[pe_measure]["outcome"],
    )
    count_settings = settings["count_sensitivity"]
    draw_table, count_markers = count_sensitivity(
        arrays,
        participants,
        dict(zip(counts["participant_id"], counts["minimum_valence_count"])),
        count_settings["series"],
        int(count_settings["draws"]),
        int(count_settings["seed"]),
        list(measures),
        valence_measures,
        [float(measures[m]["multiplier"]) for m in valence_measures],
        pe_measure,
        count_settings["pool_order"],
        tolerance,
    )
    summary = summarize_count_sensitivity(draw_table, int(count_settings["draws"]), count_settings["summary_probabilities"])
    bootstrap_draws = pd.concat(
        [
            pd.DataFrame({"replicate": np.arange(1, indices.shape[0] + 1), "measure": measure, "split_scheme": scheme, **values})
            for (measure, scheme), values in distributions.items()
        ],
        ignore_index=True,
    )
    split_keys = ["participant_id", "trial_id", "split_rank", "split_n", *split_columns]
    return {
        "participants": pd.DataFrame({"bootstrap_position": np.arange(len(participants)), "participant_id": participants}),
        "trial_splits": assignments[split_keys],
        "behavior_splits": behavior[[*split_keys[:2], "behavior_class", "behavior_accuracy", *split_keys[2:]]],
        "markers": markers,
        "reliability": reliability,
        "bootstrap_draws": bootstrap_draws,
        "paired_difference": paired,
        "count_draws": draw_table,
        "count_markers": count_markers,
        "count_summary": summary,
        "valence_counts": counts,
    }


def cohort_reliability(
    trials: pd.DataFrame,
    features: pd.DataFrame,
    behavior_trials: pd.DataFrame,
    sample: Mapping[str, Any],
    low_max: float,
    settings: Mapping[str, Any],
) -> pd.DataFrame:
    """Split-half correlation reliability by BDI cohort, with paired percentile-bootstrap intervals.

    Uses participants with two valid halves per marker and scheme. Full-session marker SDs
    (ddof=1) come from the same adjusted regressions on all retained trials (transfer: NoGo minus Go
    accuracy) of those participants. Invalid fits and bootstrap draws are reported, not replaced.
    """
    score = trials.groupby("participant_id", sort=True)[sample["score_column"]].first()
    cohorts = {
        "full_eeg": list(score.index.astype(str)),
        "low_bdi": list(score.index[score.le(low_max)].astype(str)),
        "elevated_bdi": list(score.index[score.ge(sample["minimum_score"])].astype(str)),
    }
    analysis, _, behavior, markers = marker_inputs(
        trials, features, behavior_trials, cohorts["full_eeg"], settings, strict=False
    )
    definitions = settings["measures"]
    full_rows = []
    for participant, frame in analysis.groupby("participant_id", sort=True):
        for measure, definition in definitions.items():
            fit = participant_marker(frame, definition["predictor"], definition["outcome"],
                                     settings["covariates"], definition["multiplier"])
            full_rows.append({"participant_id": participant, "measure": measure,
                              "n_rows": len(frame), "marker": fit.get("marker", math.nan)})
    for participant, frame in behavior.groupby("participant_id", sort=True):
        means = frame.groupby("behavior_class")["behavior_accuracy"].mean()
        full_rows.append({"participant_id": participant, "measure": settings["behavior_measure"],
                          "n_rows": len(frame), "marker": means.get("NoGo", math.nan) - means.get("Go", math.nan)})
    full = pd.DataFrame(full_rows).set_index(["measure", "participant_id"])

    rows = []
    correlation_statistics = STATISTICS[:4]
    replicates = int(settings["bootstrap_replicates"])
    tolerance = float(settings["spearman_brown_tolerance"])
    level = float(settings["confidence_level"])
    for cohort, participants in cohorts.items():
        for (measure, scheme), group in markers.groupby(["measure", "split_scheme"], sort=False):
            halves = settings["split_schemes"][scheme]
            selected = group.loc[group["participant_id"].isin(participants)]
            valid_halves = selected.groupby("participant_id")["valid"].sum()
            eligible = sorted(valid_halves[valid_halves == len(halves)].index)
            paired = selected.loc[selected["participant_id"].isin(eligible)]
            trial_counts = paired.groupby("half")["n_rows"].sum()
            full_eligible = full.loc[measure].reindex(eligible)
            point = dict.fromkeys(correlation_statistics, math.nan)
            boot = {}
            if len(eligible) >= 2:
                x, y = paired_half_markers(group, measure, scheme, halves, eligible)
                if min(x.var(ddof=1), y.var(ddof=1)) > 1e-15:
                    point = reliability_statistics(x, y, tolerance)
                    indices = stats.bootstrap_indices(
                        len(eligible), replicates, int(settings["bootstrap_seed"]), settings["bootstrap_index_dtype"]
                    )
                    boot = bootstrap_reliability(x, y, indices, tolerance)
            for statistic in correlation_statistics:
                interval = stats.percentile_interval(boot.get(statistic, np.full(replicates, np.nan)), level)
                valid_interval = interval["valid_fraction"] >= settings["minimum_valid_fraction"]
                rows.append({
                    "cohort": cohort, "cohort_n": len(participants), "measure": measure, "split_scheme": scheme,
                    "n_participants": len(eligible), "n_ineligible": len(participants) - len(eligible),
                    "trial_count_left": int(trial_counts.get(halves[0], 0)),
                    "trial_count_right": int(trial_counts.get(halves[1], 0)),
                    "full_session_trial_count": int(full_eligible["n_rows"].sum()),
                    "full_session_marker_n": int(full_eligible["marker"].count()),
                    "full_session_marker_sd": full_eligible["marker"].std(ddof=1),
                    "statistic": statistic, "estimate": point[statistic], "estimate_defined": np.isfinite(point[statistic]),
                    "confidence_level": level, "ci_lower": interval["lower"] if valid_interval else math.nan,
                    "ci_upper": interval["upper"] if valid_interval else math.nan,
                    "bootstrap_replicates": replicates, "bootstrap_valid": interval["n_valid"],
                    "bootstrap_invalid": interval["n_invalid"],
                })
    return pd.DataFrame(rows)
