"""Split-half reliability of marginal and mutually adjusted valence and signed-PE coefficients of FCz
theta (ds003474). Valence and PE are strongly correlated, so adjusted coefficients can be very
imprecise; reliability is also computed in subsets with full-rank, well-conditioned half designs.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from fbeeg import geometry, stats
from fbeeg.reliability import participant_marker, reliability_statistics, split_half_assignments

MEASURES = ["valence", "signed_pe", "valence_adjusted", "signed_pe_adjusted"]
ADJUSTED_PAIRS = [("valence", "valence_adjusted"), ("signed_pe", "signed_pe_adjusted")]


def half_design_coefficients(
    trials: pd.DataFrame,
    schemes: Mapping[str, Sequence[str]],
    outcome: str,
    valence: str,
    signed_pe: str,
    covariates: Sequence[str],
) -> pd.DataFrame:
    """Marginal and adjusted coefficients in every participant half.

    Per participant (sorted) and ``<scheme>_half`` label of the ``split_included`` trials, in
    ``trials`` row order: valence and signed_pe are marginal ``participant_marker`` fits with the
    covariates; valence_adjusted and signed_pe_adjusted are ``lstsq`` coefficients of the joint
    X = [1, valence, signed_pe, covariates], NaN when X is rank deficient (not unique). Also
    rank(X), cond(X) and the population SD of PE residualized on the other columns of X.
    """
    rows = []
    included = trials.loc[trials["split_included"].astype(bool)]
    for participant, part in included.groupby("participant_id", sort=True):
        for scheme, halves in schemes.items():
            for half in halves:
                frame = part.loc[part[f"{scheme}_half"].eq(half)]
                y = frame[outcome].to_numpy()
                x = np.column_stack(
                    [np.ones(len(frame)), frame[valence].to_numpy(dtype=float), frame[signed_pe].to_numpy(dtype=float)]
                    + [frame[c].to_numpy(dtype=float) for c in covariates]
                )
                rank = int(np.linalg.matrix_rank(x))
                coefficients = np.linalg.lstsq(x, y, rcond=None)[0]
                full_rank = rank == x.shape[1]
                marginal = {name: participant_marker(frame, predictor, outcome, covariates) for name, predictor in (("valence", valence), ("signed_pe", signed_pe))}
                for name, fit in marginal.items():
                    if not fit["valid"]:
                        raise ValueError(f"Marginal {name} coefficient not estimable for {participant}, {scheme} {half}: {fit['failure_reason']}")
                rows.append(
                    {
                        "participant_id": participant,
                        "scheme": scheme,
                        "half": half,
                        "n_trials": len(frame),
                        "rank": rank,
                        "full_rank": full_rank,
                        "residual_pe_sd": geometry.residualize(x[:, 2], np.delete(x, 2, axis=1)).std(ddof=0),
                        "condition_number": np.linalg.cond(x),
                        "valence": marginal["valence"]["marker"],
                        "signed_pe": marginal["signed_pe"]["marker"],
                        "valence_adjusted": coefficients[1] if full_rank else np.nan,
                        "signed_pe_adjusted": coefficients[2] if full_rank else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def conditioning_subsets(rank: np.ndarray, condition: np.ndarray, full_rank: int, thresholds: Sequence[float]) -> list[tuple[str, np.ndarray]]:
    """Participant positions of each subset for the conditional analyses.

    'all_marginal': everyone (marginal coefficients only); 'full_rank': both half designs full
    rank; 'cond_<c>': full rank and the larger half condition number <= c.
    """
    subsets = [("all_marginal", np.arange(len(rank))), ("full_rank", np.flatnonzero(rank == full_rank))]
    subsets += [(f"cond_{c}", np.flatnonzero((rank == full_rank) & (condition <= c))) for c in thresholds]
    return subsets


def conditional_reliability(
    half: pd.DataFrame,
    participants: Sequence[str],
    schemes: Mapping[str, Sequence[str]],
    full_rank: int,
    thresholds: Sequence[float],
    full_sample_indices: np.ndarray,
    subset_seed: int,
    replicates: int,
    probabilities: Sequence[float],
    point_tolerance: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Point and bootstrap reliability of each coefficient per subset, and paired differences.

    Points: ``reliability_statistics``. Bootstrap: the same participant indices for every
    coefficient of a subset; r_SB,b = 2 r_b / (1 + r_b) with row-wise Pearson r_b; interval =
    linear ``probabilities`` quantiles of the finite r_SB,b. A subset of all participants uses
    ``full_sample_indices``; smaller ones use ``bootstrap_indices(n, replicates, subset_seed)``,
    re-seeded per subset (equal-size subsets share indices). Paired differences
    r_SB(marginal) - r_SB(adjusted) use the same replicates. Returns (reliability rows,
    paired-difference rows).
    """
    reliability_rows, paired_rows = [], []
    participants = list(participants)
    for scheme, halves in schemes.items():
        table = half.loc[half["scheme"].eq(scheme)]
        wide = table.pivot(index="participant_id", columns="half", values=MEASURES).reindex(participants)
        rank = table.groupby("participant_id")["rank"].min().reindex(participants).to_numpy()
        condition = table.groupby("participant_id")["condition_number"].max().reindex(participants).to_numpy()
        for subset, keep in conditioning_subsets(rank, condition, full_rank, thresholds):
            n = len(keep)
            indices = full_sample_indices if n == len(participants) else stats.bootstrap_indices(n, replicates, subset_seed)
            replicates_sb: dict[str, np.ndarray] = {}
            points: dict[str, float] = {}
            for measure in MEASURES:
                if subset == "all_marginal" and measure.endswith("_adjusted"):
                    continue
                x, y = [wide[(measure, h)].to_numpy()[keep] for h in halves]
                if not (np.isfinite(x).all() and np.isfinite(y).all()):
                    raise ValueError(f"Non-finite {measure} coefficients in subset {subset} ({scheme}).")
                point = reliability_statistics(x, y, point_tolerance)
                r = stats.pearson_rows(x[indices], y[indices])
                with np.errstate(divide="ignore", invalid="ignore"):
                    sb = 2 * r / (1 + r)
                finite = sb[np.isfinite(sb)]
                lower, upper = np.quantile(finite, probabilities)
                replicates_sb[measure] = sb
                points[measure] = point["spearman_brown_pearson"]
                reliability_rows.append(
                    {"scheme": scheme, "subset": subset, "n": n, "measure": measure, **point, "ci_lower": lower, "ci_upper": upper, "valid_boot": len(finite)}
                )
            if "signed_pe_adjusted" in replicates_sb:
                for marginal, adjusted in ADJUSTED_PAIRS:
                    difference = replicates_sb[marginal] - replicates_sb[adjusted]
                    lower, upper = np.quantile(difference[np.isfinite(difference)], probabilities)
                    paired_rows.append(
                        {
                            "scheme": scheme,
                            "subset": subset,
                            "n": n,
                            "measure": marginal,
                            "minus": adjusted,
                            "difference": points[marginal] - points[adjusted],
                            "ci_lower": lower,
                            "ci_upper": upper,
                        }
                    )
    return pd.DataFrame(reliability_rows), pd.DataFrame(paired_rows)


def conditional_influence(
    half: pd.DataFrame, partial_vif: pd.Series, tolerance: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Leave-one-out influence of each participant on odd-even Pearson r of the adjusted slopes.

    Returns r(without i) - r(all) per complete pair and a summary by measure. Since
    r = sum(z_odd z_even) / (n-1), the z-score products are correlated with the full-session
    partial VIF to describe dependence on collinearity.
    """
    odd_even = half.loc[half.scheme == "odd_even"].set_index(["participant_id", "half"]).unstack("half")
    rows, summary = [], []
    for _, measure in ADJUSTED_PAIRS:
        pairs = odd_even[measure].dropna()
        odd, even = pairs["odd"].to_numpy(), pairs["even"].to_numpy()
        vif = partial_vif.loc[pairs.index].to_numpy()
        product = stats.zscore(odd) * stats.zscore(even)
        r = stats.pearson(odd, even)
        summary.append({
            "measure": measure, "n": len(pairs), "pearson": r,
            "sb_pearson": stats.spearman_brown(r, tolerance), "spearman": stats.spearman(odd, even),
            "zprod_vs_partial_vif_pearson": stats.pearson(product, vif),
            "zprod_vs_partial_vif_spearman": stats.spearman(product, vif),
        })
        for i, pid in enumerate(pairs.index):
            keep = np.arange(len(pairs)) != i
            without = stats.pearson(odd[keep], even[keep])
            rows.append({
                "measure": measure, "participant_id": pid, "pearson_all": r,
                "pearson_without": without, "change": without - r,
                "z_odd_times_z_even": product[i], "partial_vif": vif[i],
                "cond_odd": odd_even.at[pid, ("condition_number", "odd")],
                "cond_even": odd_even.at[pid, ("condition_number", "even")],
                "residual_pe_sd_odd": odd_even.at[pid, ("residual_pe_sd", "odd")],
                "residual_pe_sd_even": odd_even.at[pid, ("residual_pe_sd", "even")],
                "coef_odd": odd[i], "coef_even": even[i],
            })
    return pd.DataFrame(rows), pd.DataFrame(summary)


def run_conditional_reliability(
    trials: pd.DataFrame,
    sample: Mapping[str, Any],
    geometry_settings: Mapping[str, Any],
    reliability_settings: Mapping[str, Any],
) -> dict[str, pd.DataFrame]:
    """Half coefficients, conditional reliability, paired differences and participant influence.

    Trials: ``geometry.design_trials`` (identifiability sample, in participant and trial order)
    joined with ``split_half_assignments``. Settings: the ``reliability`` section and its
    ``conditional`` subsection.
    """
    conditional = reliability_settings["conditional"]
    design = geometry.design_trials(trials, sample, geometry_settings["columns"])
    keys = list(dict.fromkeys(["participant_id", "trial_id", *reliability_settings["trial_sort_keys"]]))
    assignments = split_half_assignments(design[keys], reliability_settings["trial_sort_keys"])
    joined = design.merge(
        assignments[["participant_id", "trial_id", "split_included", "odd_even_half", "first_second_half"]],
        on=["participant_id", "trial_id"],
        validate="one_to_one",
    )
    participants = sorted(joined["participant_id"].unique())
    schemes = {name: list(halves) for name, halves in reliability_settings["split_schemes"].items()}
    covariates = list(reliability_settings["covariates"])
    half = half_design_coefficients(joined, schemes, conditional["outcome"], conditional["valence"], conditional["signed_pe"], covariates)
    replicates = int(reliability_settings["bootstrap_replicates"])
    full_indices = stats.bootstrap_indices(len(participants), replicates, int(reliability_settings["bootstrap_seed"]), reliability_settings["bootstrap_index_dtype"])
    table, paired = conditional_reliability(
        half,
        participants,
        schemes,
        3 + len(covariates),
        conditional["condition_thresholds"],
        full_indices,
        int(conditional["bootstrap_seed"]),
        replicates,
        conditional["interval_probabilities"],
        float(reliability_settings["spearman_brown_tolerance"]),
    )
    diagnostics = geometry.participant_geometry(
        design, geometry_settings["pe_noise_sd"], geometry_settings["estimability_tolerance"]
    )
    influence, summary = conditional_influence(
        half, diagnostics.set_index("participant_id")["partial_vif"], float(reliability_settings["spearman_brown_tolerance"])
    )
    return {
        "half_coefficients": half, "conditional_reliability": table, "conditional_reliability_paired": paired,
        "conditional_influence": influence, "conditional_influence_summary": summary,
    }
