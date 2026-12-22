"""Numbers reported in the manuscript, collected from the analysis outputs as (key, value, kind) records.

``latex_macros`` writes one definition per key, read in LaTeX with ``\\fbnum{key}``. Missing output
files are skipped, so their numbers are absent.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

Record = tuple[str, Any, str]


def format_value(value: Any, kind: str) -> str:
    """Text of a number for the manuscript, negative values and '<0.001' in LaTeX math mode.

    Kinds: estimate (three decimals), p ('<0.001', else four decimals below 0.01 and three above),
    count (integer), small (three significant digits), scientific (three significant digits times a
    power of ten), decimal (one decimal), probability (four decimals), partial (six decimals),
    simulation-p<d> (d decimals, default two) and interval ("[lower, upper]", three decimals).
    """
    if kind == "interval":
        lower, upper = value
        return f"[{format_value(lower, 'estimate')}, {format_value(upper, 'estimate')}]"
    if kind.startswith("simulation-p"):
        text = f"{value:.{int(kind.removeprefix('simulation-p') or 2)}f}"
    elif kind == "partial":
        text = f"{value:.6f}"
    elif kind == "probability":
        text = f"{value:.4f}"
    elif kind == "count":
        text = f"{int(value)}"
    elif kind == "p":
        text = "<0.001" if value < 0.001 else (f"{value:.4f}" if value < 0.01 else f"{value:.3f}")
    elif kind == "scientific":
        mantissa, exponent = f"{value:.2e}".split("e")
        return rf"${mantissa}\times 10^{{{int(exponent)}}}$"
    elif kind == "decimal":
        text = f"{value:.1f}"
    elif kind == "small":
        text = f"{value:.3g}"
    else:
        text = f"{value:.3f}"
    return f"${text}$" if text.startswith(("-", "<")) else text


def key_of(*parts: str) -> str:
    """Key from words: lower case letters, digits and hyphens."""
    return re.sub(r"[^a-z0-9]+", "-", "-".join(parts).lower()).strip("-")


def _read(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def simulation_p(key: str, p: float, draws: int, multiplier: int = 1) -> list[Record]:
    """Plus-one tail probability and its Monte Carlo SE sqrt(B q (1 - q)) / (B + 1), q the exceedance fraction.

    The probability is printed to the decimal place below the leading digit of its SE (at least two
    decimals; SE 0.0008 gives three). For the smallest Holm p in a family, ``multiplier`` (family size,
    conditional on the observed rank) scales both.
    """
    q = (p * (draws + 1) - 1) / draws
    se = np.sqrt(draws * q * (1 - q)) / (draws + 1)
    scaled = se * multiplier
    decimals = max(2, -int(np.floor(np.log10(scaled))) - 1) if scaled > 0 else 2
    return [(key, p * multiplier, f"simulation-p{decimals}"), (key + "-mcse", scaled, "probability")]


def coefficient_interval(prefix: str, row: pd.Series) -> list[Record]:
    """CR1 standard error and confidence limits of a fitted interaction."""
    return [(prefix + "-se", row.cr1_se, "estimate"), (prefix + "-ci", (row.ci_lower, row.ci_upper), "interval")]


def ds003474_numbers(results: Path) -> list[Record]:
    """Reliability, geometry, exact-design recovery, conditional reliability, symptom models (ds003474)."""
    out: list[Record] = []
    rel = _read(results / "reliability" / "ds003474_reliability.csv")
    if rel is not None:
        for scheme in ("odd_even", "first_second"):
            for statistic in ("spearman_brown_pearson", "spearman_brown_spearman"):
                x = rel[(rel.measure == "signed_PE_coupling") & (rel.split_scheme == scheme) & (rel.statistic == statistic)].iloc[0]
                out += [(key_of("pe-coupling", statistic, scheme), x.estimate, "estimate"),
                        (key_of("pe-coupling", statistic, scheme, "ci"), (x.ci_lower, x.ci_upper), "interval")]
    g, p = _read(results / "geometry" / "design_summary.csv"), _read(results / "geometry" / "participant_geometry.csv")
    if g is not None and p is not None:
        g = g.iloc[0]
        out += [("pooled-valence-pe-r", g.predictor_correlation, "estimate"), ("pooled-vif", g.joint_vif, "decimal"),
                ("median-partial-vif", p.partial_vif.median(), "decimal"), ("n-partial-vif-gt-10", int((p.partial_vif > 10).sum()), "count"),
                ("n-condition-gt-1000", int((p.condition_number > 1000).sum()), "count"),
                ("n-low-within-valence-pe-variance", int(p.pe_practically_low_variance_both.astype(bool).sum()), "count"),
                ("median-residual-pe-sd", p.residual_pe_sd.median(), "estimate")]
    ms = _read(results / "identifiability" / "model_selection.csv")
    if ms is not None:
        for mech in ("valence", "signed_pe"):
            x = ms[(ms.noise_id == "moderate_noise") & (ms.mechanism == mech)].iloc[0]
            out.append((key_of("bic-selection", mech), x.correct_model_selection_rate, "estimate"))
    rec = _read(results / "identifiability" / "recovery.csv")
    if rec is not None:
        for noise in ("low_noise", "moderate_noise", "high_noise"):
            part = rec[rec.noise_id == noise]
            for mech, est in (("valence", "valence_direct"), ("signed_pe", "signed_pe_only"), ("valence", "signed_pe_only"), ("signed_pe", "valence_direct"),
                              ("valence", "valence_adjusted_for_pe"), ("signed_pe", "signed_pe_adjusted_for_valence")):
                x = part[(part.mechanism == mech) & (part.estimator_id == est)].iloc[0]
                out += [(key_of("recovery", noise, mech, "generator", est, "pearson"), x.recovery_median, "estimate"),
                        (key_of("recovery", noise, mech, "generator", est, "spearman"), x.spearman_recovery_median, "estimate")]
    cr = _read(results / "conditional_reliability" / "conditional_reliability.csv")
    if cr is not None:
        for _, x in cr.iterrows():
            base = key_of("reliability", x.measure, x.scheme, x.subset)
            out += [(base + "-sb-pearson", x.spearman_brown_pearson, "estimate"), (base + "-sb-spearman", x.spearman_brown_spearman, "estimate"),
                    (base + "-pearson", x.pearson_r, "estimate"), (base + "-spearman", x.spearman_r, "estimate"),
                    (base + "-ci", (x.ci_lower, x.ci_upper), "interval"), (base + "-n", int(x.n), "count")]
    correlation = _read(results / "symptoms" / "context_correlation.csv")
    if correlation is not None:
        out += [("stai-bdi-vif", correlation.vif.item(), "decimal"), ("stai-bdi-r", correlation.pearson_r.item(), "estimate"),
                ("stai-bdi-p", correlation.p.item(), "p"), ("symptom-n", correlation.n_participants.item(), "count")]
    traits = _read(results / "external_traits/result.csv")
    if traits is not None:
        x = traits.iloc[0]
        out += [("bis-partial", x.partial_Spearman_rho, "estimate")] + simulation_p("bis-p", x.permutation_two_sided_p, x.permutation_replicates)
    slopes = _read(results / "symptoms/context_slopes.csv")
    if slopes is not None:
        for _, row in slopes.iterrows():
            prefix = key_of(row.quantity)
            out += coefficient_interval(prefix, row) + [(prefix, row.estimate, "estimate"), (prefix + "-p", row.p, "p")]
    assoc = _read(results / "symptom_feature_profile/participant_associations.csv")
    if assoc is not None:
        x = assoc[assoc.test == "stai_vs_theta_gain_given_bdi"].iloc[0]
        out += [("stai-partial", x.statistic, "estimate")] + simulation_p("stai-partial-p", x.permutation_p, x.permutations)
    assoc = _read(results / "symptom_behavior/associations.csv")
    if assoc is not None:
        x = assoc[assoc.test == "theta_gain_vs_nogo_minus_go"].iloc[0]
        out += [("nogo-gain", x.spearman_rho, "estimate")]
        family = assoc[assoc.family == x.family]
        if x.permutation_p != family.permutation_p.min() or not np.isclose(x.permutation_p_holm, len(family) * x.permutation_p):
            raise ValueError("Check Holm rank and truncation before scaling the Monte Carlo SE")
        out += simulation_p("nogo-gain-p", x.permutation_p, x.permutations)
        out += simulation_p("nogo-gain-holm", x.permutation_p, x.permutations, len(family))
    bt = _read(results / "symptoms" / "benchmark_within_group.csv")
    if bt is not None:
        x = bt.iloc[0]
        out += [("benchmark-pe-stai-estimate", x.estimate, "estimate"), ("benchmark-pe-stai-p", x.p, "p"),
                ("benchmark-pe-stai-se", x.cr1_se, "estimate"), ("benchmark-pe-stai-ci", (x.ci_lower, x.ci_upper), "interval")]
    cm = _read(results / "symptoms" / "context_models.csv")
    if cm is not None:
        jd = cm[cm.model == "joint_decomposition"]
        for term, name in (("feedback_negative:stai_dep_z", "stai-valence"), ("positive_pe_within_participant_valence_centered:bdi_dep_z", "bdi-positive-pe-magnitude")):
            x = jd[jd.term == term].iloc[0]
            out += [(key_of("decomposition", name, "estimate"), x.estimate, "estimate"), (key_of("decomposition", name, "holm-p"), x.holm_p, "probability")]
            out += coefficient_interval("decomposition-" + name, x)
        for model, term, prefix in [
            ("joint_direct", "feedback_negative:stai_dep_z", "direct-stai"),
            ("joint_direct", "feedback_negative:bdi_dep_z", "direct-bdi"),
            ("residualized_stai_decomposition", "feedback_negative:stai_resid_BDI_dep_z", "residual-stai"),
        ]:
            x = cm[(cm.model == model) & (cm.term == term)].iloc[0]
            out += coefficient_interval(prefix, x) + [(prefix, x.estimate, "estimate"), (prefix + "-p", x.p, "p")]
        terms = jd[jd.term.str.contains("stai") & jd.term.str.contains("pe_")]
        out.append(("decomposition-n-stai-pe-terms-holm-lt-05", int((terms.holm_p < 0.05).sum()), "count"))
    wb = _read(results / "symptoms" / "context_wild_bootstrap.csv")
    if wb is not None:
        x = wb[(wb.run == "statsmodels_choice_weights") & (wb.term == "feedback_negative:stai_dep_z")].iloc[0]
        out += simulation_p("decomposition-stai-valence-wild-p", x.wild_p, x.replicates)
    return out


def refit_numbers(results: Path) -> list[Record]:
    """Refit fidelity (residual and overall) and trajectory recovery (ds003474)."""
    out: list[Record] = []
    f = _read(results / "behavior" / "refit_fidelity.csv")
    if f is not None:
        sel = (f["f"] >= 0.93) & (f["rho"] < 0.5)
        both = sel & (f["true_residual_sd"] > 0.01) & (f["fitted_residual_sd"] > 0.01)
        dep = f[f.group == "DEP"]
        out += [("refit-n", len(f), "count"), ("refit-dep-r", dep.r.median(), "estimate"),
                ("refit-dep-g", dep.g.median(), "estimate"), ("refit-dep-low", (dep.rho < .5).sum(), "count")]
        out += [("refit-median-overall-fidelity", f["f"].median(), "estimate"), ("refit-median-residual-fidelity", f["rho"].median(), "estimate"),
                ("refit-n-high-overall-low-residual", int(sel.sum()), "count"), ("refit-n-fidelity-limited", int(both.sum()), "count"),
                ("refit-n-conditioning-limited", int((sel & ~both).sum()), "count")]
    t = _read(results / "fidelity" / "trajectory_summary.csv")
    if t is not None:
        for subset in t.subset.unique():
            x = t[(t.progression == True) & (t.subset == subset) & np.isclose(t.noise_sd, 1.25) & (t.mechanism == "signed_pe")]  # noqa: E712
            if len(x):
                x = x.iloc[0]
                for column in ("oracle_target_recovery_mean", "refit_target_recovery_mean", "oracle_target_spearman_recovery_mean",
                               "refit_target_spearman_recovery_mean", "refit_target_detection_mean", "refit_competing_detection_mean"):
                    if column in x:
                        out.append((key_of("trajectory", subset, column), x[column], "estimate"))
                out.append((key_of("trajectory", subset, "n"), int(x.n), "count"))
        for x in t[(t.subset == "all") & np.isclose(t.noise_sd, 1.25) & (t.mechanism == "signed_pe")].itertuples():
            for fit in ("oracle", "refit"):
                if x.progression:
                    for effect in ("target", "competing"):
                        for test in ("", "hc3_"):
                            col = f"{fit}_{effect}_{test}detection_mean"
                            out.append((key_of("percent", col), 100 * getattr(x, col), "decimal"))
                else:
                    out.append((key_of("no-progression", fit), getattr(x, fit + "_target_recovery_mean"), "estimate"))
    return out


def latent_numbers(results: Path) -> list[Record]:
    """Chosen-value and PE-magnitude symptom models; P3-minus-N2 and delta comparators (ds003474)."""
    out: list[Record] = []
    c = _read(results / "latent_symptom_models" / "coefficients.csv")
    if c is not None:
        c = c.set_index(["latent_model", "specification", "term"])
        for model in ("separate_rate", "one_rate"):
            for spec, term, name in (("chosen_value_without_rt_progression", "feedback_negative:stai_dep_z", "stai-valence-no-rt"),
                                     ("chosen_value", "q_chosen_participant_centered:bdi_dep_z", "bdi-chosen-value"),
                                     ("pe_magnitude", "positive_pe_magnitude_centered:bdi_dep_z", "bdi-positive-pe-magnitude")):
                if (model, spec, term) in c.index:
                    x = c.loc[(model, spec, term)]
                    out += [(key_of("latent", model, name, "estimate"), x["estimate"], "estimate"), (key_of("latent", model, name, "p"), x["p"], "p")]
    c = _read(results / "outcome_comparators" / "coefficients.csv")
    if c is not None:
        for comparison in ("p3n2", "delta"):
            x = c[(c.comparison == comparison) & (c.outcome == f"{comparison}_outcome_z") & c.term.str.contains("bdi") & c.latent_model.ne("none")]
            out.append((key_of("comparator", comparison, "n-bdi-terms-p-lt-05"), int((x.p < 0.05).sum()), "count"))
    return out


def ds004532_numbers(results: Path) -> list[Record]:
    """Predictor geometry, participant recovery and the joint-model table (ds004532)."""
    out: list[Record] = []
    geo = _read(results / "external_behavior" / "geometry.csv")
    if geo is not None:
        for _, x in geo.iterrows():
            out += [(key_of("ext", x.analysis_role, x.model, "within-session-r"), x.fixed_effects_relevant_within_session_correlation, "estimate"),
                    (key_of("ext", x.analysis_role, x.model, "vif"), x.fixed_effects_relevant_VIF, "decimal")]
    for directory, prefix in ((results, "ext"), (results / "map", "ext-map")):
        recovery = _read(directory / "external_behavior" / "participant_recovery.csv")
        if recovery is not None:
            for x in recovery.itertuples(index=False):
                base = key_of(prefix, x.analysis_role, "recovery", x.true_individual_difference_source)
                out += [(base, x.recovery_correlation_median, "estimate"),
                        (base + "-replicates", x.replicates, "count")]
    table = _read(results / "tables" / "external_model_table.csv")
    if table is not None:
        for _, x in table.iterrows():
            base = key_of("ext", x.analysis_role, x.latent_model)
            out += [(base + "-valence-beta", x.valence_beta, "estimate"), (base + "-pe-beta", x.pe_beta, "estimate"), (base + "-pe-se", x.pe_se, "estimate"),
                    (base + "-pe-p", x.pe_p, "p"), (base + "-r2-pe-given-valence", x.partial_r2_pe_given_valence, "small"),
                    (base + "-r2-valence-given-pe", x.partial_r2_valence_given_pe, "small"),
                    (base + "-heldout-delta", x.heldout_total_delta, "estimate"), (base + "-heldout-ci", (x.heldout_ci_lower, x.heldout_ci_upper), "interval")]
    return out


PRIMARY_MEASURES = ("direct_theta_gain", "signed_PE_coupling", "FRN_P3_N2", "delta", "RewP")
EXTERNAL_FEATURES = ("fcz_theta", "frontocentral_theta", "posterior_theta", "p3_minus_n2")
COMPARISON_PROCEDURES = ("unconstrained_ml", "bounded_ml", "map", "hierarchical")


def _at_bound(frame: pd.DataFrame, low: float = 0.001, high: float = 0.999) -> pd.Series:
    """True where any learning rate is at or beyond a practical bound (<= low or >= high)."""
    rates = frame[["alpha_positive", "alpha_negative"]]
    return ((rates <= low) | (rates >= high)).any(axis=1)


def reliability_table_numbers(results: Path) -> list[Record]:
    """Split-half reliability (Spearman-Brown Pearson and Spearman, bootstrap 95% interval, N) for every measure."""
    out: list[Record] = []
    rel = _read(results / "reliability" / "ds003474_reliability.csv")
    if rel is not None:
        for measure in PRIMARY_MEASURES:
            for scheme in ("odd_even", "first_second"):
                part = rel[(rel.measure == measure) & (rel.split_scheme == scheme)].set_index("statistic")
                base = key_of("table-rel-primary", measure, scheme)
                x = part.loc["spearman_brown_pearson"]
                out += [(base, x.estimate, "estimate"), (base + "-ci", (x.ci_lower, x.ci_upper), "interval"),
                        (base + "-spearman", part.loc["spearman_brown_spearman"].estimate, "estimate"), (base + "-n", int(x.n_participants), "count")]
    main = _read(results / "reliability" / "ds004532_reliability.csv")
    if main is not None:
        for _, x in main.iterrows():
            base = key_of("table-rel", x.analysis_role, "fcz-theta", x.split_scheme)
            out += [(base, x.spearman_brown, "estimate"), (base + "-ci", (x.spearman_brown_ci_lower, x.spearman_brown_ci_upper), "interval"),
                    (base + "-spearman", x.spearman_brown_spearman, "estimate"), (base + "-n", int(x.n_sessions), "count")]
    feat = _read(results / "reliability" / "ds004532_features_reliability.csv")
    if feat is not None:
        # FCz theta is taken from the measurement reliability table above, not from the feature table
        for (role, feature, scheme), x in feat.set_index(["analysis_role", "feature", "split_scheme"]).iterrows():
            if feature in EXTERNAL_FEATURES and feature != "fcz_theta":
                base = key_of("table-rel", role, feature, scheme)
                out += [(base, x.spearman_brown, "estimate"), (base + "-ci", (x.spearman_brown_ci_lower, x.spearman_brown_ci_upper), "interval"),
                        (base + "-spearman", x.spearman_brown_spearman, "estimate"), (base + "-n", int(x.n_sessions), "count")]
    return out


def geometry_range_numbers(results: Path) -> list[Record]:
    """Ranges of the participant design diagnostics and paired marginal-minus-conditional reliability differences."""
    out: list[Record] = []
    p = _read(results / "geometry" / "participant_geometry.csv")
    if p is not None:
        out += [("min-condition-number", p.condition_number.min(), "small"), ("max-condition-number", p.condition_number.max(), "small"),
                ("min-residual-pe-sd", p.residual_pe_sd.min(), "small"), ("n-learning-rate-at-bound", int(_at_bound(p).sum()), "count"),
                ("n-designs", len(p), "count")]
    half = _read(results / "conditional_reliability" / "half_coefficients.csv")
    if half is not None:
        out += [("n-joint-half-designs", len(half), "count"),
                ("n-full-rank-half-designs", half.full_rank.sum(), "count")]
    influence = _read(results / "conditional_reliability" / "conditional_influence.csv")
    if influence is not None:
        for measure, group in influence.groupby("measure"):
            row = group.loc[group.partial_vif.idxmax()]
            base = key_of("influence", measure)
            out += [(base + "-all", row.pearson_all, "estimate"),
                    (base + "-without-max-vif", row.pearson_without, "estimate")]
    pd_ = _read(results / "conditional_reliability" / "conditional_reliability_paired.csv")
    if pd_ is not None:
        for _, x in pd_.iterrows():
            base = key_of("paired", x.scheme, x.subset, x.measure)
            out += [(base, x.difference, "estimate"), (base + "-ci", (x.ci_lower, x.ci_upper), "interval")]
    return out


def method_comparison_numbers(results: Path) -> list[Record]:
    """Geometry, joint recovery and conditional PE reliability under each fitting procedure (``results/<procedure>/``)."""
    out: list[Record] = []
    for procedure in COMPARISON_PROCEDURES:
        base = results / procedure
        key = key_of("method", procedure)
        p = _read(base / "geometry" / "participant_geometry.csv")
        if p is not None:
            out += [(key + "-n-learning-rate-at-bound", int(_at_bound(p).sum()), "count"),
                    (key + "-n-condition-gt-1000", int((p.condition_number > 1000).sum()), "count"),
                    (key + "-max-condition-number", p.condition_number.max(), "small"),
                    (key + "-min-residual-pe-sd", p.residual_pe_sd.min(), "small"),
                    (key + "-median-partial-vif", p.partial_vif.median(), "decimal"),
                    (key + "-n-partial-vif-gt-10", int((p.partial_vif > 10).sum()), "count")]
            if procedure == "unconstrained_ml":
                ordinary = p.loc[p.condition_number <= 1000, "condition_number"]
                low = p.pe_practically_low_variance_both
                other = p.loc[(p.condition_number > 1000) & ~low, "condition_number"]
                out += [(key + "-n-condition-le-1000", len(ordinary), "count"),
                        (key + "-min-condition-le-1000", ordinary.min(), "decimal"),
                        (key + "-max-condition-le-1000", ordinary.max(), "decimal"),
                        (key + "-n-low-variance", low.sum(), "count")]
                if len(other) == 1:
                    out.append((key + "-isolated-condition", other.item(), "scientific"))
                if low.any():
                    for column in ("condition_number", "residual_pe_sd"):
                        values = p.loc[low, column]
                        out += [(key_of(key, "low-variance", column, "min"), values.min(), "scientific"),
                                (key_of(key, "low-variance", column, "max"), values.max(), "scientific")]
        g = _read(base / "geometry" / "design_summary.csv")
        if g is not None:
            out += [(key + "-pooled-valence-pe-r", g.iloc[0].predictor_correlation, "estimate"), (key + "-pooled-vif", g.iloc[0].joint_vif, "decimal")]
        rec = _read(base / "identifiability" / "recovery.csv")
        if rec is not None:
            part = rec[rec.noise_id == "moderate_noise"]
            for mech, est in (("valence", "valence_adjusted_for_pe"), ("signed_pe", "signed_pe_adjusted_for_valence")):
                x = part[(part.mechanism == mech) & (part.estimator_id == est)].iloc[0]
                out += [(key_of(key, "joint-recovery", mech, "pearson"), x.recovery_median, "estimate"),
                        (key_of(key, "joint-recovery", mech, "spearman"), x.spearman_recovery_median, "estimate")]
        sens = _read(base / "identifiability" / "recovery_sensitivity.csv")
        if sens is not None:
            for noise in ("low_noise", "moderate_noise", "high_noise"):
                for mech in ("valence", "signed_pe"):
                    x = sens[(sens.noise_id == noise) & (sens.mechanism == mech) & (sens["drop"] == 8)].iloc[0]
                    out += [(key_of(key, "drop-8", noise, mech, "pearson"), x.median_pearson, "estimate"),
                            (key_of(key, "drop-8", noise, mech, "spearman"), x.median_spearman, "estimate"),
                            (key_of(key, "drop-8", noise, mech, "marginal"), x.median_marginal, "estimate")]
        cr = _read(base / "conditional_reliability" / "conditional_reliability.csv")
        if cr is not None:
            for _, x in cr[cr.measure.isin(["signed_pe_adjusted", "signed_pe"]) & cr.subset.isin(["full_rank", "cond_1000"])].iterrows():
                b = key_of(key, "reliability", x.measure, x.scheme, x.subset)
                out += [(b + "-sb-pearson", x.spearman_brown_pearson, "estimate"), (b + "-spearman", x.spearman_r, "estimate"),
                        (b + "-ci", (x.ci_lower, x.ci_upper), "interval"), (b + "-n", int(x.n), "count")]
    return out


def unconstrained_stage_numbers(results: Path) -> list[Record]:
    """Extreme designs and joint recovery at moderate noise for the staged unconstrained fit and its initial stage alone."""
    out: list[Record] = []
    for procedure in ("unconstrained_ml", "unconstrained_ml_initial_stage"):
        key = key_of("stages", procedure)
        p = _read(results / procedure / "geometry" / "participant_geometry.csv")
        if p is not None:
            out += [(key + "-n-designs", len(p), "count"), (key + "-n-condition-gt-1000", int((p.condition_number > 1000).sum()), "count"),
                    (key + "-n-learning-rate-at-bound", int(_at_bound(p).sum()), "count")]
        rec = _read(results / procedure / "identifiability" / "recovery.csv")
        if rec is not None:
            part = rec[rec.noise_id == "moderate_noise"]
            pearson = []
            for mech, est in (("valence", "valence_adjusted_for_pe"), ("signed_pe", "signed_pe_adjusted_for_valence")):
                x = part[(part.mechanism == mech) & (part.estimator_id == est)].iloc[0]
                pearson.append(x.recovery_median)
                out += [(key_of(key, "joint-recovery", mech, "pearson"), x.recovery_median, "estimate"),
                        (key_of(key, "joint-recovery", mech, "spearman"), x.spearman_recovery_median, "estimate")]
            out.append((key + "-max-joint-recovery-pearson", max(pearson), "estimate"))
    return out


def comparison_numbers(results: Path) -> list[Record]:
    """Collect paired behavioral refits and neural recovery, including cross-method fits."""
    out = []
    procedures = (*COMPARISON_PROCEDURES[:-1], "cross_bounded_ml_to_hierarchical", "cross_hierarchical_to_map")
    for procedure in procedures:
        for key, value, kind in refit_numbers(results / procedure):
            if key.startswith(("refit-", "trajectory-all-")):
                out.append((key_of(procedure, key), value, kind))
    return out


def external_comparisons(results: Path) -> list[Record]:
    """Joint fits and random-slope calibration for each cohort, visit and procedure."""
    out = []
    roles = {"primary_study1_untreated": "s1", "confirmation_study2_placebo": "s2", "study2_second_session": "other"}
    for folder in ("", "map", "other_visit/hierarchical", "other_visit/map"):
        path = results / folder
        method = "map" if folder.endswith("map") else "hier"
        table = _read(path / "tables/external_model_table.csv")
        if table is None:
            continue
        for row in table.itertuples(index=False):
            key = key_of(method, roles[row.analysis_role], row.latent_model)
            for col in ("valence_beta", "valence_se", "pe_beta", "pe_se", "pe_p", "heldout_total_delta"):
                out.append((key_of(key, col), getattr(row, col), "p" if col == "pe_p" else "estimate"))
            out += [(key + "-ci", (row.heldout_ci_lower, row.heldout_ci_upper), "interval"),
                    (key + "-pe-r2", row.partial_r2_pe_given_valence, "partial"),
                    (key + "-valence-r2", row.partial_r2_valence_given_pe, "partial")]
        fits = _read(path / "models/fits.csv")
        if fits is not None:
            for (role, model), part in fits.groupby(["analysis_role", "latent_model"]):
                key = key_of(method, roles[role], model)
                bic = part.set_index("EEG_model").BIC
                out.append((key + "-bic", bic.joint - bic.valence_only, "estimate"))
        geometry = _read(path / "external_behavior/geometry.csv")
        if geometry is not None:
            for row in geometry.itertuples():
                key = key_of(method, roles[row.analysis_role], row.model)
                out.append((key + "-vif", row.fixed_effects_relevant_VIF, "decimal"))
        recovery = _read(path / "external_behavior/participant_recovery.csv")
        if recovery is not None:
            for row in recovery.itertuples():
                key = key_of(method, roles[row.analysis_role], "recovery", row.true_individual_difference_source)
                out.append((key, row.recovery_correlation_median, "estimate"))
        coeff = _read(path / "models/coefficients.csv")
        if coeff is not None:
            for row in coeff.query("EEG_model == 'valence_only' and latent_model == 'one_rate'").itertuples():
                key = key_of(method, roles[row.analysis_role])
                out += [(key + "-n", row.n_sessions, "count"), (key + "-contrast", row.estimate, "estimate"),
                        (key + "-se", row.CR1_standard_error, "estimate")]
        if not folder:
            null = _read(path / "models/heldout_null.csv")
            if null is not None:
                rejection = 100 * null.null_share_signflip_p_lt_0_05
                out += [("signflip-min", rejection.min(), "decimal"), ("signflip-max", rejection.max(), "decimal")]
        cal = _read(path / "models/heldout_heterogeneity_summary.csv")
        if cal is None:
            continue
        for (role, model, se), part in cal.groupby(["analysis_role", "latent_model", "se"]):
            key = key_of(method, roles[role], model, se)
            row = part.iloc[0]
            out += [(key + "-q", row.q, "decimal"), (key + "-p", row.p, "p"), (key + "-i", row.i2, "decimal"),
                    (key + "-tau", row.tau2, "estimate"), (key + "-mean", row["mean"], "estimate"),
                    (key + "-rho", row.rho1_median, "estimate")]
            for x in part.itertuples():
                out.append((key_of(key, x.center, x.baseline), x.percentile, "decimal"))
    return out


def shared_slope_numbers(results: Path) -> list[Record]:
    """Shared-slope mixture by sign (workflow 33): BIC selection rates and own-slope joint and single-predictor recovery."""
    out: list[Record] = []
    frame = _read(results / "identifiability" / "shared_slope_sign.csv")
    if frame is None:
        return out
    for (sign, level), part in frame.groupby(["sign", "level"], sort=False):
        base = key_of("shared-slope", "cancel" if sign > 0 else "reinforce", level)
        first = part.iloc[0]
        for model in ("joint_valence_signed_pe", "valence", "signed_pe", "null"):
            rate = first[f"selection_rate__{model}"]
            out += [(key_of(base, "select", model), rate, "estimate"),
                    (key_of(base, "select", model, "percent"), 100 * rate, "decimal")]
        for est, name in (("valence_adjusted_for_pe", "joint-valence"), ("signed_pe_adjusted_for_valence", "joint-pe"),
                          ("valence_direct", "single-valence"), ("signed_pe_only", "single-pe")):
            x = part[part.estimator_id == est].iloc[0]
            out += [(key_of(base, name, "pearson"), x.recovery_median, "estimate"),
                    (key_of(base, name, "spearman"), x.spearman_recovery_median, "estimate")]
    return out


def collect(results: Path) -> pd.DataFrame:
    """All records of the results folder, one row per key (key, value text, kind)."""
    records = (ds003474_numbers(results) + refit_numbers(results) + latent_numbers(results) + ds004532_numbers(results)
               + shared_slope_numbers(results) + reliability_table_numbers(results) + geometry_range_numbers(results) + method_comparison_numbers(results) + unconstrained_stage_numbers(results)
               + comparison_numbers(results) + external_comparisons(results))
    frame = pd.DataFrame([{"key": k, "text": format_value(v, kind), "kind": kind} for k, v, kind in records])
    if frame["key"].duplicated().any():
        raise ValueError(f"Duplicate number keys: {sorted(frame.loc[frame['key'].duplicated(), 'key'])}")
    return frame


def latex_macros(frame: pd.DataFrame) -> str:
    """LaTeX definitions: ``\\fbnum{key}`` expands to the number text (undefined keys expand to '??')."""
    lines = ["% Generated by workflow/19_manuscript_numbers.py; do not edit.",
             r"\providecommand{\fbnum}[1]{\ifcsname fbnum@#1\endcsname\csname fbnum@#1\endcsname\else ??\fi}"]
    lines += [rf"\expandafter\def\csname fbnum@{k}\endcsname{{{t}}}" for k, t in zip(frame["key"], frame["text"])]
    return "\n".join(lines) + "\n"
