"""STAI and BDI-II moderation of feedback FCz theta in ds003474.

Trial-level models with participant fixed effects (dummy columns) and participant-clustered CR1
errors: benchmark models and the BDI-group symptom-context models.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy import stats as sps

from fbeeg import regression, stats


def sample_zscore(values: pd.Series) -> pd.Series:
    """(x - mean) / SD with the sample SD (ddof 1); raises RuntimeError for a non-positive SD."""
    x = pd.to_numeric(values, errors="raise").astype(float)
    sd = float(x.std(ddof=1))
    if not np.isfinite(sd) or sd <= 0:
        raise RuntimeError("Invalid SD for standardization.")
    return (x - float(x.mean())) / sd


def _strip_participant(table: pd.DataFrame, participant: str) -> pd.DataFrame:
    table = table.copy()
    table[participant] = table[participant].astype("string").str.strip()
    return table


def _is_true(values: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.astype(bool)
    mapped = values.astype("string").str.strip().str.lower().map({"true": True, "false": False, "1": True, "0": False})
    if mapped.isna().any():
        raise RuntimeError("Invalid Boolean values.")
    return mapped.astype(bool)


def within_group_benchmark(table: pd.DataFrame, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Benchmark M1 signed-PE x STAI interaction per elevated-group STAI SD (``stai_dep_z``).

    Same complete cases and CR1 specification as M1; the centring shift is absorbed by the
    signed-PE main effect.
    """
    samples = context_samples(table, settings)
    model = next(m for m in settings["benchmark"]["models"] if m["id"] == "M1")
    target = next(iter(model["targets"]))
    moderator = target.split(":")[-1]
    formula = model["formula"].replace(moderator, "stai_dep_z")
    term = target.replace(moderator, "stai_dep_z")
    fit = regression.statsmodels_cr1(formula, samples["DEP"], settings["participant"], settings["confidence_level"])
    i = list(fit["terms"]).index(term)
    stai = settings["context"]["stai"]
    ratio = samples["scales"][stai].std() / samples["participants"][stai].std()
    return pd.DataFrame([dict(term=term, estimate=fit["beta"][i], cr1_se=fit["se"][i], t=fit["t"][i],
                              p=fit["p"][i], ci_lower=fit["ci_lo"][i], ci_upper=fit["ci_hi"][i],
                              clusters=fit["clusters"], sd_ratio=ratio)])


def benchmark_models(table: pd.DataFrame, settings: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """Benchmark models of ``settings['benchmark']``: statsmodels OLS with CR1 errors by participant.

    The conventional signed-PE x STAI model, direct-valence and valence/PE-magnitude decompositions
    with sample-standardized STAI, and residualized-STAI, low-BDI, all-participant and
    alternative-outcome variants. Returns 'coefficients' (non-fixed-effect terms with their role),
    'targets' and 'diagnostics' (fit diagnostics and trials per participant), in configuration order.
    """
    spec = settings["benchmark"]
    participant = settings["participant"]
    level = float(settings["confidence_level"])
    table = _strip_participant(table, participant)
    complete = _is_true(table[spec["complete_column"]])
    samples = {name: table.loc[complete & (table[spec["group_column"]].eq(group) if group is not None else True)].copy()
               for name, group in spec["samples"].items()}
    controls = set(spec["controls"])
    coefficient_rows, target_rows, diagnostic_rows = [], [], []
    for model in spec["models"]:
        sample = samples[model["sample"]]
        fit = regression.statsmodels_cr1(model["formula"], sample, participant, level)
        terms = fit["terms"]
        missing = [term for term in model["targets"] if term not in terms]
        if missing or fit["rank"] != fit["columns"] or fit["rows"] != len(sample):
            raise RuntimeError(f"{model['id']}: invalid fit (missing targets {missing}, rank {fit['rank']}/{fit['columns']}).")
        for index, term in enumerate(terms):
            if term == "Intercept" or term.startswith(f"C({participant})[T."):
                continue
            role = model["targets"].get(term, "control" if term in controls else "model_predictor")
            row = {"model_id": model["id"], "model_role": model["role"], "sample": model["sample"], "outcome": model["outcome"],
                   "term": term, "term_role": role, "is_target": term in model["targets"],
                   "estimate": float(fit["beta"][index]), "cr1_se": float(fit["se"][index]), "t": float(fit["t"][index]),
                   "df": int(fit["df"]), "p": float(fit["p"][index]),
                   "ci_lower": float(fit["ci_lo"][index]), "ci_upper": float(fit["ci_hi"][index]),
                   "rows": fit["rows"], "clusters": fit["clusters"]}
            coefficient_rows.append(row)
            if row["is_target"]:
                target_rows.append(dict(row))
        per_participant = pd.Series(fit["cluster_labels"]).value_counts()
        diagnostic_rows.append({
            "model_id": model["id"], "model_role": model["role"], "sample": model["sample"], "outcome": model["outcome"],
            "formula": model["formula"], "rows": fit["rows"], "clusters": fit["clusters"], "design_columns": fit["columns"],
            "rank": fit["rank"], "residual_df": fit["rows"] - fit["rank"], "df": int(fit["df"]), "condition_number": fit["condition_number"],
            "r_squared": fit["r_squared"], "adjusted_r_squared": fit["adjusted_r_squared"], "residual_rmse": fit["residual_rmse"],
            "minimum_cluster_rows": int(per_participant.min()), "median_cluster_rows": float(per_participant.median()),
            "maximum_cluster_rows": int(per_participant.max()), "target_terms": json.dumps(list(model["targets"])),
        })
    return {"coefficients": pd.DataFrame(coefficient_rows), "targets": pd.DataFrame(target_rows), "diagnostics": pd.DataFrame(diagnostic_rows)}


def context_samples(table: pd.DataFrame, settings: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """Participants with both scores, their BDI-II groups and the symptom scales of the context models.

    Groups: CTL (BDI <= ``control_max``, 7) and DEP (BDI >= ``elevated_min``, 13). Returns
    'participants' (sorted, with group); 'scales' (DEP participants: ``stai_dep_z`` and ``bdi_dep_z``
    standardized within DEP, and ``stai_resid_BDI_dep_z``, STAI residualized on BDI within DEP and
    restandardized); 'all' (trials of all grouped participants with ``dep_group`` and
    ``stai_per10_centered``, STAI centred on the mean over participants, per ``stai_unit`` points); and
    'DEP' (DEP trials with the within-group scales).
    """
    spec = settings["context"]
    participant, bdi, stai = settings["participant"], spec["bdi"], spec["stai"]
    table = _strip_participant(table, participant)
    complete = table.loc[table[bdi].notna() & table[stai].notna()].copy()
    complete["symptom_group"] = np.select([complete[bdi].le(spec["groups"]["control_max"]), complete[bdi].ge(spec["groups"]["elevated_min"])],
                                          ["CTL", "DEP"], default="UNASSIGNED")
    participants = complete[[participant, bdi, stai, "symptom_group"]].drop_duplicates().sort_values(participant).reset_index(drop=True)
    if participants[participant].duplicated().any():
        raise RuntimeError("Participant symptom values are not constant across trials.")
    counts = participants["symptom_group"].value_counts().to_dict()
    if counts != dict(spec["expected_counts"]):
        raise RuntimeError(f"Unexpected group counts: {counts}")

    trials = complete.drop(columns=["symptom_group"]).merge(participants[[participant, "symptom_group"]], on=participant, how="left",
                                                           validate="many_to_one")
    trials["dep_group"] = trials["symptom_group"].eq("DEP").astype(float)
    trials["stai_per10_centered"] = (trials[stai] - float(participants[stai].mean())) / float(spec["stai_unit"])

    dep = trials.loc[trials["symptom_group"].eq("DEP")].copy()
    scales = dep[[participant, stai, bdi]].drop_duplicates().sort_values(participant).reset_index(drop=True)
    scales["stai_dep_z"] = sample_zscore(scales[stai])
    scales["bdi_dep_z"] = sample_zscore(scales[bdi])
    design = np.column_stack([np.ones(len(scales)), scales["bdi_dep_z"].to_numpy(float)])
    coefficients = np.linalg.lstsq(design, scales["stai_dep_z"].to_numpy(float), rcond=None)[0]
    scales["stai_resid_BDI_dep_z"] = sample_zscore(pd.Series(scales["stai_dep_z"].to_numpy(float) - design @ coefficients)).to_numpy()
    dep = dep.merge(scales[[participant, "stai_dep_z", "bdi_dep_z", "stai_resid_BDI_dep_z"]], on=participant, how="left", validate="many_to_one")
    return {"participants": participants, "scales": scales, "all": trials, "DEP": dep}


def group_descriptives(participants: pd.DataFrame, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Participants and BDI-II / STAI mean, SD (ddof 1), minimum and maximum per symptom group."""
    spec = settings["context"]
    bdi, stai = spec["bdi"], spec["stai"]
    return participants.groupby("symptom_group", as_index=False).agg(
        n_participants=(settings["participant"], "nunique"), bdi_mean=(bdi, "mean"), bdi_sd=(bdi, "std"), bdi_min=(bdi, "min"),
        bdi_max=(bdi, "max"), stai_mean=(stai, "mean"), stai_sd=(stai, "std"), stai_min=(stai, "min"), stai_max=(stai, "max"))


def context_formula(model: Mapping[str, Any], moderated_terms: list[str]) -> str:
    """Formula of a context model: outcome ~ terms + each moderated term x each moderator (moderator-major)."""
    interactions = [f"{term}:{moderator}" for moderator in model.get("moderators", []) for term in moderated_terms]
    return " + ".join([f"{model['outcome']} ~ {model['terms']}", *interactions])


def reported_terms(model: Mapping[str, Any], moderated_terms: list[str]) -> list[str]:
    """Coefficients reported for a context model: its ``report`` list, else every moderated term x moderator."""
    if "report" in model:
        return list(model["report"])
    return [f"{term}:{moderator}" for moderator in model["moderators"] for term in moderated_terms]


def _term_row(name: str, outcome: str, fit: dict[str, Any], terms: list[str], term: str) -> dict[str, Any]:
    if term not in terms:
        raise RuntimeError(f"Missing term {term}")
    i = terms.index(term)
    return {"model": name, "outcome": outcome, "term": term, "estimate": float(fit["beta"][i]), "cr1_se": float(fit["se"][i]),
            "t": float(fit["t"][i]), "df": int(fit["df"]), "p": float(fit["p"][i]),
            "ci_lower": float(fit["ci_lo"][i]), "ci_upper": float(fit["ci_hi"][i]), "rows": int(fit["rows"]), "clusters": int(fit["clusters"])}


def context_models(table: pd.DataFrame, settings: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """BDI-group difference in the valence-by-STAI slope and joint STAI/BDI moderation within DEP.

    Least squares with participant-clustered CR1 errors. Tables: 'correlation' (within-DEP STAI-BDI
    Pearson r, p and VIF = 1 / (1 - r^2)); 'models' (every moderated term, Holm within
    ``holm_model``); 'slopes' (group difference and each group's STAI slope as linear combinations);
    'wild_bootstrap' (restricted wild-cluster bootstrap-t of selected terms); 'statsmodels' (selected
    terms refitted by statsmodels); 'leave_one_out' and its summary (leave-one-participant-out refits);
    plus 'participants', 'descriptives' and 'scales'.
    """
    spec = settings["context"]
    participant = settings["participant"]
    level = float(settings["confidence_level"])
    samples = context_samples(table, settings)
    scales = samples["scales"]
    correlation = sps.pearsonr(scales["stai_dep_z"], scales["bdi_dep_z"])
    r = float(np.corrcoef(scales["stai_dep_z"], scales["bdi_dep_z"])[0, 1])
    correlation_table = pd.DataFrame([{"n_participants": int(scales[participant].nunique()), "pearson_r": float(correlation.statistic),
                                       "p": float(correlation.pvalue), "pearson_r_corrcoef": r, "vif": float(1.0 / (1.0 - r ** 2))}])

    fits, rows = {}, []
    for name, model in spec["models"].items():
        formula = context_formula(model, list(spec["moderated_terms"]))
        sample = samples[model["sample"]]
        y, x, terms = regression.formula_design(formula, sample)
        fit = regression.least_squares_cr1(y, x, sample[participant], level)
        fits[name] = (formula, y, x, terms, fit)
        for term in reported_terms(model, list(spec["moderated_terms"])):
            row = _term_row(name, model["outcome"], fit, terms, term)
            row.update({"design_columns": int(fit["columns"]), "condition_number": fit["condition_number"], "r_squared": fit["r_squared"]})
            rows.append(row)
    models = pd.DataFrame(rows)
    models["holm_p"] = np.nan
    mask = models["model"].eq(spec["holm_model"])
    models.loc[mask, "holm_p"] = stats.holm_adjust(models.loc[mask, "p"].to_numpy(float))

    _, _, _, terms, fit = fits["group_context"]
    difference, control = spec["group_difference_term"], spec["control_slope_term"]
    slopes = []
    for label, weights in [("group_difference", {difference: 1.0}), ("control_slope", {control: 1.0}),
                           ("elevated_slope", {control: 1.0, difference: 1.0})]:
        combination = regression.linear_combination(fit, terms, weights, level)
        slopes.append({"quantity": label, **{k: combination[k] for k in ("estimate", "se", "t", "df", "p", "ci_lo", "ci_hi")}})
    slopes = pd.DataFrame(slopes).rename(columns={"se": "cr1_se", "ci_lo": "ci_lower", "ci_hi": "ci_upper"})

    wild_spec = spec["wild_bootstrap"]
    refits: dict[str, dict[str, Any]] = {}

    def statsmodels_fit(name: str) -> dict[str, Any]:
        if name not in refits:
            refits[name] = regression.statsmodels_cr1(fits[name][0], samples[spec["models"][name]["sample"]], participant, level)
        return refits[name]

    wild_rows = []
    for run in wild_spec["runs"]:
        for name, term, seed in run["targets"]:
            formula, y, x, terms, fit = fits[name]
            if run["fit"] == "statsmodels":
                fit = statsmodels_fit(name)
                y, x, terms = fit["y"], fit["x"], fit["terms"]
            result = regression.restricted_wild_cluster_t(y, x, fit, terms.index(term), int(seed), int(wild_spec["replicates"]),
                                                          int(wild_spec["batch"]), run["weights"])
            wild_rows.append({"run": run["name"], "model": name, "term": term, "seed": int(seed), "weights": run["weights"],
                              "replicates": int(wild_spec["replicates"]), **result})

    refit_rows = []
    for name, term in spec["statsmodels_targets"]:
        fit = statsmodels_fit(name)
        refit_rows.append(_term_row(name, spec["models"][name]["outcome"], fit, fit["terms"], term))

    loo = []
    for name, term in spec["leave_one_out_targets"]:
        part = regression.leave_one_cluster_out(fits[name][0], samples[spec["models"][name]["sample"]], participant, term)
        loo.append(part.assign(model=name, term=term)[["model", "term", "left_out", "estimate"]])
    loo = pd.concat(loo, ignore_index=True)
    summary = loo.groupby(["model", "term"], as_index=False, sort=False).agg(
        n_refits=("estimate", "size"), min_estimate=("estimate", "min"), max_estimate=("estimate", "max"),
        mean_estimate=("estimate", "mean"), sd_estimate=("estimate", "std"),
        n_positive=("estimate", lambda v: int((v > 0).sum())), n_negative=("estimate", lambda v: int((v < 0).sum())))
    return {"participants": samples["participants"], "descriptives": group_descriptives(samples["participants"], settings),
            "scales": scales, "correlation": correlation_table, "models": models, "slopes": slopes,
            "wild_bootstrap": pd.DataFrame(wild_rows), "statsmodels": pd.DataFrame(refit_rows),
            "leave_one_out": loo, "leave_one_out_summary": summary}
