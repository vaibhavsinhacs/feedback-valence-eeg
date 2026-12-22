"""Recovery of Q-learning parameters across generating and refitting methods (bounded ML, MAP, hierarchical).

Each unit's fitted parameters under one method generate choices on the unit's own offered pairs; every
simulated dataset is refitted with all three methods, the hierarchical method re-estimating its population
prior on the simulated group. Units are the elevated-BDI participants of ds003474 and the Study 1 and
Study 2 sessions of ds004532, each cohort its own group.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps
from scipy.special import logit
from scipy.stats import rankdata

from fbeeg import hierarchical_fit as hf, qlearning
from fbeeg.behavior_fit import participant_sequences
from fbeeg.choice_fit import fit_choices, parameter_names, procedure_settings
from fbeeg.external_behavior import choice_sequence, unit_number

MODELS = ("one_rate", "separate_rate")
EXT_MODEL = {"one_rate": "one_rate", "separate_rate": "dual_rate"}
GENERATORS = {"bounded_ml": 1, "map": 2, "hierarchical": 3}
METHODS = {"bounded_ml": 1, "map": 2}
GROUP_CODES = {"ds003474_elevated": 1, "primary_study1_untreated": 2, "confirmation_study2_placebo": 3}
CELL = ["group", "model", "generator", "method"]
METHOD = ["group", "model", "method"]


def ds003474(trials: pd.DataFrame, fits: dict[str, pd.DataFrame]):
    """One unit per participant, with its bounded-ML and MAP fits in unit order."""
    units = [{"ids": {"participant_id": u["participant_id"], "participant_number": u["participant_number"]}, "number": u["participant_number"],
              "sequence": u["sequence"]} for u in participant_sequences(trials)]
    order = [u["ids"]["participant_id"] for u in units]
    other = {}
    for method in ("bounded_ml", "map"):
        f = fits[method]
        for model in MODELS:
            rows = f.loc[f["model"].eq(model)].set_index("participant_id").loc[order]
            other[(method, "all", model)] = rows.reset_index()
    return {"all": units}, other, ["participant_id"]


def ds004532(training: pd.DataFrame, fits: dict[str, pd.DataFrame], symbols):
    """One unit per session, grouped by cohort (analysis_role), with its bounded-ML and MAP fits in unit order."""
    trials = training.loc[training["model_included"].astype(str).str.lower().eq("true")].copy()
    trials["outcome"] = pd.to_numeric(trials["outcome"], errors="raise")
    groups: dict[str, list] = {}
    for (pid, sid), session in trials.groupby(["participant_id", "session_id"], sort=True):
        session = session.sort_values("training_trial_index").reset_index(drop=True)
        role = str(session["analysis_role"].iloc[0])
        groups.setdefault(role, []).append({"ids": {"analysis_role": role, "participant_id": str(pid), "session_id": str(sid)},
                                            "number": unit_number(pid, sid), "sequence": choice_sequence(session, symbols)})
    other = {}
    for method in ("bounded_ml", "map"):
        f = fits[method]
        f["participant_id"], f["session_id"] = f["participant_id"].astype(str), f["session_id"].astype(str)
        for role, units in groups.items():
            keys = pd.DataFrame([u["ids"] for u in units])[["participant_id", "session_id"]]
            for model in MODELS:
                rows = keys.merge(f.loc[f["model"].eq(EXT_MODEL[model])], on=["participant_id", "session_id"], how="left", validate="one_to_one")
                if rows["beta"].isna().any():
                    raise RuntimeError(f"missing {method} fits for {role} {model}")
                other[(method, role, model)] = rows
    return groups, other, ["participant_id", "session_id"]


def fit_generators(groups, other, choice_fit, seed: int, workers: int) -> dict[str, pd.DataFrame]:
    """Hierarchical fits of both models, one prior per group, initialised from the bounded-ML fits."""
    initial = {(g, m): other[("bounded_ml", g, m)][parameter_names(m)].to_numpy(float) for g in groups for m in MODELS}
    return hf.fit_groups(groups, initial, choice_fit, seed, workers=workers)


def phi_matrix(frame: pd.DataFrame, model: str) -> np.ndarray:
    return np.array([hf.to_phi(v) for v in frame[parameter_names(model)].to_numpy(float)])


def comparison(dataset: str, result: dict, other: dict, keys: list[str]) -> list[dict]:
    """Per group, model and method: mean log-likelihood, boundary counts, prior moments and agreement with the hierarchical fits."""
    rows = []
    fits, population = result["fits"], result["population"]
    for (group, model), h in fits.groupby(["prior_group", "model"], sort=False):
        names = parameter_names(model)
        pop = population.loc[population["prior_group"].eq(group) & population["model"].eq(model)].set_index("parameter")
        h_phi = phi_matrix(h, model)
        base = {"dataset": dataset, "prior_group": group, "model": model, "n_units": len(h)}
        rows.append({**base, "method": "hierarchical", "mean_log_likelihood": h["log_likelihood"].mean(), "sum_log_likelihood": h["log_likelihood"].sum(),
                     "n_boundary": int(h["any_practical_boundary"].sum()), "n_single_start": int(h["single_start_optimum"].sum()),
                     "n_hessian_not_pd": int((~h["hessian_positive_definite"].astype(bool)).sum()), "n_at_phi_guard": int(h["at_phi_guard"].astype(bool).sum()),
                     "em_iterations": int(pop["iterations"].iloc[0]), "em_converged": bool(pop["converged"].iloc[0]),
                     "log_marginal_likelihood": float(pop["log_marginal_likelihood"].iloc[0]),
                     **{f"mu_{n}": float(pop.loc[n, "mu"]) for n in names}, **{f"sigma_{n}": float(pop.loc[n, "sigma"]) for n in names},
                     **{f"shrinkage_ratio_{n}": float(np.var(h_phi[:, j]) / pop.loc[n, "sigma"] ** 2) for j, n in enumerate(names)}})
        for method in ("bounded_ml", "map"):
            o = other[(method, group, model)]
            if list(o[keys].astype(str).itertuples(index=False)) != list(h[keys].astype(str).itertuples(index=False)):
                raise RuntimeError("unit order differs")
            o_phi = phi_matrix(o, model)
            row = {**base, "method": method, "mean_log_likelihood": o["log_likelihood"].mean(), "sum_log_likelihood": o["log_likelihood"].sum(),
                   "n_boundary": int(o["any_practical_boundary"].astype(str).str.lower().eq("true").sum()),
                   "n_single_start": int(o["single_start_optimum"].astype(str).str.lower().eq("true").sum())}
            for j, n in enumerate(names):
                row[f"pearson_phi_vs_hierarchical_{n}"] = float(np.corrcoef(o_phi[:, j], h_phi[:, j])[0, 1])
                row[f"spearman_vs_hierarchical_{n}"] = float(sps.spearmanr(o_phi[:, j], h_phi[:, j]).statistic)
                row[f"var_phi_{n}"] = float(np.var(o_phi[:, j]))
            rows.append(row)
    return rows


def offered_pairs(sequence) -> np.ndarray:
    return np.column_stack([sequence.chosen, sequence.unchosen]).astype(int)


def build_groups(primary, external, keep: set, generators: Path) -> tuple[dict, dict]:
    """group -> units (with offered pairs) and (group, generator, model) -> truth array (units x parameters)."""
    groups, truths = {}, {}
    hier = {d: pd.read_csv(generators / f"{d}_fits.csv") for d in ("ds003474", "ds004532")}
    g3, other3, _ = primary
    idx = [i for i, u in enumerate(g3["all"]) if u["ids"]["participant_id"] in keep]
    groups["ds003474_elevated"] = [g3["all"][i] for i in idx]
    g4, other4, _ = external
    groups.update(g4)
    for model in MODELS:
        names = parameter_names(model)
        for method in ("bounded_ml", "map"):
            truths[("ds003474_elevated", method, model)] = other3[(method, "all", model)][names].to_numpy(float)[idx]
            for role in g4:
                truths[(role, method, model)] = other4[(method, role, model)][names].to_numpy(float)
        h = hier["ds003474"].loc[hier["ds003474"]["model"].eq(model)].set_index("participant_id")
        truths[("ds003474_elevated", "hierarchical", model)] = h.loc[[u["ids"]["participant_id"] for u in groups["ds003474_elevated"]], names].to_numpy(float)
        h = hier["ds004532"].loc[hier["ds004532"]["model"].eq(model)]
        h = h.assign(key=h["participant_id"].astype(str) + "|" + h["session_id"].astype(str)).set_index("key")
        for role in g4:
            truths[(role, "hierarchical", model)] = h.loc[[f"{u['ids']['participant_id']}|{u['ids']['session_id']}" for u in g4[role]], names].to_numpy(float)
    return groups, truths


def job(task: dict) -> str:
    """Simulate one dataset of a (group, generator, model) cell and refit it with all three methods.

    Choices: seed SeedSequence([seed, unit number, k, generator code, model code]); bounded ML and MAP starts:
    SeedSequence([..., method code]); hierarchical: SeedSequence([seed, k, generator code, group code]).
    """
    group, gen, model, k, units, truth = task["group"], task["generator"], task["model"], task["k"], task["units"], task["truth"]
    choice, SEED, REWARD = task["choice_fit"], task["seed"], task["reward"]
    SIM_SETTINGS = {"initial_value": choice["initial_value"], "probability_epsilon": choice["probability_epsilon"]}
    path = task["parts"] / f"{group}__{gen}__{model}__{k:02d}.csv"
    if path.exists():
        return path.name
    names = parameter_names(model)
    code = int(choice["model_codes"][model])
    sims = []
    for u, t in zip(units, truth):
        params = qlearning.QLearningParameters(t[0], t[0], t[1]) if model == "one_rate" else qlearning.QLearningParameters(*t)
        seed = int(np.random.SeedSequence([SEED, int(u["number"]), k, GENERATORS[gen], code]).generate_state(1)[0])
        sims.append({"ids": u["ids"], "number": u["number"], "sequence": qlearning.simulate_choices(offered_pairs(u["sequence"]), REWARD, params, seed, SIM_SETTINGS)})
    rows, ml = [], []
    for method, mcode in METHODS.items():
        settings = procedure_settings(choice, method)
        for s, t in zip(sims, truth):
            fit = fit_choices(s["sequence"], model, settings, seed=np.random.SeedSequence([SEED, int(s["number"]), k, GENERATORS[gen], code, mcode]))
            est = np.array([fit["parameters"][n] for n in names])
            if method == "bounded_ml":
                ml.append(est)
            rows.append({"unit_number": s["number"], "method": method, **{f"true_{n}": v for n, v in zip(names, t)}, **dict(zip(names, est)),
                         "any_practical_boundary": fit["any_practical_boundary"], "single_start_optimum": fit["single_start_optimum"]})
    settings = procedure_settings(choice, "hierarchical")
    hseed = int(np.random.SeedSequence([SEED, k, GENERATORS[gen], GROUP_CODES[group]]).generate_state(1)[0])
    res = hf.fit_group(sims, model, settings, hseed, code, np.array(ml))
    pop = res["population"].set_index("parameter")
    for s, t, r in zip(sims, truth, res["fits"].itertuples(index=False)):
        rows.append({"unit_number": s["number"], "method": "hierarchical", **{f"true_{n}": v for n, v in zip(names, t)},
                     **{n: getattr(r, n) for n in names}, "any_practical_boundary": r.any_practical_boundary, "single_start_optimum": r.single_start_optimum,
                     "em_iterations": int(pop["iterations"].iloc[0]), "em_converged": bool(pop["converged"].iloc[0]),
                     **{f"prior_sigma_{n}": float(pop.loc[n, "sigma"]) for n in names}, **{f"prior_mu_{n}": float(pop.loc[n, "mu"]) for n in names}})
    frame = pd.DataFrame(rows)
    frame.insert(0, "k", k)
    frame.insert(0, "model", model)
    frame.insert(0, "generator", gen)
    frame.insert(0, "group", group)
    frame.to_csv(path, index=False)
    return path.name


def tasks(groups, truths, n_data, common: dict, only=None):
    """One task per (group, model, generator, k); ``common`` adds parts, choice_fit, seed and reward."""
    out = []
    for group in ("confirmation_study2_placebo", "ds003474_elevated", "primary_study1_untreated"):
        for model in MODELS:
            for gen in GENERATORS:
                for k in range(n_data):
                    out.append({"group": group, "generator": gen, "model": model, "k": k, "units": groups[group], "truth": truths[(group, gen, model)], **common})
    return [t for t in out if only is None or only(t)]


def read_parts(parts: Path, thresholds) -> pd.DataFrame:
    """All refits in file-name order, with learning-rate bound and near-deterministic choice flags."""
    frames = []
    for path in sorted(parts.glob("*.csv")):
        frame = pd.read_csv(path, float_precision="round_trip")
        names = parameter_names(frame["model"].iloc[0])
        fitted = frame[names].to_numpy(float)
        rates = fitted[:, :-1]
        bound = ((rates <= thresholds["alpha_low"]) | (rates >= thresholds["alpha_high"])).any(axis=1)
        high_beta = fitted[:, -1] >= thresholds["beta_high"]
        frame["learning_rate_at_bound"] = bound
        frame["near_deterministic_choice"] = high_beta
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def correlation(x, y):
    """Pearson across the last array dimension, leaving undefined correlations as NaN."""
    x = x - x.mean(axis=-1, keepdims=True)
    y = y - y.mean(axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (x * y).sum(axis=-1) / np.sqrt((x * x).sum(axis=-1) * (y * y).sum(axis=-1))


def metrics(x, y):
    """Linear and midrank correlation, RMSE and signed median error for paired estimates."""
    difference = y - x
    return {
        "pearson": correlation(x, y),
        "spearman": correlation(rankdata(x, axis=-1), rankdata(y, axis=-1)),
        "rmse": np.sqrt(np.mean(difference ** 2, axis=-1)),
        "median_error": np.median(difference, axis=-1),
    }


def coordinates(frame, names, prefix=""):
    return [np.log(frame[prefix + name].to_numpy(float)) if name == "beta"
            else logit(frame[prefix + name].to_numpy(float)) for name in names]


def aggregate(data, n_datasets, seed, boot_draws):
    """Recovery, fitted prior spread, shrinkage and trade-offs per cell; Monte Carlo SEs by bootstrap over whole simulated datasets."""
    rng = np.random.default_rng(seed)
    BOOT_DRAWS = boot_draws
    rows, population, tradeoffs, flags = [], [], [], []
    recovery_draws = {}
    for key, cell in data.groupby(CELL, sort=False):
        labels = dict(zip(CELL, key, strict=True))
        alpha_paths = []
        names = parameter_names(labels["model"])
        cell = cell.sort_values("k", kind="stable")
        units = cell["unit_number"].nunique()
        k = cell["k"].unique()
        assert len(k) == n_datasets and len(cell) == units * n_datasets, key
        ids = cell["unit_number"].to_numpy().reshape(n_datasets, units)
        assert np.all(ids == ids[0]), key
        take = rng.choice(len(k), size=(BOOT_DRAWS, len(k)))
        hierarchy = labels["method"] == "hierarchical"
        by_dataset = cell.groupby("k", sort=True)
        em_count = int(by_dataset["em_converged"].first().eq(True).sum()) if hierarchy else None
        flags.append({**labels, "n": len(cell), "n_datasets": n_datasets, "units_per_dataset": units,
                      **{f"{name}_refits": int(cell[name].sum()) for name in
                         ("any_practical_boundary", "learning_rate_at_bound", "near_deterministic_choice", "single_start_optimum")},
                      "em_converged_datasets": em_count,
                      "em_nonconverged_datasets": n_datasets - em_count if hierarchy else None,
                      "em_iterations_median": by_dataset["em_iterations"].first().median() if hierarchy else None,
                      "em_iterations_max": by_dataset["em_iterations"].first().max() if hierarchy else None})
        truth_phi = coordinates(cell, names, prefix="true_")
        fitted_phi = coordinates(cell, names)
        for pos, name in enumerate(names):
            label = "log_beta" if name == "beta" else name
            x = np.log(cell["true_beta"].to_numpy(float)) if name == "beta" else cell[f"true_{name}"].to_numpy(float)
            y = fitted_phi[pos] if name == "beta" else cell[name].to_numpy(float)
            bootstrap_x = x.reshape(n_datasets, units)[take].reshape(BOOT_DRAWS, -1)
            bootstrap_y = y.reshape(n_datasets, units)[take].reshape(BOOT_DRAWS, -1)
            bootstrap = metrics(bootstrap_x, bootstrap_y)
            assert all(np.isfinite(values).all() for values in bootstrap.values()), (key, name)
            across_key = (labels["group"], labels["model"], labels["method"], label)
            recovery_draws.setdefault(across_key, []).append(bootstrap)
            rows.append({
                **labels, "parameter": label, "n": len(cell), "n_datasets": n_datasets, "bootstrap_replicates": BOOT_DRAWS,
                **metrics(x, y),
                **{f"{stat}_mc_se": float(value.std(ddof=1)) for stat, value in bootstrap.items()},
                "boundary_refits": int(cell["any_practical_boundary"].sum()),
                "single_start_refits": int(cell["single_start_optimum"].sum()),
            })
            if hierarchy:
                truth_sd = truth_phi[pos][:units].std(ddof=0)
                sigma = by_dataset["prior_sigma_" + name].first().to_numpy(float)
                ratio = fitted_phi[pos].reshape(n_datasets, units).var(axis=1, ddof=0) / sigma**2
                population.append({
                    "group": labels["group"], "model": labels["model"], "generator": labels["generator"], "parameter": label,
                    "generating_sd_phi": truth_sd, "fitted_sigma_mean": sigma.mean(),
                    "fitted_sigma_mc_se": sigma.std(ddof=1) / np.sqrt(n_datasets),
                    "ratio_mean": sigma.mean() / truth_sd,
                    "ratio_mc_se": sigma.std(ddof=1) / (truth_sd * np.sqrt(n_datasets)),
                    "mode_variance_to_prior_variance_mean": ratio.mean(),
                    "mode_variance_to_prior_variance_mc_se": ratio.std(ddof=1) / np.sqrt(n_datasets),
                    "em_converged": em_count, "n_datasets": n_datasets,
                })
            if name != "beta":
                per_dataset = correlation(fitted_phi[pos].reshape(n_datasets, units), fitted_phi[-1].reshape(n_datasets, units))
                truth_r = correlation(truth_phi[pos][:units], truth_phi[-1][:units])
                alpha_paths.append({"parameter": label, "refit": per_dataset, "truth": truth_r})
        mean_r = np.mean([path["refit"] for path in alpha_paths], axis=0)
        for path in alpha_paths:
            tradeoffs.append({
                **labels, "learning_rate": path["parameter"], "n_datasets": n_datasets,
                "mean_r_logit_alpha_log_beta_refit": path["refit"].mean(),
                "r_logit_alpha_log_beta_truth": path["truth"],
                "refit_r_mc_se": path["refit"].std(ddof=1) / np.sqrt(n_datasets),
            })
        tradeoffs.append({
            **labels, "learning_rate": "average", "n_datasets": n_datasets,
            "mean_r_logit_alpha_log_beta_refit": mean_r.mean(),
            "r_logit_alpha_log_beta_truth": np.mean([path["truth"] for path in alpha_paths]),
            "refit_r_mc_se": mean_r.std(ddof=1) / np.sqrt(n_datasets),
        })
    return (*[pd.DataFrame(table) for table in (rows, population, tradeoffs, flags)], recovery_draws)


def robustness(recovery_table, counts, recovery_draws, empirical):
    """Mean and worst case over the three generators per cohort, model, method and parameter, with the empirical fit likelihoods."""
    rows = []
    for key, frame in recovery_table.groupby([*METHOD, "parameter"], sort=True):
        frame = frame.sort_values("generator")
        assert frame["generator"].nunique() == len(GENERATORS), key
        row = dict(zip([*METHOD, "parameter"], key, strict=True))
        for statistic in ("pearson", "spearman", "rmse"):
            worst = np.max if statistic == "rmse" else np.min
            idx = frame[statistic].idxmax() if statistic == "rmse" else frame[statistic].idxmin()
            draws = np.stack([item[statistic] for item in recovery_draws[key]])
            row.update({f"{statistic}_mean": frame[statistic].mean(), f"{statistic}_worst": frame.at[idx, statistic],
                        f"{statistic}_worst_generator": frame.at[idx, "generator"],
                        f"{statistic}_worst_cell_mc_se": frame.at[idx, f"{statistic}_mc_se"],
                        f"{statistic}_mean_mc_se": draws.mean(axis=0).std(ddof=1),
                        f"{statistic}_worst_mc_se": worst(draws, axis=0).std(ddof=1)})
        rows.append(row)
    t1 = empirical.copy()
    t1["group"] = t1["prior_group"].replace({"all": "ds003474_elevated"})
    t1 = t1[[*METHOD, "n_units", "mean_log_likelihood"]].rename(columns={"n_units": "empirical_likelihood_n"})
    bounded = t1.loc[t1.method.eq("bounded_ml"), ["group", "model", "mean_log_likelihood"]]
    t1 = t1.merge(bounded, on=["group", "model"], validate="many_to_one", suffixes=("", "_bounded"))
    t1["delta_mean_log_likelihood_vs_bounded_ml"] = t1["mean_log_likelihood"] - t1["mean_log_likelihood_bounded"]
    by_method = counts.groupby(METHOD, as_index=False)[[
        "n", "any_practical_boundary_refits", "learning_rate_at_bound_refits",
        "near_deterministic_choice_refits", "single_start_optimum_refits",
    ]].sum()
    return pd.DataFrame(rows).merge(by_method, on=METHOD, validate="many_to_one").merge(
        t1.drop(columns="mean_log_likelihood_bounded"), on=METHOD, validate="many_to_one"
    )
