"""Parameter and latent-variable recovery of the separate-rate Q-learning model.

Choices are simulated from each participant's fitted parameters on their own offered pairs, then refitted.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy import stats

from fbeeg import qlearning
from fbeeg.behavior_fit import fit_q_learning, participant_sequences
from fbeeg.qlearning import QLearningParameters


def participant_seeds(participant_number: int, base_seed: int) -> tuple[int, int]:
    """(simulation seed, fit seed) = (base + 10 n + 1, base + 10 n + 2)."""
    return base_seed + participant_number * 10 + 1, base_seed + participant_number * 10 + 2


def symptom_groups(participants: pd.DataFrame, score_column: str, control_max: float, elevated_min: float) -> pd.DataFrame:
    """Group per participant: 'CTL' (score <= control_max), 'DEP' (>= elevated_min), 'UNASSIGNED', 'MISSING_BDI'."""
    frame = participants[["participant_id", score_column]].copy()
    frame["participant_id"] = frame["participant_id"].astype("string").str.strip()
    frame = frame.drop_duplicates(subset=["participant_id"])
    score = pd.to_numeric(frame[score_column], errors="coerce")
    frame["group"] = np.select([score.le(control_max), score.ge(elevated_min)], ["CTL", "DEP"], default="UNASSIGNED")
    frame.loc[score.isna(), "group"] = "MISSING_BDI"
    return frame[["participant_id", "group"]]


def safe_correlation(x, y, method: str) -> float:
    """Pearson or Spearman correlation of complete pairs; NaN with fewer than 3 pairs or a constant variable."""
    frame = pd.DataFrame({"x": pd.to_numeric(pd.Series(x), errors="coerce"), "y": pd.to_numeric(pd.Series(y), errors="coerce")}).dropna()
    if len(frame) < 3 or frame["x"].nunique() < 2 or frame["y"].nunique() < 2:
        return np.nan
    if method == "pearson":
        return float(stats.pearsonr(frame["x"], frame["y"]).statistic)
    if method == "spearman":
        return float(stats.spearmanr(frame["x"], frame["y"]).statistic)
    raise ValueError(method)


def residualize_on_reward(values: np.ndarray, reward: np.ndarray) -> np.ndarray:
    """Residuals of ``values`` on [1, reward] (``numpy.linalg.lstsq``, rcond=None)."""
    x = np.asarray(values, dtype=float)
    design = np.column_stack([np.ones(len(reward), dtype=float), np.asarray(reward, dtype=float)])
    return x - design @ np.linalg.lstsq(design, x, rcond=None)[0]


def generating_parameters(fits: pd.DataFrame, model: str, expected: int) -> pd.DataFrame:
    """Rows of ``model`` in the empirical fit table, sorted by participant number and id; checks count and finiteness."""
    frame = fits.copy()
    frame["participant_id"] = frame["participant_id"].astype("string").str.strip()
    frame = frame.loc[frame["model"].eq(model)].copy()
    if len(frame) != expected or frame["participant_id"].duplicated().any():
        raise ValueError(f"Expected {expected} unique {model} fits, found {len(frame)}.")
    if not np.isfinite(frame[["alpha_positive", "alpha_negative", "beta"]].to_numpy(float)).all():
        raise ValueError("Generating parameters must be finite.")
    return frame.sort_values(["participant_number", "participant_id"], kind="stable").reset_index(drop=True)


def _parameters(row: Mapping[str, Any], prefix: str = "") -> QLearningParameters:
    return QLearningParameters(float(row[f"{prefix}alpha_positive"]), float(row[f"{prefix}alpha_negative"]), float(row[f"{prefix}beta"]))


def simulate_and_refit(participant: Mapping[str, Any], generating: Mapping[str, Any], settings: Mapping[str, Any],
                       fit: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Simulate one sequence from the generating parameters (fixed reward probabilities) and refit the model.

    Returns parameter errors, Pearson and Spearman correlations of generating and refitted latent variables
    (signed PE, within-valence PE, chosen value, positive and negative PE, choice probability), fit summaries,
    and multistart diagnostics: lowest final NLL, numbers of finite, successful and near-optimal starts (within
    ``near_optimal_tolerance``) and near-optimal parameter ranges. ``fit``: a refit made elsewhere
    (:func:`procedure_refits`) in the layout of ``behavior_fit.fit_q_learning``; default: ``fit_q_learning``.
    """
    recovery = settings["recovery"]
    model = recovery["model"]
    if participant["participant_id"] != str(generating["participant_id"]):
        raise ValueError(f"Participant mismatch: {participant['participant_id']} vs {generating['participant_id']}.")
    if participant["sequence"].n_trials != int(generating["n_trials"]):
        raise ValueError(f"{participant['participant_id']}: trial count differs from the fit table.")
    true = _parameters(generating)
    simulation_seed, _ = participant_seeds(participant["participant_number"], int(recovery["base_seed"]))
    _, fit_seed = participant_seeds(participant["participant_number"], int(recovery.get("fit_base_seed", recovery["base_seed"])))
    sequence = qlearning.simulate_choices(participant["offered_pairs"], np.asarray(recovery["reward_probabilities"], dtype=float), true, simulation_seed, settings)
    if fit is None:
        fit = fit_q_learning(sequence, model, fit_seed, settings)
    truth = qlearning.trajectory(sequence, true, settings)
    refit = qlearning.trajectory(sequence, fit["parameters"], settings)
    reward = sequence.reward
    positive, negative = reward == 1.0, reward == 0.0
    estimated = fit["parameters"]
    diagnostics = fit["diagnostics"]
    best_nll = float(diagnostics["final_negative_log_likelihood"].min())
    near = diagnostics.loc[diagnostics["final_negative_log_likelihood"].le(best_nll + float(recovery["near_optimal_tolerance"]))]

    def spread(column: str) -> float:
        values = pd.to_numeric(near[column], errors="coerce")
        return float(values.max() - values.min()) if len(near) and values.notna().any() else np.nan

    def both(name: str, a, b) -> dict[str, float]:
        return {f"{name}_pearson": safe_correlation(a, b, "pearson"), f"{name}_spearman": safe_correlation(a, b, "spearman")}

    record = {
        "participant_id": participant["participant_id"],
        "participant_number": participant["participant_number"],
        "n_trials": int(sequence.n_trials),
        "n_positive_feedback": int(positive.sum()),
        "n_negative_feedback": int(negative.sum()),
        "simulation_seed": simulation_seed,
        "fit_seed": fit_seed,
        "true_alpha_positive": true.alpha_positive,
        "estimated_alpha_positive": float(estimated.alpha_positive),
        "alpha_positive_error": float(estimated.alpha_positive) - true.alpha_positive,
        "true_alpha_negative": true.alpha_negative,
        "estimated_alpha_negative": float(estimated.alpha_negative),
        "alpha_negative_error": float(estimated.alpha_negative) - true.alpha_negative,
        "true_beta": true.beta,
        "estimated_beta": float(estimated.beta),
        "log_beta_error": math.log(float(estimated.beta)) - math.log(true.beta),
        "true_alpha_difference": true.alpha_positive - true.alpha_negative,
        "estimated_alpha_difference": float(estimated.alpha_positive) - float(estimated.alpha_negative),
        "alpha_difference_error": (float(estimated.alpha_positive) - float(estimated.alpha_negative)) - (true.alpha_positive - true.alpha_negative),
        "alpha_difference_sign_recovered": bool(np.sign(true.alpha_positive - true.alpha_negative) == np.sign(float(estimated.alpha_positive) - float(estimated.alpha_negative))),
        **both("signed_pe", truth["prediction_error"], refit["prediction_error"]),
        **both("within_valence_signed_pe", residualize_on_reward(truth["prediction_error"], reward), residualize_on_reward(refit["prediction_error"], reward)),
        **both("q_chosen_pre", truth["q_chosen_pre"], refit["q_chosen_pre"]),
        **both("positive_pe", np.maximum(truth["prediction_error"], 0.0)[positive], np.maximum(refit["prediction_error"], 0.0)[positive]),
        **both("negative_pe_absolute", np.abs(np.minimum(truth["prediction_error"], 0.0))[negative], np.abs(np.minimum(refit["prediction_error"], 0.0))[negative]),
        **both("choice_probability", truth["choice_probability"], refit["choice_probability"]),
        "recovered_log_likelihood": float(fit["log_likelihood"]),
        "recovered_aic": float(fit["aic"]),
        "best_start_index": int(fit["best_start"]),
        "best_optimizer_success": bool(fit["converged"]),
        "optimizer_message": str(fit["message"]),
        "generating_any_practical_boundary": bool(generating["any_practical_boundary"]),
        "generating_identifiability_flag": str(generating.get("identifiability_flag", "none")),
        "best_negative_log_likelihood": best_nll,
        "n_finite_starts": int(diagnostics["finite_result"].sum()),
        "n_optimizer_success_starts": int(diagnostics["optimizer_success"].sum()),
        "n_near_optimal_starts": int(len(near)),
        "near_optimal_alpha_positive_spread": spread("final_alpha_positive"),
        "near_optimal_alpha_negative_spread": spread("final_alpha_negative"),
        "near_optimal_beta_spread": spread("final_beta"),
    }
    return record


def refit_trajectory_fidelity(participant: Mapping[str, Any], generating: Mapping[str, Any], refit: Mapping[str, Any], settings: Mapping[str, Any]) -> dict[str, Any]:
    """Fidelity of the refitted PE trajectory on the regenerated simulated sequence.

    Generating PE Z and refitted PE Zhat are evaluated on the same choices; valence X = 1 - reward. Returns
    r = corr(X, Z), g = corr(X, Zhat), f = corr(Z, Zhat), rho = corr(Z_perp, Zhat_perp) (residuals on [1, reward]),
    u = SD(Z_perp)/SD(Z), v = SD(Zhat_perp)/SD(Zhat) (population SDs), identity_error = f - r g - u v rho, and the
    implied joint valence + refitted-PE coefficients for a pure-PE generator, b = rho u / v and a = r - g b.
    Also n_trials, residual PE SDs, mean refit error (Zhat - Z) per valence and the generating boundary flag;
    raises if trial or positive-feedback counts differ from the refit record.
    """
    recovery = settings["recovery"]
    simulation_seed, _ = participant_seeds(participant["participant_number"], int(recovery["base_seed"]))
    true, fitted = _parameters(generating), _parameters(refit, "estimated_")
    sequence = qlearning.simulate_choices(participant["offered_pairs"], np.asarray(recovery["reward_probabilities"], dtype=float), true, simulation_seed, settings)
    reward = sequence.reward
    if len(reward) != int(refit["n_trials"]) or reward.sum() != int(refit["n_positive_feedback"]):
        raise ValueError(f"{participant['participant_id']}: regenerated sequence differs from the refit record.")
    z = qlearning.trajectory(sequence, true, settings)["prediction_error"]
    zhat = qlearning.trajectory(sequence, fitted, settings)["prediction_error"]
    x = 1 - reward
    corr = lambda a, b: float(np.corrcoef(a, b)[0, 1])  # noqa: E731
    z_perp, zhat_perp = residualize_on_reward(z, reward), residualize_on_reward(zhat, reward)
    r, g, f, rho = corr(x, z), corr(x, zhat), corr(z, zhat), corr(z_perp, zhat_perp)
    u, v = np.std(z_perp) / np.std(z), np.std(zhat_perp) / np.std(zhat)
    pe_mapping = rho * u / v
    error = zhat - z
    return {
        "participant_id": participant["participant_id"],
        "n_trials": len(reward),
        "r": r, "g": g, "f": f, "rho": rho,
        "g_minus_fr": g - f * r, "g_minus_r": g - r, "identity_error": f - r * g - u * v * rho,
        "true_residual_sd": np.std(z_perp), "fitted_residual_sd": np.std(zhat_perp),
        "true_residual_fraction": u, "fitted_residual_fraction": v,
        "conditional_PE_mapping": pe_mapping, "conditional_valence_mapping": r - g * pe_mapping,
        "error_mean_negative": error[reward == 0].mean(), "error_mean_positive": error[reward == 1].mean(),
        "boundary": bool(refit["generating_any_practical_boundary"]),
        "_trajectories": {"valence": x, "true_pe": z, "refit_pe": zhat},
    }


def simulated_sequence(participant: Mapping[str, Any], generating: Mapping[str, Any], settings: Mapping[str, Any]):
    """The choice sequence simulated from the generating parameters (the same draw as :func:`simulate_and_refit`)."""
    recovery = settings["recovery"]
    simulation_seed, _ = participant_seeds(participant["participant_number"], int(recovery["base_seed"]))
    return qlearning.simulate_choices(participant["offered_pairs"], np.asarray(recovery["reward_probabilities"], dtype=float), _parameters(generating),
                                      simulation_seed, settings)


def procedure_refits(sequences: list, generating: pd.DataFrame, settings: Mapping[str, Any], procedure: Mapping[str, Any]) -> dict[str, dict]:
    """Refit every simulated sequence with a ``choice_fit`` procedure (separate-rate model).

    bounded_ml / map: ``choice_fit.fit_choices`` per participant, random starts from SeedSequence([fit seed]).
    hierarchical: initial fits with ``procedure['initial_settings']`` as above, then ``hierarchical_fit.fit_group``
    over all simulated participants (population prior re-estimated on the simulated data; seed = fit seed base).
    Returns participant id -> fit in the layout of ``behavior_fit.fit_q_learning`` (a hierarchical fit has one
    diagnostics row, its mode).
    """
    from fbeeg import choice_fit, hierarchical_fit

    recovery = settings["recovery"]
    fit_base = int(recovery.get("fit_base_seed", recovery["base_seed"]))
    model = "separate_rate"
    names = choice_fit.parameter_names(model)

    def simulated(p):
        return simulated_sequence(p, generating.loc[p["participant_id"]], settings)

    def single(p, sequence, proc):
        _, fit_seed = participant_seeds(p["participant_number"], fit_base)
        fit = choice_fit.fit_choices(sequence, model, proc, seed=np.random.SeedSequence([fit_seed]))
        starts = fit["starts"]
        diagnostics = pd.DataFrame({"final_negative_log_likelihood": starts["final_negative_log_likelihood"], "finite_result": starts["finite_result"],
                                    "optimizer_success": starts["optimizer_success"],
                                    **{f"final_{n}": starts[f"final_{n}"] for n in names}})
        return {"parameters": QLearningParameters(*[float(fit["parameters"][n]) for n in names]), "log_likelihood": float(fit["log_likelihood"]),
                "aic": float(fit["aic"]), "best_start": int(fit["best_start_index"]), "converged": bool(fit["best_optimizer_success"]),
                "message": str(fit["optimizer_message"]), "diagnostics": diagnostics}

    sims = {p["participant_id"]: (p, simulated(p)) for p in sequences}
    if procedure["method"] != "hierarchical":
        return {pid: single(p, seq, procedure) for pid, (p, seq) in sims.items()}
    initial = {pid: single(p, seq, procedure["initial_settings"]) for pid, (p, seq) in sims.items()}
    units = [{"ids": {"participant_id": pid}, "number": p["participant_number"], "sequence": seq} for pid, (p, seq) in sims.items()]
    estimates = np.array([[getattr(initial[u["ids"]["participant_id"]]["parameters"], n) for n in names] for u in units])
    group = hierarchical_fit.fit_group(units, model, procedure, fit_base, 2, estimates)
    out = {}
    for row in group["fits"].itertuples(index=False):
        values = [float(getattr(row, n)) for n in names]
        out[row.participant_id] = {"parameters": QLearningParameters(*values), "log_likelihood": float(row.log_likelihood), "aic": float(row.aic),
                                   "best_start": -1, "converged": bool(row.best_optimizer_success), "message": "empirical-Bayes EM",
                                   "diagnostics": pd.DataFrame({"final_negative_log_likelihood": [float(row.negative_log_likelihood)], "finite_result": [True],
                                                                "optimizer_success": [bool(row.best_optimizer_success)],
                                                                **{f"final_{n}": [v] for n, v in zip(names, values)}})}
    return out


def run_behavioral_recovery(
    trials: pd.DataFrame,
    fits: pd.DataFrame,
    participants: pd.DataFrame,
    settings: Mapping[str, Any],
    refits: pd.DataFrame | None = None,
    procedure: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Refits (or the supplied ``refits`` table) and refit-trajectory fidelity for every participant.

    ``settings``: the ``behavior`` section; ``procedure``: optional ``choice_fit`` procedure used for the refits
    (:func:`procedure_refits`). Returns 'refits' (participant-number order), 'refit_fidelity' (with group) and
    'trajectories' (participant id -> valence, generating and refitted PE).
    """
    recovery = settings["recovery"]
    generating = generating_parameters(fits, recovery["model"], int(recovery["expected_participants"])).set_index("participant_id", drop=False)
    sequences = list(participant_sequences(trials))
    if len(sequences) != int(recovery["expected_participants"]):
        raise ValueError(f"Expected {recovery['expected_participants']} participants, found {len(sequences)}.")
    if refits is None:
        fits = procedure_refits(sequences, generating, settings, procedure) if procedure is not None else {}
        records = [simulate_and_refit(p, generating.loc[p["participant_id"]], settings, fits.get(p["participant_id"])) for p in sequences]
        refits = pd.DataFrame(records).sort_values(["participant_number", "participant_id"], kind="stable").reset_index(drop=True)
    lookup = refits.set_index("participant_id", drop=False)
    groups = symptom_groups(participants, **recovery["groups"]).set_index("participant_id")["group"]
    rows, trajectories = [], {}
    for p in sequences:
        row = refit_trajectory_fidelity(p, generating.loc[p["participant_id"]], lookup.loc[p["participant_id"]], settings)
        trajectories[row["participant_id"]] = row.pop("_trajectories")
        row = {"participant_id": row["participant_id"], "group": groups.loc[row["participant_id"]], **{k: v for k, v in row.items() if k != "participant_id"}}
        rows.append(row)
    return {"refits": refits, "refit_fidelity": pd.DataFrame(rows), "trajectories": trajectories}
