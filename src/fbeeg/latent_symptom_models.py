"""STAI and BDI moderation of feedback theta with Q-learning regressors (ds003474, elevated-BDI group).

The valence-by-symptom models of ``symptoms`` refitted with chosen-value or PE-magnitude regressors
from each fitted learning model (separate-rate and one-rate).
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from fbeeg import regression
from fbeeg.symptoms import sample_zscore

#: Names of the regressor columns built from the learning-model latents.
CHOSEN_VALUE = "q_chosen_participant_centered"
POSITIVE_MAGNITUDE = "positive_pe_magnitude_centered"
NEGATIVE_MAGNITUDE = "negative_pe_magnitude_centered"
LATENT_VALENCE = "feedback_negative_latent"


def elevated_sample(table: pd.DataFrame, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Trials with BDI >= ``sample.elevated_min`` and STAI present, with ``stai_dep_z`` and ``bdi_dep_z``.

    Both scores are z-scored over the included participants (one value per participant, ddof 1).
    Trial order of ``table`` is kept.
    """
    spec = settings["sample"]
    participant, bdi, stai = settings["participant"], spec["bdi"], spec["stai"]
    table = table.copy()
    table[participant] = table[participant].astype("string").str.strip()
    trials = table.loc[table[bdi].ge(spec["elevated_min"]) & table[stai].notna()].copy()
    scores = trials[[participant, bdi, stai]].drop_duplicates().sort_values(participant).reset_index(drop=True)
    if scores[participant].duplicated().any():
        raise RuntimeError("Symptom scores are not constant within participant.")
    scores["stai_dep_z"] = sample_zscore(scores[stai])
    scores["bdi_dep_z"] = sample_zscore(scores[bdi])
    return trials.merge(scores[[participant, "stai_dep_z", "bdi_dep_z"]], on=participant, how="left", validate="many_to_one")


def latent_regressors(latents: pd.DataFrame, model: str, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Chosen-value and PE-magnitude regressors of one learning model, one row per trial key.

    Over all learning trials: ``feedback_negative_latent`` = 1 - r_t; ``q_chosen_participant_centered``
    = Q_t(a_t) minus the participant mean; ``positive/negative_pe_magnitude_centered`` = |delta_t| minus
    the participant mean for that feedback valence, 0 on trials of the other valence. With binary reward
    delta_t = r_t - Q_t(a_t), so the positive-feedback magnitude is 1 - Q_t(a_t): the two codings carry
    the same trialwise information with opposite sign. Raises if keys repeat or the identity fails by
    more than ``pe_identity_tolerance``.
    """
    participant, keys = settings["participant"], list(settings["trial_keys"])
    frame = latents.loc[latents["model"].eq(model), [*keys, "reward", "q_chosen_pre", "prediction_error_signed"]].copy()
    frame[participant] = frame[participant].astype("string").str.strip()
    if frame.empty or frame.duplicated(keys, keep=False).any():
        raise RuntimeError(f"{model}: missing or duplicated latent rows.")
    frame[LATENT_VALENCE] = 1 - pd.to_numeric(frame["reward"], errors="raise").astype(int)
    magnitude = np.abs(frame["prediction_error_signed"].to_numpy(float))
    frame["pe_magnitude"] = magnitude
    centred = frame["pe_magnitude"] - frame.groupby([participant, LATENT_VALENCE], observed=True)["pe_magnitude"].transform("mean")
    frame[POSITIVE_MAGNITUDE] = np.where(frame[LATENT_VALENCE].eq(0), centred, 0.0)
    frame[NEGATIVE_MAGNITUDE] = np.where(frame[LATENT_VALENCE].eq(1), centred, 0.0)
    frame[CHOSEN_VALUE] = frame["q_chosen_pre"] - frame.groupby(participant, observed=True)["q_chosen_pre"].transform("mean")
    identity = np.abs(frame["prediction_error_signed"].to_numpy(float)
                      - (frame["reward"].to_numpy(float) - frame["q_chosen_pre"].to_numpy(float)))
    if float(np.max(identity)) > float(settings["pe_identity_tolerance"]):
        raise RuntimeError(f"{model}: prediction error differs from reward minus chosen value.")
    return frame[[*keys, LATENT_VALENCE, CHOSEN_VALUE, POSITIVE_MAGNITUDE, NEGATIVE_MAGNITUDE]]


def attach_regressors(trials: pd.DataFrame, regressors: pd.DataFrame, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Left-join the latent regressors to the EEG trials on the trial keys; every trial must match and agree in valence."""
    new = [CHOSEN_VALUE, POSITIVE_MAGNITUDE, NEGATIVE_MAGNITUDE, LATENT_VALENCE]
    clash = [c for c in new if c in trials.columns]
    if clash:
        raise RuntimeError(f"Trial table already has columns {clash}.")
    merged = trials.merge(regressors, on=list(settings["trial_keys"]), how="left", validate="many_to_one")
    if merged[CHOSEN_VALUE].isna().any():
        raise RuntimeError("EEG trials without latent regressors.")
    if (merged[settings["valence"]].astype(int) != merged[LATENT_VALENCE].astype(int)).any():
        raise RuntimeError("Feedback valence differs between the EEG trials and the learning-model latents.")
    return merged


def symptom_terms(terms: list[str], moderators: list[str]) -> list[str]:
    """Interaction terms that contain one of the symptom scales, in design order."""
    return [term for term in terms if ":" in term and any(part in moderators for part in term.split(":"))]


def latent_symptom_models(table: pd.DataFrame, latents: pd.DataFrame, settings: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """Fit every specification of ``settings['models']`` for each learning model.

    OLS with participant fixed effects and participant-clustered CR1 errors, t tests with G - 1 df
    (``regression.statsmodels_cr1``). Returns 'coefficients' (every symptom interaction),
    'wild_bootstrap' (restricted wild-cluster bootstrap-t; seed = ``seed_base`` + ``model_stride`` x
    learning-model index + target index), and 'leave_one_out' and 'leave_one_out_summary'
    (leave-one-participant-out refits of the configured targets).
    """
    participant = settings["participant"]
    level = float(settings["confidence_level"])
    moderators = list(settings["moderators"])
    wild = settings["wild_bootstrap"]
    sample = elevated_sample(table, settings)
    rows, wild_rows, loo = [], [], []
    for model_index, model in enumerate(settings["latent_models"]):
        frame = attach_regressors(sample, latent_regressors(latents, model, settings), settings)
        fits = {}
        for name, formula in settings["models"].items():
            fit = regression.statsmodels_cr1(formula, frame, participant, level)
            if fit["rank"] != fit["columns"]:
                raise RuntimeError(f"{model} {name}: rank-deficient design.")
            fits[name] = (formula, fit)
            for term in symptom_terms(fit["terms"], moderators):
                i = fit["terms"].index(term)
                rows.append({"latent_model": model, "specification": name, "term": term, "estimate": float(fit["beta"][i]),
                             "cr1_se": float(fit["se"][i]), "t": float(fit["t"][i]), "df": int(fit["df"]), "p": float(fit["p"][i]),
                             "ci_lower": float(fit["ci_lo"][i]), "ci_upper": float(fit["ci_hi"][i]),
                             "rows": int(fit["rows"]), "clusters": int(fit["clusters"])})
        for offset, (name, term) in enumerate(wild["targets"]):
            formula, fit = fits[name]
            seed = int(wild["seed_base"]) + int(wild["model_stride"]) * model_index + offset
            result = regression.restricted_wild_cluster_t(fit["y"], fit["x"], fit, fit["terms"].index(term), seed,
                                                          int(wild["replicates"]), int(wild["batch"]), wild["weights"])
            wild_rows.append({"latent_model": model, "specification": name, "term": term, "seed": seed,
                              "replicates": int(wild["replicates"]), **result})
        for name, term in settings["leave_one_out_targets"]:
            part = regression.leave_one_cluster_out(fits[name][0], frame, participant, term)
            loo.append(part.assign(latent_model=model, specification=name, term=term)[["latent_model", "specification", "term", "left_out", "estimate"]])
    loo = pd.concat(loo, ignore_index=True)
    summary = loo.groupby(["latent_model", "specification", "term"], as_index=False, sort=False).agg(
        n_refits=("estimate", "size"), min_estimate=("estimate", "min"), max_estimate=("estimate", "max"),
        mean_estimate=("estimate", "mean"), sd_estimate=("estimate", "std"),
        n_positive=("estimate", lambda v: int((v > 0).sum())), n_negative=("estimate", lambda v: int((v < 0).sum())))
    return {"coefficients": pd.DataFrame(rows), "wild_bootstrap": pd.DataFrame(wild_rows), "leave_one_out": loo,
            "leave_one_out_summary": summary}
