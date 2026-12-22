"""Spatial, temporal and spectral profile of the BDI-adjusted STAI-by-valence theta association.

ds003474, elevated-BDI group.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import mne
import numpy as np
import pandas as pd

from fbeeg import regression, stats
from fbeeg.latent_symptom_models import elevated_sample
from fbeeg.outcome_comparators import attach_conventional_outcomes
from fbeeg.participant_gains import participant_gains, residual_permutation_tests


def within_participant_z(frame: pd.DataFrame, column: str, participant: str) -> pd.Series:
    """(x - participant mean) / participant SD (ddof 1); raises on a non-positive SD."""
    grouped = frame.groupby(participant, sort=False)[column]
    mean = grouped.transform("mean")
    sd = grouped.transform(lambda s: s.std(ddof=1))
    if (sd <= 0).any() or (~np.isfinite(sd)).any():
        raise RuntimeError(f"Non-positive within-participant SD for {column}.")
    return (pd.to_numeric(frame[column], errors="coerce") - mean) / sd


class SymptomModel:
    """Fixed design y ~ participant + RT + progression + v + v x STAI + v x BDI, fitted to any outcome.

    Participant fixed effects absorbed by demeaning, CR1 errors by participant, t tests with G - 1 df
    (``regression.absorbed_fixed_effects_cr1``).
    """

    def __init__(self, frame: pd.DataFrame, settings: Mapping[str, Any]):
        valence = frame[settings["valence"]].to_numpy(float)
        columns = [frame[c].to_numpy(float) for c in settings["covariates"]] + [valence]
        columns += [(frame[settings["valence"]] * frame[m]).to_numpy(float) for m in settings["moderators"].values()]
        self.x = np.column_stack(columns)
        self.groups, _ = regression.cluster_codes(frame[settings["participant"]])
        self.names = [*settings["covariates"], settings["valence"], *[f"{settings['valence']}:{m}" for m in settings["moderators"].values()]]
        self.symptoms = dict(settings["moderators"])
        self.valence = settings["valence"]
        self.level = float(settings["confidence_level"])

    def fit(self, y: np.ndarray) -> list[dict[str, Any]]:
        """One row per symptom with the CR1 inference of its valence interaction."""
        fit = regression.absorbed_fixed_effects_cr1(np.asarray(y, dtype=float), self.x, self.groups, self.level)
        rows = []
        for symptom, moderator in self.symptoms.items():
            j = self.names.index(f"{self.valence}:{moderator}")
            rows.append({"symptom": symptom, "estimate": float(fit["beta"][j]), "cr1_se": float(fit["se"][j]), "t": float(fit["t"][j]),
                         "df": int(fit["df"]), "p": float(fit["p"][j]), "ci_lower": float(fit["ci_lower"][j]),
                         "ci_upper": float(fit["ci_upper"][j]), "rows": int(fit["n"]), "clusters": int(fit["n_groups"])})
        return rows


def _holm_columns(table: pd.DataFrame) -> pd.DataFrame:
    table = table.copy()
    table["p_holm_domain"] = np.nan
    for _, index in table.groupby("domain").groups.items():
        table.loc[index, "p_holm_domain"] = stats.holm_adjust(table.loc[index, "p"].to_numpy(float))
    table["p_holm_all"] = stats.holm_adjust(table["p"].to_numpy(float))
    return table


def feature_outcomes(sample: pd.DataFrame, features: pd.DataFrame, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Profile outcomes, z-scored within participant over the time-frequency table, aligned with ``sample``.

    Posterior theta is the row mean of the posterior channels before standardization. One-to-one join
    on the trial keys; every trial must match.
    """
    participant, keys, spec = settings["participant"], list(settings["trial_keys"]), settings["profile"]
    tf = features.copy()
    tf[participant] = tf[participant].astype("string").str.strip()
    out = tf[keys].copy()
    for name, column in spec["features"].items():
        out[name] = within_participant_z(tf, column, participant).to_numpy()
    posterior = [f"{spec['channel_prefix']}{c}" for c in spec["posterior_channels"]]
    tf["posterior_mean"] = tf[posterior].apply(pd.to_numeric, errors="raise").mean(axis=1)
    out[spec["posterior_feature"]] = within_participant_z(tf, "posterior_mean", participant).to_numpy()
    merged = sample[keys].merge(out, on=keys, how="left", validate="one_to_one")
    if merged.drop(columns=keys).isna().any().any():
        raise RuntimeError("EEG trials without time-frequency features.")
    return merged


def adjust_channel_tests(table: pd.DataFrame, channels: Sequence[str], symptoms: Sequence[str]) -> pd.DataFrame:
    """Restrict to the channel family and add Benjamini-Hochberg q values per symptom."""
    selected = table.set_index("channel", verify_integrity=True).loc[list(channels)].reset_index()
    for symptom in symptoms:
        selected[f"q_{symptom}"] = stats.benjamini_hochberg(selected[f"p_{symptom}"].to_numpy(float))
    return selected


def symptom_feature_profile(table: pd.DataFrame, features: pd.DataFrame, erp_features: pd.DataFrame, channel_quality: pd.DataFrame,
                            settings: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """All profile tables of the ``SymptomModel`` fitted to within-participant z-scored outcomes.

    STAI and BDI are z-scored within the elevated-BDI group. Outcomes: frontocentral time-frequency
    features (theta at 0-200, 200-400, 400-600 ms; delta, alpha, beta at 200-400 ms), posterior theta,
    FCz theta and differences of two outcomes; Holm within each domain (spatial, temporal, spectral;
    STAI and BDI together) and over each table. Topography: theta at each of the 62 electrodes,
    Benjamini-Hochberg per symptom; the largest
    estimates outside the frontocentral and posterior sets get leave-one-participant-out refits,
    bad-channel history and nearest montage neighbours. Also within-trial-baseline theta, FCz theta
    minus the P3-minus-N2 and delta outcomes, the signed-PE decomposition without RT and progression,
    and partial Spearman associations of the theta gain with STAI and BDI. Inputs: ``features`` the
    trialwise time-frequency table, ``erp_features`` the conventional-feature table, ``channel_quality``
    the per-participant channel quality table.
    """
    participant = settings["participant"]
    spec = settings["profile"]
    sample = elevated_sample(table, settings)
    model = SymptomModel(sample, settings)
    outcomes = feature_outcomes(sample, features, settings)
    reference = sample[settings["reference_outcome"]].to_numpy(float)

    def outcome(name: str) -> np.ndarray:
        return reference if name == spec["reference_feature"] else outcomes[name].to_numpy(float)

    components = [dict(feature=spec["reference_feature"], domain=spec["reference_domain"], **row) for row in model.fit(reference)]
    for name, domain in spec["domains"].items():
        components += [dict(feature=name, domain=domain, **row) for row in model.fit(outcome(name))]
    contrasts = []
    for name, (a, b, domain) in spec["contrasts"].items():
        contrasts += [dict(contrast=name, minuend=a, subtrahend=b, domain=domain, **row) for row in model.fit(outcome(a) - outcome(b))]

    topo_spec = settings["topography"]
    tf = features.copy()
    tf[participant] = tf[participant].astype("string").str.strip()
    columns = [f"{spec['channel_prefix']}{c}" for c in topo_spec["channels"]]
    merged = sample[list(settings["trial_keys"])].merge(tf[[*settings["trial_keys"], *columns]], on=list(settings["trial_keys"]),
                                                         how="left", validate="one_to_one")
    channel_vectors = {c: within_participant_z(merged, col, participant).to_numpy(float) for c, col in zip(topo_spec["channels"], columns)}
    topo_rows = []
    for channel in topo_spec["channels"]:
        fits = {row["symptom"]: row for row in model.fit(channel_vectors[channel])}
        row = {"channel": channel}
        for symptom, fit in fits.items():
            row.update({f"{k}_{symptom}": fit[k] for k in ("estimate", "cr1_se", "t", "p", "ci_lower", "ci_upper")})
        topo_rows.append(row)
    topography = adjust_channel_tests(pd.DataFrame(topo_rows), topo_spec["channels"], settings["moderators"])
    topography["frontocentral"] = topography["channel"].isin(topo_spec["frontocentral_channels"])
    topography["posterior"] = topography["channel"].isin(spec["posterior_channels"])

    influence_spec = topo_spec["influence"]
    focus = influence_spec["symptom"]
    off = topography.loc[~topography["frontocentral"] & ~topography["posterior"]]
    selected = set(off.loc[off[f"q_{focus}"] < influence_spec["q_threshold"], "channel"])
    selected.update(off.reindex(off[f"estimate_{focus}"].abs().sort_values(ascending=False).index).head(int(influence_spec["top"]))["channel"])
    selected = sorted(selected)
    influence_rows, deletion_rows = [], []
    formula = influence_spec["formula"]
    for channel in selected:
        full = float(topography.loc[topography["channel"].eq(channel), f"estimate_{focus}"].iloc[0])
        frame = sample.assign(channel_outcome=channel_vectors[channel])
        deleted = regression.leave_one_cluster_out(formula, frame, participant, influence_spec["term"])
        estimates = deleted["estimate"].to_numpy(float)
        largest = int(np.argmax(np.abs(estimates - full)))
        deletion_rows.append(deleted.assign(channel=channel)[["channel", "left_out", "estimate"]])
        influence_rows.append({"channel": channel, "full_estimate": full, "deletion_min": float(estimates.min()),
                               "deletion_max": float(estimates.max()), "deletion_mean": float(estimates.mean()),
                               "deletion_sd": float(estimates.std(ddof=1)), "sign_reversals": int(np.sum(np.sign(estimates) != np.sign(full))),
                               "max_abs_change": float(np.max(np.abs(estimates - full))),
                               "max_change_participant": str(deleted["left_out"].iloc[largest]), "estimate_after_max_change": float(estimates[largest])})

    quality = channel_quality.copy()
    quality[participant] = quality[participant].astype("string").str.strip()
    quality = quality.loc[quality[participant].isin(set(sample[participant]))]
    flags = [f for f in topo_spec["bad_channel_flags"] if f in quality.columns]
    qc_rows = []
    for channel in selected:
        sub = quality.loc[quality["channel"].astype(str).str.upper().eq(channel.upper())]
        bad = pd.DataFrame({f: sub[f].fillna(False).astype(bool) for f in flags}).any(axis=1)
        qc_rows.append({"channel": channel, "rows": int(len(sub)), "participants": int(sub[participant].nunique()), "flags": "|".join(flags),
                        "rows_bad": int(bad.sum()), "fraction_bad": float(bad.mean()), "participants_bad": int(sub.loc[bad, participant].nunique())})

    positions = {k.upper(): np.asarray(v, float)
                 for k, v in mne.channels.make_standard_montage(topo_spec["montage"]).get_positions()["ch_pos"].items()}
    available = [c for c in topography["channel"] if c.upper() in positions]
    neighbour_rows = []
    for channel in selected:
        distances = sorted(((c, float(np.linalg.norm(positions[c.upper()] - positions[channel.upper()]))) for c in available
                            if c.upper() != channel.upper()), key=lambda item: item[1])
        for rank, (neighbour, distance) in enumerate(distances[:int(topo_spec["neighbours"])], start=1):
            row = topography.loc[topography["channel"].eq(neighbour)].iloc[0]
            neighbour_rows.append({"channel": channel, "rank": rank, "neighbour": neighbour, "distance": distance,
                                   "neighbour_estimate": float(row[f"estimate_{focus}"]), "neighbour_p": float(row[f"p_{focus}"]),
                                   "neighbour_q": float(row[f"q_{focus}"])})

    sensitivity = [dict(outcome=name, **row) for name, column in settings["sensitivity_outcomes"].items()
                   for row in model.fit(sample[column].to_numpy(float))]

    erp = attach_conventional_outcomes(sample[[*settings["trial_keys"], settings["valence"]]], erp_features,
                                       {**settings, "outcomes": settings["conventional_outcomes"]})
    conventional = []
    for name, (a, b) in settings["conventional_contrasts"].items():
        y = (sample[a] if a in sample else erp[a]).to_numpy(float) - (sample[b] if b in sample else erp[b]).to_numpy(float)
        conventional += [dict(contrast=name, minuend=a, subtrahend=b, **row) for row in model.fit(y)]

    decomposition = settings["decomposition"]
    fit = regression.statsmodels_cr1(decomposition["formula"], sample, participant, float(settings["confidence_level"]))
    decomposition_rows = [{"term": term, "estimate": float(fit["beta"][fit["terms"].index(term)]), "cr1_se": float(fit["se"][fit["terms"].index(term)]),
                           "t": float(fit["t"][fit["terms"].index(term)]), "df": int(fit["df"]), "p": float(fit["p"][fit["terms"].index(term)]),
                           "ci_lower": float(fit["ci_lo"][fit["terms"].index(term)]), "ci_upper": float(fit["ci_hi"][fit["terms"].index(term)]),
                           "rows": int(fit["rows"]), "clusters": int(fit["clusters"])} for term in decomposition["terms"]]
    decomposition_table = pd.DataFrame(decomposition_rows)
    decomposition_table["p_holm"] = stats.holm_adjust(decomposition_table["p"].to_numpy(float))

    gain_spec = settings["gains"]
    gains = sample.groupby(participant, sort=True)[list(gain_spec["scores"])].first().reset_index()
    for index, (name, column) in enumerate(gain_spec["outcomes"].items()):
        part = participant_gains(sample, column, settings).rename(columns={"gain": name})
        part = part[[participant, name, "n_trials"]] if index == 0 else part[[participant, name]]
        gains = gains.merge(part, on=participant, validate="one_to_one")
    association = settings["associations"]
    associations = residual_permutation_tests(gains, association["tests"], int(association["permutation_seed"]),
                                              int(association["bootstrap_seed"]), int(association["permutations"]),
                                              int(association["bootstraps"]), float(association["minimum_valid_fraction"]),
                                              float(settings["confidence_level"]))
    return {"feature_components": _holm_columns(pd.DataFrame(components)), "feature_contrasts": _holm_columns(pd.DataFrame(contrasts)),
            "topography": topography, "topography_influence": pd.DataFrame(influence_rows),
            "topography_deletions": pd.concat(deletion_rows, ignore_index=True) if deletion_rows else pd.DataFrame(),
            "topography_channel_quality": pd.DataFrame(qc_rows), "topography_neighbours": pd.DataFrame(neighbour_rows),
            "sensitivity": pd.DataFrame(sensitivity), "conventional_contrasts": pd.DataFrame(conventional),
            "decomposition": decomposition_table, "participant_gains": gains, "participant_associations": associations}
