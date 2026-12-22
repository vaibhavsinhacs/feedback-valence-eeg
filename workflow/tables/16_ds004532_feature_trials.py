"""Supporting EEG features of the retained ds004532 feedback trials in measurement-eligible sessions.

Reads the eligibility tables of workflow/tables/14_ds004532_eligibility.py, the session epochs of
workflow/tables/13_ds004532_eeg_qc.py (<epochs>/ds004532), and ``timefreq`` (grid, external_cluster_features), ``erp``
and ``preprocessing.ds004532`` of config/analysis.yaml. Per session (pooled-baseline dB over the session's retained
epochs): FCz theta; frontocentral and posterior cluster theta (means of the channel theta topography); frontocentral
theta in three windows and power in four bands; FCz P3-minus-N2 (microvolts). Each is z-scored within session (ddof 1);
the frontocentral-minus-posterior difference of the z-scores is z-scored again. Writes tables.ds004532_feature_trials
(one row per trial, sorted by analysis_role, participant_id, session_id, pooled_event_index).

Usage: python workflow/tables/16_ds004532_feature_trials.py [--paths config/paths.yaml] [--workers N]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fbeeg.parallel import ordered_map
from fbeeg import config
from fbeeg.external_trials import SESSION_KEYS, as_bool
from fbeeg.feedback_erp import erp_amplitudes
from fbeeg.time_frequency import topography_and_cluster_features

KEYS = [*SESSION_KEYS, "pooled_event_index"]
RAW = {"accepted_fcz_theta_raw_db": "accepted_fcz_theta_z", "frontocentral_theta_raw_db": "frontocentral_theta_z",
       "posterior_theta_raw_db": "posterior_theta_z", "fc_theta_early_raw_db": "fc_theta_early_z", "fc_theta_primary_raw_db": "fc_theta_primary_z",
       "fc_theta_late_raw_db": "fc_theta_late_z", "fc_delta_raw_db": "fc_delta_z", "fc_theta_band_raw_db": "fc_theta_band_z",
       "fc_alpha_raw_db": "fc_alpha_z", "fc_beta_raw_db": "fc_beta_z", "fcz_frn_p3_n2_raw_uV": "fcz_frn_p3_n2_z"}
SOURCES = {"fc_theta_early_raw_db": "fc_theta__early_000_200", "fc_theta_primary_raw_db": "fc_theta__primary_200_400",
           "fc_theta_late_raw_db": "fc_theta__late_400_600", "fc_delta_raw_db": "fc_band__delta_1_4", "fc_theta_band_raw_db": "fc_band__theta_4_8",
           "fc_alpha_raw_db": "fc_band__alpha_8_12", "fc_beta_raw_db": "fc_band__beta_13_20"}


def session_z(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    sd = float(np.std(values, ddof=1))
    if not np.isfinite(values).all() or not np.isfinite(sd) or sd <= 0:
        raise ValueError("Feature not finite or constant within session.")
    return (values - float(np.mean(values))) / sd


def session_features(task: tuple) -> pd.DataFrame:
    import mne

    trials, epoch_file, settings, grid, erp, erp_span = task
    epochs = mne.read_epochs(epoch_file, preload=True, verbose="ERROR")
    positions = pd.Index(epochs.metadata["pooled_event_index"].astype(int)).get_indexer(trials["pooled_event_index"].astype(int))
    if (positions < 0).any():
        raise ValueError(f"{epoch_file}: retained trials without an epoch")
    eeg = [epochs.ch_names[i] for i in mne.pick_types(epochs.info, eeg=True, eog=False, exclude=[])]
    by_upper = {name.upper(): name for name in eeg}
    frontocentral, posterior = settings["cluster_channels"], settings["posterior_channels"]
    selected = list(dict.fromkeys([by_upper[c] for c in [*frontocentral, *posterior]]))
    retained = epochs[positions].pick(selected)
    data = retained.get_data(copy=True)
    features = topography_and_cluster_features(data, [c.upper() for c in selected], retained.times.astype(float), float(retained.info["sfreq"]),
                                               grid, settings)
    reference = settings["reference_channel"]
    out = trials[[*KEYS, "feedback_onset_s", "feedback_marker", "feedback_valence"]].reset_index(drop=True).copy()
    out["negative_indicator"] = out["feedback_valence"].eq("negative").astype(int)
    out["accepted_fcz_theta_raw_db"] = features[f"theta_primary_exact_{reference}"]
    names = [c.upper() for c in selected]
    topography = np.column_stack([features[f"theta_topography__{c}"] for c in names])
    out["frontocentral_theta_raw_db"] = topography[:, [names.index(c) for c in frontocentral]].mean(axis=1)
    out["posterior_theta_raw_db"] = topography[:, [names.index(c) for c in posterior]].mean(axis=1)
    for column, source in SOURCES.items():
        out[column] = features[source]
    out["fcz_frn_p3_n2_raw_uV"] = erp_amplitudes(retained.copy().pick([by_upper[reference]]).crop(*erp_span), erp)["frn_p3_n2_raw_uV"]
    for raw, z in RAW.items():
        if raw != "accepted_fcz_theta_raw_db":
            out[z] = session_z(out[raw].to_numpy(float))
    out["frontocentral_minus_posterior_z_raw"] = out["frontocentral_theta_z"] - out["posterior_theta_z"]
    out["frontocentral_minus_posterior_z"] = session_z(out["frontocentral_minus_posterior_z_raw"].to_numpy(float))
    out["accepted_fcz_theta_z"] = session_z(out["accepted_fcz_theta_raw_db"].to_numpy(float))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=Path, default=None, help="paths file (default config/paths.yaml)")
    parser.add_argument("--analysis", type=Path, default=None, help="analysis file (default config/analysis.yaml)")
    parser.add_argument("--workers", type=int, default=1, help="sessions processed in parallel")
    args = parser.parse_args()

    paths = config.load_paths(args.paths)
    analysis = config.load_analysis_config(args.analysis)
    preprocessing = analysis["preprocessing"]["ds004532"]
    level = f"measurement_eligible_{int(preprocessing['eligibility']['measurement_min'])}_per_valence"
    derived = Path(paths["derived"]) / "ds004532"
    sessions = pd.read_csv(derived / "eligibility" / "sessions.csv", keep_default_na=False)
    register = pd.read_csv(derived / "eligibility" / "valence_register.csv", keep_default_na=False)
    eligible = sessions.loc[as_bool(sessions[level]), SESSION_KEYS]
    trials = register[as_bool(register["retained"])].merge(eligible, on=SESSION_KEYS, how="inner").sort_values(KEYS).reset_index(drop=True)
    epoch_dir = Path(paths["epochs"]) / "ds004532"
    settings, grid, erp = analysis["timefreq"]["external_cluster_features"], analysis["timefreq"]["grid"], analysis["erp"]
    tasks = [(frame, epoch_dir / f"{keys[1]}_{keys[2]}{preprocessing['epoch_file_suffix']}", settings, grid, erp, preprocessing["erp_epoch_s"])
             for keys, frame in trials.groupby(SESSION_KEYS, sort=True)]
    frames = ordered_map(session_features, tasks, args.workers)
    table = pd.concat(frames, ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    target = Path(paths["tables"]["ds004532_feature_trials"])
    target.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(target, index=False, engine="pyarrow")
    print(f"Supporting features for {len(table)} trials of {len(tasks)} sessions ({table.shape[1]} columns) -> {target}")


if __name__ == "__main__":
    main()
