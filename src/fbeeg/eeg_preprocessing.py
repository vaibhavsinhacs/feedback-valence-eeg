"""EEG epochs around feedback onsets of ds003474: filtering, bad channels, re-referencing, bad epochs, ocular ICA.

Settings: ``preprocessing.ds003474`` in config/analysis.yaml.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

EVENT_NAMES = {"negative": "Feedback/Negative", "positive": "Feedback/Positive"}
CHANNEL_METRICS = ["variance_uv2", "log_variance", "ptp95_uv", "absmax95_uv", "correlation_with_median"]
EPOCH_METRICS = ["mean_absolute_uv", "variance_uv2", "log_variance", "maximum_absolute_uv", "maximum_channel_ptp_uv"]


def canonical_channel(name: str) -> str:
    """Channel label upper-cased with spaces, hyphens and underscores removed."""
    return str(name).strip().upper().replace(" ", "").replace("-", "").replace("_", "")


def zscore_or_zero(values: np.ndarray) -> np.ndarray:
    """(x - mean) / SD (ddof 0); all zeros when the SD is 0 or not finite, non-finite results set to 0."""
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=0))
    if not np.isfinite(sd) or sd == 0.0:
        return np.zeros_like(values, dtype=float)
    z = (values - mean) / sd
    z[~np.isfinite(z)] = 0.0
    return z


def feedback_events(trials: pd.DataFrame, sfreq: float, first_samp: int, codes: Mapping[str, int]) -> tuple[np.ndarray, pd.DataFrame]:
    """MNE events (n x 3) and epoch metadata for one participant's feedback onsets, sorted by trial_number_phase.

    Event sample = rint(onset_s x sfreq) + first_samp (must be strictly increasing); event code ``codes[valence]``.
    reward (0/1) must equal 1 exactly for positive feedback. Metadata adds feedback_negative = 1 - reward,
    event_sample, event_code and canonical_event_index (position in the sorted table).
    """
    trials = trials.sort_values("trial_number_phase").reset_index(drop=True)
    if trials["participant_id"].astype(str).nunique() != 1:
        raise ValueError("Trials of more than one participant.")
    onsets = pd.to_numeric(trials["feedback_onset_sec"], errors="raise").astype(float)
    valence = trials["feedback_valence"].astype("string").str.strip().str.lower()
    reward = pd.to_numeric(trials["reward"], errors="raise").astype(int)
    if not valence.isin(list(codes)).all():
        raise ValueError(f"feedback_valence outside {sorted(codes)}")
    if not reward.isin([0, 1]).all():
        raise ValueError("reward outside {0, 1}")
    negative = (1 - reward).astype(int)
    if not np.array_equal(negative.to_numpy(), (valence == "negative").astype(int).to_numpy()):
        raise ValueError("reward and feedback_valence disagree")
    samples = np.rint(onsets.to_numpy() * float(sfreq)).astype(int) + int(first_samp)
    if (np.diff(samples) <= 0).any():
        raise ValueError("feedback events are not strictly increasing")
    event_codes = valence.map(lambda v: int(codes[v])).to_numpy().astype(int)
    events = np.column_stack([samples, np.zeros(len(samples), dtype=int), event_codes]).astype(int)
    metadata = pd.DataFrame({
        "participant_id": trials["participant_id"].astype(str).to_numpy(),
        "trial_number_phase": pd.to_numeric(trials["trial_number_phase"], errors="raise").astype(int).to_numpy(),
        "feedback_onset_sec": onsets.to_numpy(),
        "feedback_valence": valence.to_numpy(),
        "reward": reward.to_numpy(),
        "feedback_negative": negative.to_numpy(),
        "event_sample": samples,
        "event_code": event_codes,
        "canonical_event_index": np.arange(len(trials), dtype=int),
    })
    if "trial_id" in trials.columns:
        metadata["trial_id"] = trials["trial_id"].astype(str).to_numpy()
    return events, metadata


def bad_channel_table(data_uv: np.ndarray, channels: Sequence[str], amplitude_exempt: Sequence[str], z_threshold: float) -> pd.DataFrame:
    """Bad-channel metrics and decisions for data of shape (epochs, channels, samples) in µV.

    Per channel over all epochs and samples: log variance (floored at the smallest positive double); 95th
    percentiles (linear) over epochs of epoch peak-to-peak and of epoch absolute maximum; negative Pearson
    correlation with the median over channels (correlation 0 when either is constant). Each metric is z-scored
    across channels (:func:`zscore_or_zero`); a channel is bad if any z > ``z_threshold``, the two amplitude
    metrics excepted for ``amplitude_exempt`` (frontopolar) channels.
    """
    variance = np.var(data_uv, axis=(0, 2))
    log_variance = np.log(np.maximum(variance, np.finfo(float).tiny))
    ptp95 = np.percentile(np.ptp(data_uv, axis=2), 95, axis=0)
    absmax95 = np.percentile(np.max(np.abs(data_uv), axis=2), 95, axis=0)
    median_flat = np.median(data_uv, axis=1).reshape(-1)
    correlation = []
    for index in range(len(channels)):
        flat = data_uv[:, index, :].reshape(-1)
        if np.std(flat) == 0.0 or np.std(median_flat) == 0.0:
            correlation.append(0.0)
        else:
            correlation.append(float(np.corrcoef(flat, median_flat)[0, 1]))
    correlation = np.asarray(correlation, dtype=float)
    z = {"z_log_variance": zscore_or_zero(log_variance), "z_ptp95": zscore_or_zero(ptp95),
         "z_absmax95": zscore_or_zero(absmax95), "z_negative_correlation": zscore_or_zero(-correlation)}
    exempt = np.isin(np.asarray(channels, dtype=str), np.asarray(list(amplitude_exempt), dtype=str))
    by_variance = z["z_log_variance"] > z_threshold
    by_ptp = z["z_ptp95"] > z_threshold
    by_absmax = z["z_absmax95"] > z_threshold
    by_correlation = z["z_negative_correlation"] > z_threshold
    table = pd.DataFrame({"channel": list(channels), "variance_uv2": variance, "log_variance": log_variance, "ptp95_uv": ptp95,
                          "absmax95_uv": absmax95, "correlation_with_median": correlation, **z,
                          "is_frontopolar_channel": exempt, "frontopolar_amplitude_exception_applied": exempt,
                          "bad_by_variance": by_variance, "bad_by_ptp": by_ptp, "bad_by_absmax": by_absmax,
                          "bad_by_negative_correlation": by_correlation, "bad_by_ptp_decision": by_ptp & ~exempt,
                          "bad_by_absmax_decision": by_absmax & ~exempt})
    table["bad_channel"] = by_variance | table["bad_by_ptp_decision"] | table["bad_by_absmax_decision"] | by_correlation
    table["bad_channel_z_threshold"] = float(z_threshold)
    return table


def bad_epoch_table(data_uv: np.ndarray, z_threshold: float) -> pd.DataFrame:
    """Bad-epoch metrics and decisions for data of shape (epochs, channels, samples) in µV.

    Per epoch: mean absolute amplitude, log variance (floored), maximum absolute amplitude and maximum channel
    peak-to-peak, each z-scored across epochs (:func:`zscore_or_zero`); bad if any z > ``z_threshold``.
    """
    mean_absolute = np.mean(np.abs(data_uv), axis=(1, 2))
    variance = np.var(data_uv, axis=(1, 2))
    log_variance = np.log(np.maximum(variance, np.finfo(float).tiny))
    maximum_absolute = np.max(np.abs(data_uv), axis=(1, 2))
    maximum_ptp = np.max(np.ptp(data_uv, axis=2), axis=1)
    table = pd.DataFrame({"mean_absolute_uv": mean_absolute, "variance_uv2": variance, "log_variance": log_variance,
                          "maximum_absolute_uv": maximum_absolute, "maximum_channel_ptp_uv": maximum_ptp,
                          "z_mean_absolute": zscore_or_zero(mean_absolute), "z_log_variance": zscore_or_zero(log_variance),
                          "z_maximum_absolute": zscore_or_zero(maximum_absolute), "z_maximum_channel_ptp": zscore_or_zero(maximum_ptp)})
    table["bad_by_mean_absolute"] = table["z_mean_absolute"] > z_threshold
    table["bad_by_variance"] = table["z_log_variance"] > z_threshold
    table["bad_by_maximum_absolute"] = table["z_maximum_absolute"] > z_threshold
    table["bad_by_ptp"] = table["z_maximum_channel_ptp"] > z_threshold
    table["bad_epoch"] = table[["bad_by_mean_absolute", "bad_by_variance", "bad_by_maximum_absolute", "bad_by_ptp"]].any(axis=1)
    table["bad_epoch_z_threshold"] = float(z_threshold)
    table["epoch_position_before_drop"] = np.arange(len(table), dtype=int)
    return table


def remove_ocular_components(epochs: Any, scalp_channels: Sequence[str], settings: Mapping[str, Any]) -> tuple[Any, pd.DataFrame, int]:
    """Fit ICA on a high-passed copy of the epochs and remove EOG-correlated components in place.

    Components flagged by ``find_bads_eog`` for any of ``eog_channels`` (union) are removed. Returns (epochs, one
    row per EOG channel plus a UNION row, number removed).
    """
    from mne.preprocessing import ICA

    ica_settings = settings["ica"]
    fit_copy = epochs.copy()
    fit_copy.filter(l_freq=float(ica_settings["high_pass_hz"]), h_freq=None, picks=list(scalp_channels), phase="zero", fir_design="firwin", verbose="ERROR")
    ica = ICA(n_components=float(ica_settings["n_components"]), method=ica_settings["method"], random_state=int(ica_settings["random_state"]), max_iter="auto")
    ica.fit(fit_copy, picks=list(scalp_channels), verbose="ERROR")
    threshold = float(ica_settings["eog_threshold"])
    removed: set[int] = set()
    rows = []
    for channel in settings["eog_channels"]:
        indices, scores = ica.find_bads_eog(fit_copy, ch_name=channel, threshold=threshold, verbose="ERROR")
        indices = [int(i) for i in indices]
        removed.update(indices)
        rows.append({"eog_channel": channel, "detected_components": ";".join(str(i) for i in sorted(indices)), "n_detected_components": len(indices),
                     "maximum_absolute_score": float(np.max(np.abs(scores))) if len(scores) else np.nan, "threshold": threshold})
    excluded = sorted(removed)
    if excluded:
        ica.apply(epochs, exclude=excluded, verbose="ERROR")
    rows.append({"eog_channel": "UNION", "detected_components": ";".join(str(i) for i in excluded), "n_detected_components": len(excluded),
                 "maximum_absolute_score": np.nan, "threshold": threshold, "n_ica_components": int(ica.n_components_),
                 "ica_method": ica_settings["method"], "ica_random_state": int(ica_settings["random_state"]),
                 "ica_variance_components": float(ica_settings["n_components"]), "ica_fit_channels": ";".join(scalp_channels)})
    return epochs, pd.DataFrame(rows), len(excluded)


def read_recording(set_file: Path, settings: Mapping[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Read, label, montage and filter a continuous recording; returns (raw, summary fields).

    MNE ``read_raw_eeglab``; channel names via :func:`canonical_channel`; HEOG/VEOG typed EOG and EKG/ECG typed ECG;
    cerebellar and ECG channels dropped; positions from the template montage (``standard_1020``); notch filter
    (60 Hz) and zero-phase FIR band-pass (0.5-100 Hz) of EEG and EOG channels.
    """
    import mne

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = mne.io.read_raw_eeglab(set_file, preload=True, verbose="ERROR")
    names = {name: canonical_channel(name) for name in raw.ch_names}
    if len(set(names.values())) != len(names):
        raise ValueError("Channel names collide after normalization.")
    raw.rename_channels(names)
    missing = [c for c in settings["required_channels"] if c not in raw.ch_names]
    if missing:
        raise ValueError(f"Missing channels: {', '.join(missing)}")
    summary = {"n_raw_channels": len(raw.ch_names), "has_ekg": any(c in raw.ch_names for c in settings["ecg_channels"])}
    types = {c: "eog" for c in settings["eog_channels"] if c in raw.ch_names}
    types.update({c: "ecg" for c in settings["ecg_channels"] if c in raw.ch_names})
    if types:
        raw.set_channel_types(types, verbose="ERROR")
    drop = [c for c in settings["drop_channels"] if c in raw.ch_names]
    if drop:
        raw.drop_channels(drop)
    summary["dropped_channels"] = ";".join(drop)
    raw.set_montage(mne.channels.make_standard_montage(settings["montage"]), match_case=False, on_missing="ignore", verbose="ERROR")
    scalp = scalp_channels(raw, settings["reference_channels"])
    if len(scalp) != int(settings["n_scalp_channels"]):
        raise ValueError(f"Expected {settings['n_scalp_channels']} scalp channels, found {len(scalp)}")
    for channel in scalp:
        location = np.asarray(raw.info["chs"][raw.ch_names.index(channel)]["loc"][:3], dtype=float)
        if not np.isfinite(location).all() or np.allclose(location, 0.0):
            raise ValueError(f"No template position for {channel}")
    summary["n_scalp_channels"] = len(scalp)
    summary["sampling_frequency_hz"] = float(raw.info["sfreq"])
    if not np.isclose(raw.info["sfreq"], float(settings["sampling_frequency_hz"])):
        raise ValueError(f"Unexpected sampling frequency {raw.info['sfreq']}")
    raw.notch_filter(freqs=[float(f) for f in settings["notch_hz"]], picks=["eeg", "eog"], verbose="ERROR")
    low, high = settings["band_hz"]
    raw.filter(l_freq=float(low), h_freq=float(high), picks=["eeg", "eog"], phase="zero", fir_design="firwin", verbose="ERROR")
    return raw, summary


def scalp_channels(inst: Any, reference_channels: Sequence[str]) -> list[str]:
    """EEG-typed channels other than the reference (mastoid) channels, in recording order (60 scalp channels)."""
    import mne

    picks = mne.pick_types(inst.info, eeg=True, eog=False, ecg=False, misc=False, exclude=[])
    return [inst.ch_names[i] for i in picks if inst.ch_names[i] not in reference_channels]


def preprocess_participant(set_file: Path, trials: pd.DataFrame, settings: Mapping[str, Any]) -> dict[str, Any]:
    """Preprocess one participant's recording into epochs around feedback onsets.

    1. :func:`read_recording`. 2. Epochs -2 to 2 s around each training-trial feedback onset, no baseline.
    3. Bad scalp channels (:func:`bad_channel_table`, z > 3) interpolated by spherical splines
    (``interpolate_bads(mode="accurate")``). 4. Re-reference to the mean of M1 and M2. 5. Bad epochs dropped
    (:func:`bad_epoch_table`, z > 3). 6. Ocular ICA (:func:`remove_ocular_components`; FastICA explaining 0.99 of
    the variance, fixed random state, fitted on a 1 Hz high-passed copy, EOG threshold 3). Signal dropout
    (:func:`window_dropout`) is screened separately.
    References: Gramfort et al. (2013) Front Neurosci 7:267 (MNE-Python); Hyvarinen (1999) IEEE Trans Neural Netw
    10:626-634 (FastICA); Perrin et al. (1989) Electroencephalogr Clin Neurophysiol 72:184-187 (spherical splines).
    Returns epochs (metadata with participant-level quality flags), summary, channels (bad-channel table),
    epochs_table (one row per training trial: constructed, bad-epoch metrics, retained) and components (ICA).
    """
    import mne

    participant = str(trials["participant_id"].iloc[0])
    raw, summary = read_recording(set_file, settings)
    scalp = scalp_channels(raw, settings["reference_channels"])
    summary["n_canonical_trials"] = len(trials)
    codes = {k: int(v) for k, v in settings["event_codes"].items()}
    events, metadata = feedback_events(trials, float(raw.info["sfreq"]), int(raw.first_samp), codes)
    epochs = mne.Epochs(raw, events=events, event_id={EVENT_NAMES[k]: v for k, v in codes.items()},
                        tmin=float(settings["epoch_s"][0]), tmax=float(settings["epoch_s"][1]), baseline=None, metadata=metadata,
                        preload=True, reject=None, flat=None, event_repeated="error", verbose="ERROR")
    summary["n_epochs_constructed"] = len(epochs)
    summary["n_out_of_bounds_or_construction_loss"] = len(trials) - len(epochs)
    constructed = epochs.metadata.reset_index(drop=True).copy()

    channels = bad_channel_table(epochs.get_data(picks=scalp, copy=True) * 1e6, scalp, settings["frontopolar_channels"], float(settings["bad_channel_z"]))
    channels.insert(0, "participant_id", participant)
    bad = channels.loc[channels["bad_channel"], "channel"].tolist()
    flags = settings["flags"]
    summary["n_bad_scalp_channels"] = len(bad)
    summary["bad_scalp_channels"] = ";".join(bad)
    summary["more_than_six_bad_scalp_channels"] = bool(len(bad) > int(flags["bad_channels_above"]))
    summary["fcz_interpolated"] = bool("FCZ" in bad)
    if bad:
        epochs.info["bads"] = sorted(bad)
        epochs.interpolate_bads(reset_bads=True, mode=settings["interpolation_mode"], verbose="ERROR")
    epochs.set_eeg_reference(ref_channels=list(settings["reference_channels"]), projection=False, verbose="ERROR")

    quality = bad_epoch_table(epochs.get_data(picks=scalp, copy=True) * 1e6, float(settings["bad_epoch_z"]))
    keys = epochs.metadata.reset_index(drop=True)[["participant_id", "trial_number_phase", "event_sample", "event_code"]]
    quality = pd.concat([keys, quality], axis=1)
    positions = quality.loc[quality["bad_epoch"], "epoch_position_before_drop"].astype(int).to_numpy()
    summary["n_bad_epochs"] = len(positions)
    if len(positions):
        epochs.drop(positions, reason="BAD_EPOCH_METRICS", verbose="ERROR")
    if len(epochs) == 0:
        raise ValueError("No epochs remain before ICA.")

    epochs, components, n_removed = remove_ocular_components(epochs, scalp, settings)
    components.insert(0, "participant_id", participant)
    summary["n_ica_components_removed"] = n_removed
    summary["no_ica_component_removed"] = bool(n_removed == 0)
    summary["more_than_three_ica_components_removed"] = bool(n_removed > int(flags["ica_components_above"]))

    final = epochs.metadata.reset_index(drop=True).copy()
    for name in ("fcz_interpolated", "n_bad_scalp_channels", "more_than_six_bad_scalp_channels", "n_ica_components_removed",
                 "no_ica_component_removed", "more_than_three_ica_components_removed"):
        final[name] = summary[name]
    epochs.metadata = final
    summary["n_epochs_retained"] = len(epochs)
    summary["n_final_channels"] = len(epochs.ch_names)
    summary["epoch_tmin_s"] = float(epochs.tmin)
    summary["epoch_tmax_s"] = float(epochs.tmax)

    pairs = lambda frame: set(zip(frame["participant_id"].astype(str), frame["trial_number_phase"].astype(int)))  # noqa: E731
    constructed_keys, retained_keys = pairs(constructed), pairs(final)
    table = metadata.copy()
    table["constructed"] = [k in constructed_keys for k in zip(table["participant_id"].astype(str), table["trial_number_phase"].astype(int))]
    table = table.merge(quality.drop(columns=["event_sample", "event_code", "bad_epoch_z_threshold", "epoch_position_before_drop"]),
                        on=["participant_id", "trial_number_phase"], how="left", validate="one_to_one")
    table["retained"] = [k in retained_keys for k in zip(table["participant_id"].astype(str), table["trial_number_phase"].astype(int))]
    table["out_of_bounds_or_construction_loss"] = ~table["constructed"]
    table["fcz_interpolated"] = summary["fcz_interpolated"]
    return {"epochs": epochs, "summary": {"participant_id": participant, **summary}, "channels": channels, "epochs_table": table, "components": components}


def window_dropout(data_uv: np.ndarray, times: np.ndarray, baseline_s: Sequence[float], measurement_s: Sequence[float],
                   threshold_uv: float) -> pd.DataFrame:
    """Signal-dropout screen of preprocessed epochs of shape (epochs, scalp channels, samples) in µV.

    In the baseline and measurement windows (closed intervals of ``times``, seconds; -0.3 to -0.2 s and 0.2 to
    0.4 s in the configuration), the median over channels of the channel peak-to-peak; an epoch is dropped if
    either median is below ``threshold_uv`` (5 µV; flat or near-flat signal across the scalp). One row per epoch.
    """
    baseline = (times >= float(baseline_s[0])) & (times <= float(baseline_s[1]))
    measurement = (times >= float(measurement_s[0])) & (times <= float(measurement_s[1]))
    base = np.median(np.ptp(data_uv[:, :, baseline], axis=2), axis=1)
    roi = np.median(np.ptp(data_uv[:, :, measurement], axis=2), axis=1)
    table = pd.DataFrame({"baseline_median_channel_ptp_uv": base, "roi_median_channel_ptp_uv": roi,
                          "dropout_by_baseline": base < float(threshold_uv), "dropout_by_roi": roi < float(threshold_uv)})
    table["dropout_union"] = table["dropout_by_baseline"] | table["dropout_by_roi"]
    table["retained"] = ~table["dropout_union"]
    return table


def read_retained_epochs(epoch_file: Path, dropout: pd.DataFrame) -> Any:
    """Preprocessed epochs of one participant minus those not retained in the dropout table; order kept."""
    import mne

    epochs = mne.read_epochs(epoch_file, preload=True, verbose="ERROR")
    keys = epochs.metadata[["participant_id", "trial_number_phase"]].astype({"participant_id": str, "trial_number_phase": int})
    flags = keys.merge(dropout[["participant_id", "trial_number_phase", "retained"]].astype({"participant_id": str, "trial_number_phase": int}),
                       on=["participant_id", "trial_number_phase"], how="left", validate="one_to_one")
    if flags["retained"].isna().any():
        raise ValueError(f"{epoch_file.name}: epochs missing from the dropout table")
    drop = np.flatnonzero(~flags["retained"].astype(bool).to_numpy())
    if len(drop):
        epochs.drop(drop.tolist(), reason="SIGNAL_DROPOUT", verbose="ERROR")
    return epochs
