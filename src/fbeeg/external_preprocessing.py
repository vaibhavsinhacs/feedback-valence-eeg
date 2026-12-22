"""EEG preprocessing and epoch quality control of ds004532 (settings ``preprocessing.ds004532``).

Per EEGLAB recording: IIR filtering, bad-channel detection and interpolation, average reference, feedback
epochs and peak-to-peak / EOG epoch rejection. No ICA.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

ROBUST_Z_SCALE = 0.6744897501960817  # standard normal 75th percentile: MAD / 0.6745 estimates the SD


def robust_z(values: np.ndarray) -> np.ndarray:
    """Robust z = 0.6745 (x - median) / median|x - median| (NaN ignored); zeros when the MAD is not positive."""
    values = np.asarray(values, dtype=float)
    center = np.nanmedian(values)
    scale = np.nanmedian(np.abs(values - center))
    if not np.isfinite(scale) or scale <= np.finfo(float).tiny:
        return np.zeros_like(values, dtype=float)
    return ROBUST_Z_SCALE * (values - center) / scale


def marker_number(value: Any) -> int | None:
    """Last integer in a marker string ("S  9" -> 9), None if there is none."""
    matches = re.findall(r"(\d+)", str(value))
    return int(matches[-1]) if matches else None


def feedback_event_table(events_path: str | Path, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Feedback rows of an events file in file order, indexed by pooled_event_index (0, 1, ...).

    Rows whose trial_type starts with ``feedback_prefix`` ("FB:") and whose value ends in a feedback marker
    (8 positive, 9 negative). Onsets must be finite and non-decreasing.
    """
    events = pd.read_csv(events_path, sep="\t")
    missing = {"onset", "trial_type", "value"} - set(events.columns)
    if missing:
        raise ValueError(f"{events_path}: missing columns {sorted(missing)}")
    markers = {int(v): k for k, v in settings["feedback_markers"].items()}
    marker = events["value"].map(marker_number)
    mask = events["trial_type"].astype(str).str.strip().str.startswith(settings["feedback_prefix"]) & marker.isin(list(markers))
    onsets = pd.to_numeric(events.loc[mask, "onset"], errors="raise").to_numpy(dtype=float)
    if len(onsets) == 0 or not np.isfinite(onsets).all() or np.any(np.diff(onsets) < 0):
        raise ValueError(f"{events_path}: feedback onsets missing, non-finite or not monotonic")
    selected = marker[mask].astype(int).to_numpy()
    return pd.DataFrame({"pooled_event_index": np.arange(len(onsets)), "feedback_onset_s": onsets, "feedback_marker": selected,
                         "feedback_valence": [markers[m] for m in selected]})


def read_recording(set_file: str | Path, settings: Mapping[str, Any]) -> tuple[Any, list[str], list[str]]:
    """Read an EEGLAB recording with MNE, type the EOG channel and set template positions.

    Channels named in ``eog_names`` are typed EOG (exactly ``n_eog_channels`` expected); every EEG channel needs
    a position in the MNE standard montage ``montage``. Returns (raw, EOG channel names, read warnings).
    """
    import mne

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        raw = mne.io.read_raw_eeglab(set_file, preload=True, verbose="ERROR")
    read_warnings = [str(item.message) for item in caught]
    eog_names = {name.upper() for name in settings["eog_names"]}
    types = raw.get_channel_types()
    eog = [name for name, kind in zip(raw.ch_names, types) if name.upper() in eog_names or kind == "eog"]
    mapping = {name: "eog" for name, kind in zip(raw.ch_names, types) if name in eog and kind != "eog"}
    if mapping:
        raw.set_channel_types(mapping, verbose="ERROR")
    if len(eog) != int(settings["n_eog_channels"]):
        raise ValueError(f"{set_file}: expected {settings['n_eog_channels']} EOG channel(s), found {eog}")
    montage = mne.channels.make_standard_montage(settings["montage"])
    eeg = [name for name, kind in zip(raw.ch_names, raw.get_channel_types()) if kind == "eeg"]
    absent = [name for name in eeg if name not in montage.ch_names]
    if absent:
        raise ValueError(f"{set_file}: EEG channels without template positions: {absent}")
    raw.set_montage(montage, match_case=True, on_missing="ignore", verbose="ERROR")
    return raw, eog, read_warnings


def positioned_channels(raw: Any) -> int:
    """Number of EEG channels with finite, non-zero positions."""
    count = 0
    for channel, kind in zip(raw.info["chs"], raw.get_channel_types()):
        position = np.asarray(channel["loc"][:3], dtype=float)
        if kind == "eeg" and np.isfinite(position).all() and not np.allclose(position, 0.0):
            count += 1
    return count


def filtered_copy(raw: Any, band_hz: tuple[float, float], settings: Mapping[str, Any]) -> Any:
    """Copy with EEG and EOG channels notch-filtered at ``notch_hz`` and band-passed to ``band_hz``.

    Both filters are IIR Butterworth of order ``iir_order``, zero phase.
    """
    import mne

    filtered = raw.copy().load_data()
    picks = mne.pick_types(filtered.info, eeg=True, eog=True, stim=False, exclude=[])
    iir = {"order": int(settings["iir_order"]), "ftype": "butter"}
    notch = float(settings["notch_hz"])
    if notch < filtered.info["sfreq"] / 2.0:
        filtered.notch_filter(freqs=[notch], picks=picks, method="iir", iir_params=iir, verbose="ERROR")
    filtered.filter(l_freq=float(band_hz[0]), h_freq=float(band_hz[1]), picks=picks, method="iir", iir_params=iir, phase="zero",
                    verbose="ERROR")
    return filtered


def bad_channel_table(filtered: Any, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Bad-channel statistics and flags per EEG channel, in recording order (settings ``bad_channels``).

    Data decimated by round(sfreq / target_rate_hz) without anti-aliasing, in microvolts. Bad if the robust z
    across channels of log MAD or of log percentile range (``range_percentiles``) exceeds ``robust_z`` in
    absolute value, if more than ``flat_fraction`` of successive differences are <= ``flat_difference_uv``,
    or if any sample is non-finite.
    """
    import mne

    rules = settings["bad_channels"]
    picks = mne.pick_types(filtered.info, eeg=True, eog=False, stim=False, exclude=[])
    step = max(1, int(round(filtered.info["sfreq"] / float(rules["target_rate_hz"]))))
    data_uv = filtered.get_data(picks=picks)[:, ::step] * 1e6
    mad = np.nanmedian(np.abs(data_uv - np.nanmedian(data_uv, axis=1)[:, None]), axis=1)
    low, high = (float(p) for p in rules["range_percentiles"])
    spread = np.nanpercentile(data_uv, high, axis=1) - np.nanpercentile(data_uv, low, axis=1)
    flat = np.nanmean(np.abs(np.diff(data_uv, axis=1)) <= float(rules["flat_difference_uv"]), axis=1)
    mad_z = robust_z(np.log(np.maximum(mad, 1e-12)))
    range_z = robust_z(np.log(np.maximum(spread, 1e-12)))
    limit, flat_limit = float(rules["robust_z"]), float(rules["flat_fraction"])
    rows = []
    for index, pick in enumerate(picks):
        tests = {"nonfinite_signal": not np.isfinite(data_uv[index]).all(), "relative_log_MAD_outlier": abs(mad_z[index]) > limit,
                 "relative_log_range_outlier": abs(range_z[index]) > limit, "flat_signal_fraction": flat[index] > flat_limit}
        rows.append({"channel": filtered.ch_names[pick], "MAD_uV": float(mad[index]), "robust_range_uV": float(spread[index]),
                     "flat_difference_fraction": float(flat[index]), "robust_z_log_MAD": float(mad_z[index]),
                     "robust_z_log_range": float(range_z[index]), "bad": any(tests.values()),
                     "reason": ";".join(name for name, failed in tests.items() if failed)})
    return pd.DataFrame(rows)


def interpolate_and_reference(filtered: Any, bad_channels: list[str], settings: Mapping[str, Any]) -> Any:
    """Copy with bad channels interpolated (spherical splines) and an average EEG reference (not projected).

    MNE ``interpolate_bads`` with ``interpolation_mode``; EOG is not re-referenced.
    """
    prepared = filtered.copy()
    prepared.info["bads"] = list(bad_channels)
    if bad_channels:
        prepared.interpolate_bads(reset_bads=True, mode=settings["interpolation_mode"], verbose="ERROR")
    prepared.set_eeg_reference(ref_channels="average", projection=False, ch_type="eeg", verbose="ERROR")
    prepared.info["bads"] = []
    return prepared


def feedback_epochs(prepared: Any, events: pd.DataFrame, settings: Mapping[str, Any]) -> Any:
    """EEG and EOG epochs (``epoch_s``, no baseline) at the feedback onsets of ``events``.

    Sample = round((onset - t0) sfreq) + first sample; metadata holds pooled_event_index, feedback_onset_s and
    epoch_sample of each kept epoch.
    """
    import mne

    onsets = events["feedback_onset_s"].to_numpy(dtype=float)
    samples = prepared.time_as_index(onsets, use_rounding=True) + prepared.first_samp
    array = np.column_stack([samples, np.zeros(len(samples), dtype=int), np.ones(len(samples), dtype=int)]).astype(int)
    picks = mne.pick_types(prepared.info, eeg=True, eog=True, stim=False, exclude=[])
    metadata = events[["pooled_event_index", "feedback_onset_s"]].reset_index(drop=True).assign(epoch_sample=array[:, 0])
    tmin, tmax = (float(v) for v in settings["epoch_s"])
    return mne.Epochs(prepared, array, event_id={"feedback": 1}, tmin=tmin, tmax=tmax, baseline=None, picks=picks, preload=True,
                      reject=None, flat=None, reject_by_annotation=True, detrend=None, metadata=metadata, verbose="ERROR")


def epoch_rejection(epochs: Any, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Peak-to-peak rejection register of the kept epochs (settings ``rejection``).

    Over ``rejection_s``, in microvolts: rejected if the maximum EEG peak-to-peak exceeds ``eeg_ptp_uv``, the
    primary-channel peak-to-peak exceeds ``channel_ptp_uv``, or the robust z (across the recording's epochs)
    of log EOG peak-to-peak exceeds ``eog_log_ptp_robust_z`` (one-sided).
    """
    rules = settings["rejection"]
    channel = rules["channel"]
    kinds = epochs.get_channel_types()
    eeg = [i for i, kind in enumerate(kinds) if kind == "eeg"]
    eog = [i for i, kind in enumerate(kinds) if kind == "eog"]
    start, stop = settings["rejection_s"]
    if start < epochs.times[0] or stop > epochs.times[-1]:
        raise ValueError("Epoch does not cover the rejection window")
    first, last = epochs.time_as_index([start, stop], use_rounding=True)
    data_uv = epochs.get_data(copy=False)[:, :, first:last + 1] * 1e6
    eeg_ptp = np.max(np.ptp(data_uv[:, eeg, :], axis=2), axis=1)
    eog_ptp = np.max(np.ptp(data_uv[:, eog, :], axis=2), axis=1)
    channel_ptp = np.ptp(data_uv[:, epochs.ch_names.index(channel), :], axis=1)
    eog_z = robust_z(np.log(np.maximum(eog_ptp, 1e-12)))
    reject_eeg = eeg_ptp > float(rules["eeg_ptp_uv"])
    reject_channel = channel_ptp > float(rules["channel_ptp_uv"])
    reject_eog = eog_z > float(rules["eog_log_ptp_robust_z"])
    table = epochs.metadata[["pooled_event_index", "feedback_onset_s", "epoch_sample"]].reset_index(drop=True).copy()
    table["maximum_EEG_PTP_uV"] = eeg_ptp
    table[f"{channel}_PTP_uV"] = channel_ptp
    table["EOG_PTP_uV"] = eog_ptp
    table["EOG_log_PTP_robust_z"] = eog_z
    table["reject_global_EEG"] = reject_eeg
    table[f"reject_{channel}"] = reject_channel
    table["reject_relative_EOG"] = reject_eog
    table["retained"] = ~(reject_eeg | reject_channel | reject_eog)
    return table


def rejection_summary(register: pd.DataFrame, n_events: int, channel: str) -> dict[str, Any]:
    """Recording-level counts and peak-to-peak percentiles of the epoch register."""
    retained = register["retained"].to_numpy(dtype=bool)
    eeg, ch, eog = (register[c].to_numpy(dtype=float) for c in ("maximum_EEG_PTP_uV", f"{channel}_PTP_uV", "EOG_PTP_uV"))
    return {
        "feedback_events": int(n_events), "epochs_created": int(len(register)), "annotation_dropped_epochs": int(n_events - len(register)),
        "retained_epochs": int(retained.sum()), "rejected_epochs": int((~retained).sum()),
        "retained_fraction_created": float(retained.mean()) if len(retained) else np.nan,
        "retained_fraction_input": float(retained.sum() / n_events) if n_events else np.nan,
        "rejected_by_global_EEG": int(register["reject_global_EEG"].sum()), f"rejected_by_{channel}": int(register[f"reject_{channel}"].sum()),
        "rejected_by_relative_EOG": int(register["reject_relative_EOG"].sum()),
        "maximum_EEG_PTP_median_uV": float(np.median(eeg)), "maximum_EEG_PTP_95th_uV": float(np.percentile(eeg, 95.0)),
        f"{channel}_PTP_median_uV": float(np.median(ch)), f"{channel}_PTP_95th_uV": float(np.percentile(ch, 95.0)),
        "EOG_PTP_median_uV": float(np.median(eog)), "EOG_PTP_95th_uV": float(np.percentile(eog, 95.0)),
        "maximum_EOG_log_PTP_robust_z": float(np.max(register["EOG_log_PTP_robust_z"])),
    }


def preprocess_recording(set_file: str | Path, events_file: str | Path, settings: Mapping[str, Any]) -> dict[str, Any]:
    """Preprocess one recording from the raw file to screened feedback epochs.

    Bad channels are detected on the ``detection_band_hz`` copy; the recording is excluded if more than
    ``max_interpolated`` channels or the primary channel are bad. Otherwise the ``analysis_band_hz`` copy is
    interpolated, re-referenced, epoched and screened. Returns summary, channels (bad-channel table), register
    and epochs (both None if excluded).
    """
    import mne

    raw, eog, read_warnings = read_recording(set_file, settings)
    eeg_count = len(mne.pick_types(raw.info, eeg=True, eog=False, stim=False, exclude=[]))
    if eeg_count != int(settings["n_eeg_channels"]):
        raise ValueError(f"{set_file}: {eeg_count} EEG channels")
    positions = positioned_channels(raw)
    if positions != eeg_count:
        raise ValueError(f"{set_file}: {positions} of {eeg_count} EEG channels have positions")
    channels = bad_channel_table(filtered_copy(raw, settings["detection_band_hz"], settings), settings)
    bad = channels.loc[channels["bad"], "channel"].astype(str).tolist()
    primary = settings["rejection"]["channel"]
    reasons = []
    if len(bad) > int(settings["bad_channels"]["max_interpolated"]):
        reasons.append("too_many_bad_channels")
    if primary in bad:
        reasons.append(f"{primary}_bad")
    summary = {"technical_included": not reasons, "technical_exclusion_reason": ";".join(reasons), "n_channels": int(raw.info["nchan"]),
               "EEG_channel_count": eeg_count, "EOG_channel_count": len(eog), "EOG_channel_name": eog[0],
               "sampling_frequency_Hz": float(raw.info["sfreq"]), "duration_seconds": float(raw.times[-1]), "montage_position_count": positions,
               "bad_channel_count": len(bad), "bad_channels": ";".join(bad), f"{primary}_bad": primary in bad}
    out = {"summary": summary, "channels": channels, "register": None, "epochs": None}
    if reasons:
        return out
    prepared = interpolate_and_reference(filtered_copy(raw, settings["analysis_band_hz"], settings), bad, settings)
    events = feedback_event_table(events_file, settings)
    epochs = feedback_epochs(prepared, events, settings)
    register = epoch_rejection(epochs, settings)
    summary.update(rejection_summary(register, len(events), primary))
    summary.update({"read_warning_count": len(read_warnings), "read_warnings": " | ".join(read_warnings)})
    out.update(register=register, epochs=epochs)
    return out
