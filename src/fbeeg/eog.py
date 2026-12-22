"""Ocular amplitudes on the retained feedback trials of ds004532."""
import numpy as np
import pandas as pd

from fbeeg.session_contrasts import session_fixed_effect_cr1
from fbeeg.time_frequency import window_mask


def amplitudes(data, times, theta):
    """Trial EOG in volts to peak-to-peak and signed mean in nominal µV, using the theta windows."""
    baseline = window_mask(times, theta["baseline_s"])
    window = window_mask(times, theta["window_s"])
    if not baseline.any() or not window.any():
        raise ValueError("Empty EOG window")
    corrected = (data[:, window] - data[:, baseline].mean(axis=1, keepdims=True)) * 1e6
    return np.ptp(corrected, axis=1), corrected.mean(axis=1)


def session_amplitudes(task):
    """Match retained trial indices to epochs and extract the single EOG channel."""
    import mne

    trials, path, theta = task
    epochs = mne.read_epochs(path, preload=False, verbose="ERROR")
    indices = pd.Index(epochs.metadata.pooled_event_index).get_indexer(trials.pooled_event_index)
    if (indices < 0).any() or len(set(indices)) != len(indices):
        raise ValueError(f"Unmatched trials at {path}")
    data = epochs[indices].get_data(picks="eog")
    if data.shape[1] != 1:
        raise ValueError("Expected one EOG channel")
    peak, mean = amplitudes(data[:, 0], epochs.times, theta)
    return trials.assign(peak_to_peak=peak, signed_mean=mean, negative_indicator=trials.feedback_marker.eq(9).astype(int))


def valence_tests(trials):
    """Negative minus positive EOG amplitude with session fixed effects and CR1 by session."""
    return pd.DataFrame([dict(analysis_role=role, measure=name,
                              **session_fixed_effect_cr1(frame, frame[name].to_numpy()))
                         for role, frame in trials.groupby("analysis_role")
                         for name in ("peak_to_peak", "signed_mean")])


def theta_sensitivity(trials, ocular, spec):
    """Theta valence contrasts with joint EOG adjustment or separate within-session trimming.

    Trial tables are aligned on ``trial_keys``; theta stays in its full-session units and percent_change is
    100 times the relative change in the coefficient from the full fit.
    """
    keys = spec["trial_keys"]
    columns = ["peak_to_peak", "signed_mean"]
    data = trials.merge(ocular[keys + columns + ["negative_indicator"]], on=keys,
                        how="outer", validate="one_to_one", suffixes=("", "_eog"))
    if not data.negative_indicator.eq(data.negative_indicator_eog).all():
        raise ValueError("EOG trials or valence labels differ from EEG")
    data = data.sort_values(keys)
    rows = []
    for role, frame in data.groupby("analysis_role"):
        groups = frame.groupby(["participant_id", "session_id"])
        cutoff = groups.peak_to_peak.transform("quantile", q=spec["eog_trim_quantile"])
        standardized = (frame[columns] - groups[columns].transform("mean")) / groups[columns].transform("std")
        if not np.isfinite(standardized).all().all():
            raise ValueError("Missing or constant EOG covariate")
        keep = frame.peak_to_peak <= cutoff
        frame = frame.copy()
        frame[columns] = standardized
        for label, subset, adjust in [("full", frame, ()), ("adjusted", frame, columns),
                                       ("trimmed", frame.loc[keep], ())]:
            fit = session_fixed_effect_cr1(subset, subset[spec["feature"]].to_numpy(),
                                           spec["confidence_level"], covariates=adjust)
            if label == "full":
                baseline = fit["estimate"]
            rows.append(dict(analysis_role=role, analysis=label, **fit,
                             percent_change=100 * (fit["estimate"] - baseline) / baseline))
    return pd.DataFrame(rows)
