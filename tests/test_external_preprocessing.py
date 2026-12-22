"""Tests of ds004532 preprocessing: robust z, feedback events, bad channels, epoch rejection (synthetic data)."""

from __future__ import annotations

import mne
import numpy as np
import pandas as pd
import pytest

from fbeeg import config
from fbeeg.eog import amplitudes
from fbeeg import external_preprocessing as xp

SETTINGS = config.load_analysis_config()["preprocessing"]["ds004532"]


def test_robust_z_matches_definition_and_is_zero_without_spread():
    values = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    z = xp.robust_z(values)
    assert z[2] == 0.0
    np.testing.assert_allclose(z[4], 0.6744897501960817 * 97.0 / 1.0)
    assert (xp.robust_z(np.full(6, 2.5)) == 0).all()


def test_feedback_events_keep_feedback_rows_in_file_order(tmp_path):
    rows = [(1.0, "Trn Stim: AB", "S 10"), (1.5, "Trn Resp: left,correct", "S 3"), (2.0, "FB: +1", "S  8"),
            (3.0, "Trn Stim: CD", "S 11"), (4.0, "FB: 0", "S  9"), (5.0, "FB: none", "S  7"), (6.0, "FB: +1", "S  8")]
    path = tmp_path / "events.tsv"
    pd.DataFrame(rows, columns=["onset", "trial_type", "value"]).to_csv(path, sep="\t", index=False)
    table = xp.feedback_event_table(path, SETTINGS)
    assert table["pooled_event_index"].tolist() == [0, 1, 2]
    assert table["feedback_onset_s"].tolist() == [2.0, 4.0, 6.0]
    assert table["feedback_valence"].tolist() == ["positive", "negative", "positive"]


def synthetic_raw(n_channels: int = 20, seconds: float = 40.0, sfreq: float = 500.0) -> mne.io.RawArray:
    rng = np.random.default_rng(1)
    data = rng.normal(scale=10e-6, size=(n_channels, int(seconds * sfreq)))
    data[3] *= 40.0  # very large spread
    data[7] = 0.0  # flat
    info = mne.create_info([f"E{i}" for i in range(n_channels)], sfreq, "eeg")
    return mne.io.RawArray(data, info, verbose="ERROR")


def test_bad_channels_flag_large_spread_and_flat_signals():
    table = xp.bad_channel_table(synthetic_raw(), SETTINGS)
    assert table.loc[table["bad"], "channel"].tolist() == ["E3", "E7"]
    assert "relative_log_range_outlier" in table.loc[3, "reason"]
    assert "flat_signal_fraction" in table.loc[7, "reason"]


def test_epoch_rejection_applies_peak_to_peak_limits():
    rng = np.random.default_rng(2)
    n_epochs, channels = 30, ["FCz", "Cz", "EOG"]
    data = rng.normal(scale=5e-6, size=(n_epochs, 3, 2001))
    data[0, 0, [599, 1501]] = 1.0  # outside the rejection interval
    data[4, 1, 600] = 400e-6  # global EEG limit (Cz)
    data[9, 0, 1500] = 200e-6  # primary channel limit
    data[15, 2, :] *= 1e4  # EOG outlier
    info = mne.create_info(channels, 500.0, ["eeg", "eeg", "eog"])
    metadata = pd.DataFrame({"pooled_event_index": np.arange(n_epochs), "feedback_onset_s": np.arange(n_epochs) * 2.0,
                             "epoch_sample": np.arange(n_epochs) * 1000})
    epochs = mne.EpochsArray(data, info, tmin=-2, metadata=metadata, verbose="ERROR")
    register = xp.epoch_rejection(epochs, SETTINGS)
    assert register.loc[~register["retained"], "pooled_event_index"].tolist() == [4, 9, 15]
    assert bool(register.loc[4, "reject_global_EEG"]) and bool(register.loc[9, "reject_FCz"]) and bool(register.loc[15, "reject_relative_EOG"])
    summary = xp.rejection_summary(register, n_epochs, "FCz")
    assert summary["retained_epochs"] == 27 and summary["annotation_dropped_epochs"] == 0


def test_marker_number_takes_last_integer():
    assert xp.marker_number("S  9") == 9
    assert xp.marker_number("R12 S 8") == 8
    assert xp.marker_number("none") is None


@pytest.mark.parametrize("key", ["eog_names", "detection_band_hz", "analysis_band_hz", "bad_channels", "rejection", "epoch_s"])
def test_settings_present(key):
    assert key in SETTINGS


def test_feedback_epochs_ignore_numeric_label_and_exclude_omissions(tmp_path):
    path = tmp_path / "task-SimonConflict_events.tsv"
    events = [(1, "FB: +1", "S  9"), (2, "FB: 0", "S  8"), (3, "FB: +1", "S 7"),
              (4, "STATUS", "S 8"), (5, "FB: 0", "S 98")]
    pd.DataFrame(events, columns=["onset", "trial_type", "value"]).to_csv(path, sep="\t", index=False)
    feedback = xp.feedback_event_table(path, SETTINGS)
    assert feedback.feedback_onset_s.tolist() == [1., 2.]
    assert feedback.feedback_valence.tolist() == ["negative", "positive"]
    assert feedback.feedback_marker.tolist() == [9, 8]


def test_eog_with_baseline_and_outside_artifact():
    x = np.array([[1, 3, 1000, 4, 7, 4, -500]], float) * 1e-6
    t = np.array([-.3, -.2, 0, .2, .3, .4, .6])
    peak, mean = amplitudes(x, t, dict(baseline_s=[-.3, -.2], window_s=[.2, .4]))
    np.testing.assert_allclose(peak, [3])
    np.testing.assert_allclose(mean, [3])
