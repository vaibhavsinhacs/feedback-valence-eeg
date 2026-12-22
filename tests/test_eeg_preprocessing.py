import numpy as np
import pandas as pd
import pytest

from fbeeg import config
from fbeeg import eeg_preprocessing as ep

SETTINGS = config.load_analysis_config()["preprocessing"]["ds003474"]


def test_canonical_channel_and_zscore_or_zero():
    assert ep.canonical_channel(" Fp-1 ") == "FP1" and ep.canonical_channel("fc_z") == "FCZ"
    assert np.array_equal(ep.zscore_or_zero(np.ones(5)), np.zeros(5))
    values = np.array([1.0, 2.0, 3.0, 4.0])
    assert ep.zscore_or_zero(values) == pytest.approx((values - 2.5) / np.std(values))


def trials_table(onsets, valences, participant="sub-001"):
    return pd.DataFrame({"participant_id": participant, "trial_number_phase": np.arange(1, len(onsets) + 1)[::-1],
                         "feedback_onset_sec": onsets[::-1], "feedback_valence": valences[::-1],
                         "reward": [int(v == "positive") for v in valences][::-1]})


def test_feedback_events_round_onsets_and_code_valence():
    trials = trials_table([1.0011, 2.5, 3.0], ["positive", "negative", "positive"])
    events, metadata = ep.feedback_events(trials, 500.0, 7, SETTINGS["event_codes"])
    assert events[:, 0].tolist() == [7 + 501, 7 + 1250, 7 + 1500]
    assert events[:, 2].tolist() == [2, 1, 2]
    assert metadata["trial_number_phase"].tolist() == [1, 2, 3] and metadata["feedback_negative"].tolist() == [0, 1, 0]
    bad = trials.assign(reward=[1, 1, 1])
    with pytest.raises(ValueError, match="disagree"):
        ep.feedback_events(bad, 500.0, 0, SETTINGS["event_codes"])


def test_bad_channel_table_flags_a_noisy_channel_and_exempts_frontopolar_amplitude():
    rng = np.random.default_rng(0)
    channels = [f"C{i}" for i in range(19)] + ["FP1"]
    data = rng.normal(0, 10, (30, 20, 200))
    data[:, 3, :] *= 8.0
    table = ep.bad_channel_table(data, channels, ["FP1"], 3.0)
    assert table.loc[3, "bad_channel"] and table["bad_channel"].sum() == 1
    assert (table["bad_by_ptp_decision"] == (table["bad_by_ptp"] & ~table["is_frontopolar_channel"])).all()
    assert table.loc[19, "is_frontopolar_channel"] and not table.loc[0, "is_frontopolar_channel"]


def test_bad_epoch_table_flags_a_large_epoch():
    rng = np.random.default_rng(1)
    data = rng.normal(0, 10, (40, 5, 100))
    data[7] *= 20.0
    table = ep.bad_epoch_table(data, 3.0)
    assert table["bad_epoch"].tolist() == [i == 7 for i in range(40)]
    assert table["epoch_position_before_drop"].tolist() == list(range(40))


def test_ocular_component_removal_reduces_eog_correlation():
    mne = pytest.importorskip("mne")
    rng = np.random.default_rng(2)
    names = ["FP1", "FP2", "F7", "F3", "FZ", "F4", "F8", "FC5", "FC1", "FC2", "FC6", "T7", "C3", "CZ", "C4", "T8",
             "CP5", "CP1", "CP2", "CP6", "P7", "P3", "PZ", "P4", "P8", "O1", "OZ", "O2", "AF3", "AF4", "FC3", "FC4"]
    n_epochs, n_times, sfreq = 30, 500, 250.0
    blink = np.zeros((n_epochs, n_times))
    for e in range(n_epochs):
        start = rng.integers(50, 400)
        blink[e, start:start + 60] = np.hanning(60) * 100e-6
    # independent non-Gaussian sources mixed into the channels, plus the blink with a frontal-to-posterior gradient
    sources = rng.laplace(0, 5e-6, (n_epochs, len(names) - 1, n_times))
    mixing = rng.normal(0, 1, (len(names), len(names) - 1))
    weights = np.linspace(1.0, 0.1, len(names))
    eeg = np.einsum("cs,est->ect", mixing, sources) + weights[None, :, None] * blink[:, None, :]
    eog = np.stack([blink + rng.normal(0, 2e-6, blink.shape), 0.5 * blink + rng.normal(0, 2e-6, blink.shape)], axis=1)
    info = mne.create_info(names + ["HEOG", "VEOG"], sfreq, ["eeg"] * len(names) + ["eog", "eog"])
    epochs = mne.EpochsArray(np.concatenate([eeg, eog], axis=1), info, verbose="ERROR")
    epochs.set_montage("standard_1020", match_case=False, verbose="ERROR")
    before = np.corrcoef(epochs.get_data(picks=["FZ"]).ravel(), blink.ravel())[0, 1]
    settings = {**SETTINGS, "ica": {**SETTINGS["ica"], "high_pass_hz": 0.5}}
    cleaned, components, removed = ep.remove_ocular_components(epochs, names, settings)
    after = np.corrcoef(cleaned.get_data(picks=["FZ"]).ravel(), blink.ravel())[0, 1]
    assert removed >= 1 and components["eog_channel"].tolist() == ["HEOG", "VEOG", "UNION"]
    assert abs(after) < 0.5 * abs(before)


def test_window_dropout_flags_flat_windows_only():
    times = np.round(np.arange(-0.5, 0.6, 0.002), 6)
    rng = np.random.default_rng(3)
    data = rng.normal(0, 20, (4, 6, len(times)))
    baseline = (times >= -0.3) & (times <= -0.2)
    measurement = (times >= 0.2) & (times <= 0.4)
    data[1][:, baseline] *= 0.01
    data[2][:, measurement] *= 0.01
    data[3][:2, measurement] *= 0.01  # two flat channels of six: the median stays above threshold
    table = ep.window_dropout(data, times, SETTINGS["dropout"]["baseline_s"], SETTINGS["dropout"]["measurement_s"], SETTINGS["dropout"]["threshold_uv"])
    assert table["dropout_by_baseline"].tolist() == [False, True, False, False]
    assert table["dropout_by_roi"].tolist() == [False, False, True, False]
    assert table["retained"].tolist() == [True, False, False, True]
    assert baseline.sum() == 51 and measurement.sum() == 101
