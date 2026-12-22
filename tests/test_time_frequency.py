import numpy as np
import pytest

from fbeeg import config
from fbeeg import time_frequency as ft

TIMEFREQ = config.load_analysis_config()["timefreq"]
THETA = TIMEFREQ["fcz_theta"]


def test_theta_frequencies_of_the_grid():
    frequencies, cycles = ft.frequency_grid({**TIMEFREQ["grid"], "band_hz": THETA["band_hz"]})
    assert len(frequencies) == 8
    assert frequencies[0] == pytest.approx(4.27, abs=0.01) and frequencies[-1] == pytest.approx(7.45, abs=0.01)
    assert cycles[0] == pytest.approx(4.67, abs=0.01) and cycles[-1] == pytest.approx(5.54, abs=0.01)


def test_theta_measures_on_known_power():
    times = np.round(np.arange(-1.0, 1.0, 0.002), 6)
    power = np.full((5, 3, len(times)), 4.0)
    window = ft.window_mask(times, THETA["window_s"])
    power[:, :, window] *= 2.0
    power[2] *= 10.0  # one trial ten times stronger everywhere
    m = ft.baseline_db_measures(power, times, THETA["baseline_s"], THETA["window_s"])
    assert m["n_baseline_samples"] == 51 and m["n_window_samples"] == 101
    # pooled baseline = mean over trials: (4 * 4 + 40) / 5 = 11.2
    assert m["pooled_baseline"] == pytest.approx(np.full(3, 11.2))
    assert m["primary"][0] == pytest.approx(10 * np.log10(8.0 / 11.2))
    assert m["primary"][2] == pytest.approx(10 * np.log10(80.0 / 11.2))
    assert m["within_trial"] == pytest.approx(np.full(5, 10 * np.log10(2.0)))
    assert m["unbaselined"][0] == pytest.approx(10 * np.log10(8.0))


def test_morlet_power_peaks_at_the_signal_frequency():
    pytest.importorskip("mne")
    frequencies, cycles = ft.frequency_grid({**TIMEFREQ["grid"], "band_hz": THETA["band_hz"]})
    sfreq = 500.0
    t = np.arange(0, 4.0, 1 / sfreq)
    target = frequencies[4]
    data = np.sin(2 * np.pi * target * t)[None, None, :]
    power = ft.morlet_power(data, sfreq, frequencies, cycles)
    middle = power[0, :, 900:1100].mean(axis=1)
    assert int(np.argmax(middle)) == 4


def test_pooled_band_db_is_scale_free_and_detects_a_window_burst():
    from fbeeg.time_frequency import pooled_band_db

    sfreq, times = 500.0, np.arange(-0.8, 1.0 + 1e-9, 1 / 500.0)
    rng = np.random.default_rng(4)
    data = rng.normal(scale=1e-6, size=(40, 1, times.size))
    burst = (times >= 0.2) & (times <= 0.4)
    data[:20, 0, burst] += 5e-6 * np.sin(2 * np.pi * 6.0 * times[burst])
    frequencies, cycles = np.array([5.0, 6.0, 7.0]), np.array([4.5, 5.0, 5.5])
    values = pooled_band_db(data, times, sfreq, frequencies, cycles, (-0.3, -0.2), (0.2, 0.4))
    np.testing.assert_allclose(pooled_band_db(data * 7.0, times, sfreq, frequencies, cycles, (-0.3, -0.2), (0.2, 0.4)), values, rtol=1e-10)
    assert values[:20].mean() > values[20:].mean() + 3.0


def test_cluster_features_skip_time_bins_when_not_configured():
    from fbeeg import config
    from fbeeg.time_frequency import topography_and_cluster_features

    analysis = config.load_analysis_config()
    settings, grid = analysis["timefreq"]["external_cluster_features"], analysis["timefreq"]["grid"]
    channels = [*settings["cluster_channels"], *settings["posterior_channels"]]
    times = np.arange(-0.8, 1.0 + 1e-9, 1 / 500.0)
    data = np.random.default_rng(5).normal(scale=1e-6, size=(6, len(channels), times.size))
    features = topography_and_cluster_features(data, channels, times, 500.0, grid, settings)
    assert not any(name.startswith("tf__") for name in features)
    assert {f"theta_topography__{c}" for c in channels} <= set(features)
    np.testing.assert_array_equal(features["theta_topography__FCZ"], features["theta_primary_exact_FCZ"])
    assert {"fc_band__beta_13_20", "fc_theta__late_400_600"} <= set(features)
