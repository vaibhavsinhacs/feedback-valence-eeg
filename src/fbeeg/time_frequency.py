"""Single-trial Morlet band power after feedback (FCz theta, delta) in baseline-referenced dB.

Time windows are closed intervals of the epoch time axis (seconds).
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np


def frequency_grid(settings: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """(frequencies, cycles) of the logarithmic grid restricted to the closed band ``band_hz``.

    Frequencies ``logspace(*log10_hz, n)`` and cycles ``logspace(log10 c_min, log10 c_max, n)``.
    """
    lo, hi = (float(v) for v in settings["log10_hz"])
    n = int(settings["n_frequencies"])
    frequencies = np.logspace(lo, hi, n)
    c_lo, c_hi = (float(v) for v in settings["cycles"])
    cycles = np.logspace(np.log10(c_lo), np.log10(c_hi), n)
    band = (frequencies >= float(settings["band_hz"][0])) & (frequencies <= float(settings["band_hz"][1]))
    return frequencies[band], cycles[band]


def window_mask(times: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    """Samples with window[0] <= t <= window[1]."""
    return (times >= float(window[0])) & (times <= float(window[1]))


def morlet_power(data: np.ndarray, sfreq: float, frequencies: np.ndarray, cycles: np.ndarray) -> np.ndarray:
    """Morlet power of single-channel epochs, (epochs, 1, samples) -> (epochs, frequencies, samples).

    MNE ``tfr_array_morlet`` with zero-mean wavelets, FFT convolution and no decimation.
    """
    from mne.time_frequency import tfr_array_morlet

    power = tfr_array_morlet(data, sfreq=float(sfreq), freqs=frequencies, n_cycles=cycles, zero_mean=True, use_fft=True, decim=1,
                             output="power", n_jobs=1, verbose=False)[:, 0, :, :]
    if not np.isfinite(power).all() or not (power > 0).all():
        raise ValueError("Morlet power is not finite and positive.")
    return power


def baseline_db_measures(power: np.ndarray, times: np.ndarray, baseline_s: tuple[float, float], window_s: tuple[float, float]) -> dict[str, np.ndarray]:
    """Band power per trial in pooled-baseline, within-trial-baseline and unbaselined dB, and the pooled baseline.

    For power P_i(f, t): pooled baseline B(f) = mean over trials and baseline samples; primary = mean over f and
    window t of 10 log10(P_i(f, t) / B(f)); within-trial = mean of 10 log10(P_i(f, t) / b_i(f)) with b_i(f) the
    trial's baseline mean; unbaselined = mean of 10 log10(P_i(f, t)).
    """
    baseline = window_mask(times, baseline_s)
    window = window_mask(times, window_s)
    pooled = np.mean(power[:, :, baseline], axis=(0, 2))
    if not (np.isfinite(pooled).all() and (pooled > 0).all()):
        raise ValueError("Pooled baseline power is not finite and positive.")
    primary = np.mean((10.0 * np.log10(power / pooled[None, :, None]))[:, :, window], axis=(1, 2))
    trial_baseline = np.mean(power[:, :, baseline], axis=2, keepdims=True)
    within = np.mean((10.0 * np.log10(power / trial_baseline))[:, :, window], axis=(1, 2))
    unbaselined = np.mean(10.0 * np.log10(power[:, :, window]), axis=(1, 2))
    return {"primary": primary, "within_trial": within, "unbaselined": unbaselined, "pooled_baseline": pooled,
            "n_baseline_samples": int(baseline.sum()), "n_window_samples": int(window.sum())}


def capped_cycles(frequencies: np.ndarray, cycles: np.ndarray, n_times: int, sfreq: float, safety_factor: float) -> np.ndarray:
    """Morlet cycles limited so that every wavelet fits in the epoch.

    MNE's zero-mean wavelet spans about 10 sigma_t with sigma_t = n_cycles / (2 pi f), so
    n_cycles <= safety x duration x 2 pi f / 10, duration = (n_times - 1) / sfreq.
    """
    duration = (int(n_times) - 1) / float(sfreq)
    capped = np.minimum(np.asarray(cycles, dtype=float), float(safety_factor) * duration * 2.0 * np.pi * np.asarray(frequencies, dtype=float) / 10.0)
    if not np.isfinite(capped).all() or (capped <= 0).any():
        raise ValueError("Morlet cycles are not finite and positive.")
    return capped


def pooled_db(power: np.ndarray, times: np.ndarray, baseline_s: tuple[float, float]) -> np.ndarray:
    """10 log10(P / B) for power of shape (epochs, ..., samples); B = mean over epochs and baseline samples."""
    baseline = power[..., window_mask(times, baseline_s)].mean(axis=(0, -1))
    if not np.isfinite(baseline).all() or (baseline <= 0).any():
        raise ValueError("Pooled baseline power is not finite and positive.")
    return 10.0 * np.log10(power / baseline[None, ..., None])


def pooled_band_db(data: np.ndarray, times: np.ndarray, sfreq: float, frequencies: np.ndarray, cycles: np.ndarray,
                   baseline_s: tuple[float, float], window_s: tuple[float, float]) -> np.ndarray:
    """Single-channel band power per epoch, (epochs, 1, samples) -> (epochs,), in pooled-baseline dB.

    :func:`morlet_power` in :func:`pooled_db` (baseline pooled over the epochs given), averaged jointly over the
    frequencies and the samples of ``window_s``.
    """
    db = pooled_db(morlet_power(data, sfreq, frequencies, cycles), times, baseline_s)
    return db[:, :, window_mask(times, window_s)].mean(axis=(1, 2))


def topography_and_cluster_features(data: np.ndarray, channels: list[str], times: np.ndarray, sfreq: float,
                                    grid: Mapping[str, Any], settings: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Single-trial theta topography and frontocentral time-frequency features in pooled-baseline dB.

    data: (epochs, channels, samples) in volts. Columns: theta_primary_exact_<ref> (reference channel, no
    decimation, as the primary FCz theta); theta_topography__<channel> (power decimated by ``decimation``, window
    means over the decimated samples; the reference channel replaced by the exact value); fc_theta__<window>
    (cluster-mean theta per temporal window); fc_band__<band> (cluster-mean power per band in the primary window);
    tf__fNN_tMM (cluster-mean power per grid frequency <= max_hz and half-open time bin, only if
    ``time_bin_edges_s`` is set). Cluster power uses cycles capped by :func:`capped_cycles`.
    """
    sfreq = float(sfreq)
    baseline_s, window_s = settings["baseline_s"], settings["primary_window_s"]
    theta_f, theta_c = frequency_grid({**grid, "band_hz": settings["theta_band_hz"]})
    all_f, all_c = frequency_grid({**grid, "band_hz": [0.0, float(settings["max_hz"])]})
    decim = int(settings["decimation"])
    from mne.time_frequency import tfr_array_morlet

    def power(x: np.ndarray, f: np.ndarray, c: np.ndarray, d: int) -> np.ndarray:
        return tfr_array_morlet(x, sfreq=sfreq, freqs=f, n_cycles=c, zero_mean=True, use_fft=True, decim=d, output="power", n_jobs=1, verbose=False)

    out: dict[str, np.ndarray] = {}
    ref = channels.index(settings["reference_channel"])
    exact = pooled_db(power(data[:, ref:ref + 1, :], theta_f, theta_c, 1), times, baseline_s)[:, 0, :, :]
    exact = exact[:, :, window_mask(times, window_s)].mean(axis=(1, 2))
    out[f"theta_primary_exact_{settings['reference_channel']}"] = exact
    decimated_times = times[::decim]
    topography = pooled_db(power(data, theta_f, theta_c, decim), decimated_times, baseline_s)[..., window_mask(decimated_times, window_s)].mean(axis=(2, 3))
    topography[:, ref] = exact
    for index, channel in enumerate(channels):
        out[f"theta_topography__{channel}"] = topography[:, index]

    cluster = [channels.index(c) for c in settings["cluster_channels"] if c in channels]
    cycles = capped_cycles(all_f, all_c, data.shape[-1], sfreq, float(settings["cycle_safety_factor"]))
    tf = pooled_db(power(data[:, cluster, :], all_f, cycles, decim), decimated_times, baseline_s).mean(axis=1)
    theta_rows = (all_f >= float(settings["theta_band_hz"][0])) & (all_f <= float(settings["theta_band_hz"][1]))
    for label, window in settings["temporal_windows"].items():
        out[f"fc_theta__{label}"] = tf[:, theta_rows, :][:, :, window_mask(decimated_times, window)].mean(axis=(1, 2))
    primary = window_mask(decimated_times, window_s)
    for label, band in settings["bands"].items():
        rows = (all_f >= float(band[0])) & (all_f <= float(band[1]))
        if not rows.any():
            raise ValueError(f"No grid frequency in band {label}")
        out[f"fc_band__{label}"] = tf[:, rows, :][:, :, primary].mean(axis=(1, 2))
    if "time_bin_edges_s" not in settings:
        return out
    start, stop, step = (float(v) for v in settings["time_bin_edges_s"])
    edges = np.arange(start, stop + 1e-7, step)
    for f_index in range(len(all_f)):
        for b_index in range(len(edges) - 1):
            mask = (decimated_times >= edges[b_index]) & (decimated_times < edges[b_index + 1])
            out[f"tf__f{f_index:02d}_t{b_index:02d}"] = tf[:, f_index, :][:, mask].mean(axis=1)
    return out
