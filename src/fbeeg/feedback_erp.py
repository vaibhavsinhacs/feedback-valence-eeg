"""Conventional single-trial feedback ERP amplitudes (P3-minus-N2, RewP) at one channel."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from fbeeg.time_frequency import window_mask


def erp_amplitudes(channel_epochs: Any, settings: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """P3-minus-N2 and RewP amplitudes (µV) per epoch of single-channel MNE epochs (copied, not modified).

    Zero-phase FIR low-pass (firwin, ``Epochs.filter``) and subtraction of the baseline-window mean; amplitudes
    are window means over closed intervals of the epoch time axis: P3-minus-N2 = mean(p3_s) - mean(n2_s)
    (0.35-0.40 s minus 0.25-0.30 s), RewP = mean(rewp_s) (0.25-0.35 s).
    """
    filtered = channel_epochs.copy()
    filtered.filter(l_freq=None, h_freq=float(settings["low_pass_hz"]), method="fir", phase="zero", fir_design="firwin",
                    picks=list(filtered.ch_names), n_jobs=1, verbose="ERROR")
    filtered.apply_baseline(tuple(float(v) for v in settings["baseline_s"]), verbose="ERROR")
    uv = filtered.get_data(copy=True)[:, 0, :] * 1e6
    times = filtered.times.astype(float)
    n2 = uv[:, window_mask(times, settings["n2_s"])].mean(axis=1)
    p3 = uv[:, window_mask(times, settings["p3_s"])].mean(axis=1)
    rewp = uv[:, window_mask(times, settings["rewp_s"])].mean(axis=1)
    return {"frn_p3_n2_raw_uV": p3 - n2, "rewp_raw_uV": rewp}


def within_participant_z(frame: pd.DataFrame, source: str, output: str) -> pd.DataFrame:
    """Add ``output`` = (x - participant mean) / participant SD (ddof 1); every participant needs SD > 0."""
    grouped = frame.groupby("participant_id", sort=False)[source]
    sds = grouped.transform(lambda values: values.std(ddof=1))
    if not np.isfinite(pd.to_numeric(sds, errors="coerce")).all() or (sds <= 0).any():
        raise ValueError(f"Within-participant SD of {source} is not positive.")
    result = frame.copy()
    result[output] = (result[source] - grouped.transform("mean")) / sds
    return result
