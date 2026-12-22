import numpy as np
import pandas as pd
import pytest

from fbeeg import config
from fbeeg import feedback_erp as fe

ERP = config.load_analysis_config()["erp"]


def test_erp_amplitudes_of_a_linear_ramp():
    mne = pytest.importorskip("mne")
    sfreq = 500.0
    times = np.arange(-2.0, 2.0 + 1 / sfreq / 2, 1 / sfreq)
    slopes = np.array([1.0, -3.0])  # microvolts per second
    data = (slopes[:, None] * times[None, :] + 7.0)[:, None, :] * 1e-6
    epochs = mne.EpochsArray(data, mne.create_info(["FCZ"], sfreq, "eeg"), tmin=-2.0, verbose="ERROR")
    out = fe.erp_amplitudes(epochs, ERP)
    # baseline mean over [-0.2, 0] is -0.1 a; window means 0.275 a (N2), 0.375 a (P3), 0.3 a (RewP)
    assert out["frn_p3_n2_raw_uV"] == pytest.approx(0.1 * slopes, abs=1e-6)
    assert out["rewp_raw_uV"] == pytest.approx(0.4 * slopes, abs=1e-6)
    assert np.array_equal(epochs.get_data(), data)  # input not modified


def test_within_participant_z():
    frame = pd.DataFrame({"participant_id": ["a", "a", "a", "b", "b"], "x": [1.0, 2.0, 3.0, 10.0, 14.0]})
    out = fe.within_participant_z(frame, "x", "z")
    assert out["z"].tolist() == pytest.approx([-1.0, 0.0, 1.0, -np.sqrt(0.5), np.sqrt(0.5)])
    with pytest.raises(ValueError):
        fe.within_participant_z(frame.assign(x=[1.0, 1.0, 1.0, 2.0, 3.0]), "x", "z")
