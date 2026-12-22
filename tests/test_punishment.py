"""Feedback matching, simplex coordinates and FCz punishment coupling."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from fbeeg import choice_fit, config, punishment as p, qlearning


def test_lookback_and_repeated_feedback():
    codes = "12 keypad2 104 2 keypad1 104 10 keypad1 keyboard0 94 16 keypad3 94".split()
    x = p.feedback_rows(pd.DataFrame(dict(value=codes, onset=np.arange(len(codes)))), "s")
    assert x.source_choice.tolist()[:2] == ["B", "A"]
    assert x.repeated.tolist() == [False, True, False, False]
    assert x.source_reason.tolist() == ["valid", "valid", "no_immediate_key", "nonbinary_key"]
    assert x.feedback_source_event_row.tolist() == [2, 5, 9, 12]


@pytest.mark.parametrize("gap,valid", [(3, True), (4, False)])
def test_stimulus_search_limit(gap, valid):
    v = ["18"] + ["keyboard0"]*gap + ["keypad1", "104"]
    x = p.feedback_rows(pd.DataFrame(dict(value=v, onset=range(len(v)))), "s")
    assert (x.source_reason.iloc[0] == "valid") == valid


def test_rate_parameterizations_use_same_starts():
    cfg = config.load_analysis_config()
    fit = choice_fit.procedure_settings(cfg["choice_fit"], "unconstrained_ml")
    seq = qlearning.ChoiceSequence(np.zeros(12, int), np.ones(12, int), np.ones(12))
    results = []
    for coord in ["direct", "open_logit"]:
        opts = {**fit, **cfg["punishment_coupling"]["fit"], "rate_coordinates": coord}
        result = choice_fit.fit_choices(seq, "one_rate", opts, seed=3)
        assert len(result["starts"]) == 10
        assert result["negative_log_likelihood"] == result["starts"].final_objective.min()
        results.append(result["starts"])
    assert results[1].final_alpha.between(0., 1., inclusive="neither").all()
    assert results[0].final_alpha.between(0., 1.).all()
    cols = ["initial_alpha", "initial_beta"]
    np.testing.assert_allclose(results[0][cols], results[1][cols], atol=1e-15)


def test_average_rho_is_not_endpoint_difference():
    x = np.array([0, 0, 1, 2, 3]) * 1e-17
    y = np.tile(np.arange(5.)[:, None], (1, 51))
    y[:, -1] *= -1
    row, points = p.coupling(x, y, 3)
    expected = spearmanr(x, y[:, 0]).statistic
    assert len(points) == 51
    assert row["mean_rho"] == pytest.approx(expected*49/51)
    assert row["difference_rho"] == pytest.approx(-expected)
    assert row["distinct_pe"] == 4
    assert p.coupling(x, y, 20)[0]["mean_status"] == "too_few"


def test_undefined_samples_and_constant_predictor():
    v = np.array([[1, 0, 3], [2, 0, 4], [3, 0, 5]])
    r, _ = p.coupling([1, 2, 3], v, 3)
    assert np.isnan(r["mean_rho"]) and r["undefined_samples"] == 1
    assert r["difference_status"] == "constant_difference"
    assert p.coupling([0]*3, v, 3)[0]["mean_status"] == "constant_pe"
    with pytest.raises(ValueError):
        p.coupling([0, np.nan, 2], v, 3)


def test_stai_only_residualization():
    stai = np.array([25., 32., 41., 29., 50., 47.])
    bdi = np.arange(6.)
    design = np.column_stack((np.ones(6), bdi))
    target = stai - design @ np.linalg.lstsq(design, stai, rcond=None)[0]
    np.testing.assert_allclose(p.symptom_residual(stai, bdi), target)
    assert np.isnan(p.symptom_residual(bdi*3 + 2, bdi)).all()


def test_bootstrap_and_permutation():
    data = pd.DataFrame(dict(STAI=[1, 2, 3, 4, 5], BDI=[4, 5, 4, 5, 6], r=[5, 4, 3, 2, 1]))
    spec = dict(draws=99, confidence=.95, bootstrap_seed=2, permutation_seed=3)
    out = p.inference(data, "r", False, spec)
    assert out["rho"] == pytest.approx(-1.)
    assert out["upper"] == pytest.approx(-1.)
    assert out["p_permutation"] == (out["extreme"]+1)/100
    assert out == p.inference(data, "r", False, spec)


def test_marker_matching_preserves_full_history():
    ledger = pd.DataFrame(dict(participant_id=["s"]*3, trial_number_phase=[1, 1, 3],
                               feedback_source_event_row=[6, 9, 15], reward=[0, 0, 0],
                               onset=[2., 2.1, 5.], source=[True, True, False], current=[True, False, True]))
    wave = pd.DataFrame(dict(participant_id=["s", "s"], trial_number_phase=[3, 1], feedback_onset_sec=[5., 2.],
                             feedback_negative=[1, 1], baseline=["code"]*2))
    hfit = ledger.loc[ledger.current, p.KEY + ["reward"]].assign(q_chosen_pre=[.5, .1], model="separate_rate")
    traces = []
    for history, coord in [("source", "open_logit"), ("source", "direct"), ("current", "open_logit")]:
        traces.append(ledger.loc[ledger[history], p.MARKER + ["reward"]].assign(
            model="separate_rate", history=history, coordinates=coord, q=[.5, .25]))
    x = p.match_trials(ledger, wave, pd.concat(traces), hfit).sort_values("trial_number_phase")
    np.testing.assert_equal(x.source_ml.to_numpy(), [.5, np.nan])
    np.testing.assert_equal(x.current_ml.to_numpy(), [.5, .25])
    np.testing.assert_equal(x.hierarchical.to_numpy(), [.5, .1])


def test_eligibility_in_bootstrap():
    g = pd.DataFrame(dict(STAI=[1, 2, 3, 4, 5], BDI=[4, 5, 4, 5, 6], r=[5, 4, np.nan, 2, 1]))
    spec = dict(draws=99, confidence=.95, bootstrap_seed=2, permutation_seed=3)
    out = p.inference(g, "r", False, spec)
    assert out["n"] == 4 and out["n_invalid"] > 0
    assert out["upper"] == pytest.approx(-1.)
