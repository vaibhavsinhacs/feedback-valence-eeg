"""The common learning rate is feasible in the separate-rate model."""
import numpy as np
import pytest
from fbeeg import choice_fit, config, qlearning
from fbeeg.nested_learning import nested_start, select_candidate


@pytest.mark.parametrize("coord,alpha,beta", [
    ("direct", 0., 1.), ("direct", 1., 1.), ("open_logit", np.nextafter(1., 0.), 1e-8),
    ("open_logit", 1e-14, 2.), ("open_logit", .24, 4.),
])
def test_embedded_likelihood(coord, alpha, beta):
    settings = choice_fit.procedure_settings(config.load_analysis_config()["choice_fit"], "unconstrained_ml")
    seq = qlearning.ChoiceSequence(np.zeros(10, int), np.ones(10, int), np.arange(10) % 2)
    embedded, extra, record = nested_start(seq, (alpha, beta), coord, settings)
    np.testing.assert_array_equal(embedded, [alpha, alpha, beta])
    common = choice_fit.as_parameters([alpha, beta], "one_rate")
    expected = choice_fit.negative_log_likelihood(seq, common, .5, "logistic", 1e-12)
    assert record["embedded_nll"] == expected
    assert record["initial_nll"] == pytest.approx(expected, abs=1e-12)
    assert np.isfinite(extra).all()


def test_candidate_selection():
    assert select_candidate(dict(ten=4., embedded=3., extra=np.nan)) == "embedded"
    assert select_candidate(dict(ten=3., embedded=3., extra=3.)) == "ten"
    assert select_candidate(dict(ten=3., embedded=4., extra=2.99)) == "extra"
    with pytest.raises(ValueError):
        select_candidate(dict(ten=np.inf, extra=np.nan))


def test_asymmetric_transfer_and_endpoint():
    from fbeeg.nested_learning import simplex_start
    seq = qlearning.ChoiceSequence(np.zeros(10, int), np.ones(10, int), np.arange(10) % 2)
    cfg = choice_fit.procedure_settings(config.load_analysis_config()["choice_fit"], "unconstrained_ml")
    bound = np.nextafter(0., 1.)
    embedded, _, diag = simplex_start(seq, [.3, bound, 5.], "open_logit", cfg)
    assert embedded[1] == diag["start_alpha_negative"] == bound
    assert diag["start_alpha_positive"] == pytest.approx(.3)
    assert diag["embedded_nll"] == pytest.approx(diag["initial_nll"])
