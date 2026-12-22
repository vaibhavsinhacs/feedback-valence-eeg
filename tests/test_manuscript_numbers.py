from fbeeg.manuscript_numbers import format_value, key_of, latex_macros
import pandas as pd


def test_formats_and_keys():
    assert format_value(-0.1234, "estimate") == "$-0.123$"
    assert format_value(0.0004, "p") == "$<0.001$"
    assert format_value(0.0123, "p") == "0.012"
    assert format_value((0.1, -0.2), "interval") == "[0.100, $-0.200$]"
    assert key_of("Ext", "primary_study1", "one_rate") == "ext-primary-study1-one-rate"
    tex = latex_macros(pd.DataFrame({"key": ["a-b"], "text": ["1.000"]}))
    assert r"\csname fbnum@a-b\endcsname{1.000}" in tex


def test_learning_rate_at_bound_uses_either_rate_and_ignores_beta():
    import pandas as pd
    from fbeeg.manuscript_numbers import _at_bound
    frame = pd.DataFrame({"alpha_positive": [0.5, 0.0005, 0.5, 0.5], "alpha_negative": [0.5, 0.5, 0.9995, 0.5], "beta": [1.0, 1.0, 1.0, 50.0]})
    assert _at_bound(frame).tolist() == [False, True, True, False]


def test_scientific_number_rounding_and_signed_exponents():
    assert format_value(6495877, "scientific") == r"$6.50\times 10^{6}$"
    assert format_value(3.117e-7, "scientific") == r"$3.12\times 10^{-7}$"
    assert format_value(2.783, "decimal") == "2.8"


def test_external_recovery_keeps_fits_separate_and_formats_vifs(tmp_path):
    from fbeeg.manuscript_numbers import collect

    for root, value in [(tmp_path, 0.7123), (tmp_path / "map", 0.7234)]:
        folder = root / "external_behavior"
        folder.mkdir(parents=True)
        pd.DataFrame([{"analysis_role": "study", "true_individual_difference_source": "signed_PE",
                       "replicates": 50, "recovery_correlation_median": value}]).to_csv(folder / "participant_recovery.csv", index=False)
    pd.DataFrame([{"analysis_role": "study", "model": "one_rate", "fixed_effects_relevant_within_session_correlation": -0.905,
                   "fixed_effects_relevant_VIF": 5.526}]).to_csv(tmp_path / "external_behavior/geometry.csv", index=False)
    (tmp_path / "symptoms").mkdir()
    pd.DataFrame({"vif": [1.189], "pearson_r": [.3993], "p": [.00597], "n_participants": [46]}).to_csv(tmp_path / "symptoms/context_correlation.csv", index=False)
    numbers = collect(tmp_path).set_index("key").text
    assert numbers["ext-study-recovery-signed-pe"] == "0.712"
    assert numbers["ext-map-study-recovery-signed-pe"] == "0.723"
    assert numbers["ext-study-recovery-signed-pe-replicates"] == "50"
    assert numbers["ext-study-one-rate-vif"] == "5.5"
    assert numbers["ext-study-one-rate-within-session-r"] == "$-0.905$"
    assert numbers["stai-bdi-vif"] == "1.2"
    assert numbers["stai-bdi-r"] == "0.399"
    assert numbers["stai-bdi-p"] == "0.0060"


def test_simulation_probability_precision():
    from fbeeg.manuscript_numbers import simulation_p

    def rendered(p, factor):
        return [format_value(value, kind) for _, value, kind in simulation_p("test", p, 9999, factor)]

    assert rendered(.0191, 1) == ["0.02", "0.0014"]
    assert rendered(.0098, 3) == ["0.03", "0.0029"]
