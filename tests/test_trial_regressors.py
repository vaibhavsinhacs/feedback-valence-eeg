"""Trial latents, valence-conditioned PE regressors and PE support on small constructed data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fbeeg.trial_regressors import (TRIAL_SUPPORT_COLUMNS, attach_support, pe_support, regressor_checks, trial_latents,
                                    trial_regressors)

SETTINGS = {"initial_value": 0.5, "probability_epsilon": 1e-12}
KEYS = ["participant_id", "trial_number_phase"]
LIMITS = {"centred_sum": 1e-10, "condition_number": 1e6, "predictor_correlation": 1.0}
PREDICTORS = ["feedback_negative", "positive_pe_within_participant_valence_centered", "negative_pe_within_participant_valence_centered"]


def toy_trials(rewards_by_participant: dict[str, list[int]]) -> pd.DataFrame:
    rows = []
    for number, (pid, rewards) in enumerate(rewards_by_participant.items(), start=1):
        for t, reward in enumerate(rewards, start=1):
            chosen, unchosen = ("A", "B") if t % 2 else ("C", "D")
            rows.append({"trial_id": f"{pid}-{t}", "participant_id": pid, "participant_number": number, "trial_number_phase": t,
                         "phase": "training", "option_1": chosen, "option_2": unchosen, "chosen_option": chosen,
                         "unchosen_option": unchosen, "reward": reward, "feedback_valence": "positive" if reward else "negative",
                         "usable_for_rl": True, "temporal_order_valid": True})
    return pd.DataFrame(rows)


def toy_fits(alpha_positive: float, alpha_negative: float, beta: float, pids: list[str]) -> pd.DataFrame:
    rows = [{"participant_id": p, "model": "separate_rate", "alpha_positive": alpha_positive, "alpha_negative": alpha_negative,
             "beta": beta, "log_likelihood": -1.0, "any_practical_boundary": False} for p in pids]
    rows += [{"participant_id": p, "model": "one_rate", "alpha": 0.3, "alpha_positive": 0.3, "alpha_negative": 0.3, "beta": beta} for p in pids]
    return pd.DataFrame(rows)


def test_latents_follow_the_chosen_value_update():
    trials = toy_trials({"s1": [1, 1, 0, 1]})
    latents = trial_latents(trials, toy_fits(0.5, 0.25, 2.0, ["s1"]), "separate_rate", SETTINGS)
    # Option A on trials 1 and 3, option C on trials 2 and 4.
    assert latents["q_chosen_pre"].tolist() == [0.5, 0.5, 0.75, 0.75]
    assert latents["prediction_error_signed"].tolist() == [0.5, 0.5, -0.75, 0.25]
    assert latents["alpha_used"].tolist() == [0.5, 0.5, 0.25, 0.5]
    assert latents["q_chosen_post"].tolist() == [0.75, 0.75, 0.5625, 0.875]
    assert np.allclose(latents["choice_log_probability"], np.log(latents["choice_probability"]))
    assert latents["rl_identifiability_flag"].eq("none").all()
    assert latents["prediction_error_negative_absolute"].tolist() == [0.0, 0.0, 0.75, 0.0]


def test_one_rate_uses_alpha_and_a_given_flag():
    trials = toy_trials({"s1": [1, 0]})
    fits = toy_fits(0.9, 0.1, 1.0, ["s1"]).assign(identifiability_flag="weak")
    latents = trial_latents(trials, fits, "one_rate", SETTINGS)
    assert latents["alpha_used"].tolist() == [0.3, 0.3]
    assert latents["rl_identifiability_flag"].eq("weak").all()


def test_missing_fit_raises():
    with pytest.raises(ValueError):
        trial_latents(toy_trials({"s1": [1], "s2": [0]}), toy_fits(0.5, 0.5, 1.0, ["s1"]), "separate_rate", SETTINGS)


def build(rewards: dict[str, list[int]], alpha_positive=0.4, alpha_negative=0.2):
    trials = toy_trials(rewards)
    fits = toy_fits(alpha_positive, alpha_negative, 3.0, list(rewards))
    table = trial_regressors(trials, trial_latents(trials, fits, "separate_rate", SETTINGS), KEYS)
    support = pe_support(table, fits, "separate_rate", ["log_likelihood", "alpha_positive", "missing_column"], 1e-6, 1e-12)
    return trials, fits, table, support


def test_valence_split_and_centring():
    _, _, table, _ = build({"s1": [1, 0, 1, 1, 0, 0, 1, 0], "s2": [0, 1, 1, 0, 1, 0, 0, 1]})
    positive = table["feedback_positive"].eq(1)
    assert (table.loc[~positive, "positive_pe_magnitude"] == 0).all() and (table.loc[positive, "negative_pe_magnitude"] == 0).all()
    assert np.allclose(table["positive_pe_magnitude"] + table["negative_pe_magnitude"], table["pe_magnitude_raw"])
    sums = table.groupby(["participant_id", "feedback_valence"])["pe_magnitude_within_participant_valence_centered"].sum()
    assert np.allclose(sums, 0.0, atol=1e-12)
    assert np.allclose(table["signed_pe_raw"].abs(), table["pe_magnitude_raw"])
    assert table["feedback_negative"].tolist() == (1 - table["reward"]).tolist()


def test_support_flags_and_fit_columns():
    # s1 is rewarded on every A trial and never on C trials, with learning rates of 1: after the first update
    # every PE is 0, so each valence has (near) constant |PE|; s2 has varied rewards.
    trials, fits, table, support = build({"s1": [1, 0, 1, 0, 1, 0], "s2": [1, 1, 0, 1, 0, 0]}, alpha_positive=1.0, alpha_negative=1.0)
    assert list(support["participant_id"]) == ["s1", "s2"]
    assert "missing_column" not in support.columns and list(support.columns[-2:]) == ["log_likelihood", "alpha_positive"]
    s1 = support.set_index("participant_id").loc["s1"]
    assert s1["n_trials_positive"] == 3 and s1["n_trials_negative"] == 3
    assert s1["pe_magnitude_sd_positive"] > 0  # 0.5, 0, 0
    trials_a = toy_trials({"s3": [1, 1, 1, 1]})
    fits_a = toy_fits(1.0, 1.0, 1.0, ["s3"])
    table_a = trial_regressors(trials_a, trial_latents(trials_a, fits_a, "separate_rate", SETTINGS), KEYS)
    with pytest.raises(ValueError):  # only positive feedback
        pe_support(table_a, fits_a, "separate_rate", [], 1e-6, 1e-12)
    merged = attach_support(table, support, [*TRIAL_SUPPORT_COLUMNS, "alpha_positive"])
    assert len(merged) == len(table) and merged["alpha_positive"].eq(1.0).all()


def test_degenerate_cell_is_flagged():
    _, _, table, _ = build({"s1": [1, 0, 1, 0]})
    table = table.copy()
    table["pe_magnitude_raw"] = np.where(table["feedback_positive"].eq(1), 0.25, table["pe_magnitude_raw"])
    table["pe_magnitude_within_participant_valence_centered"] = (
        table["pe_magnitude_raw"] - table.groupby("feedback_valence")["pe_magnitude_raw"].transform("mean"))
    support = pe_support(table, toy_fits(0.4, 0.2, 3.0, ["s1"]), "separate_rate", [], 1e-6, 1e-12)
    row = support.iloc[0]
    assert row["positive_pe_exactly_degenerate"] and row["pe_support_flag"] == "exactly_degenerate"


def test_checks_pass_on_a_valid_table_and_fail_on_a_broken_one():
    _, _, table, support = build({"s1": [1, 0, 1, 1, 0, 0, 1, 0], "s2": [0, 1, 1, 0, 1, 0, 0, 1]})
    checks = regressor_checks(table, support, KEYS, LIMITS, PREDICTORS)
    assert checks["passed"].all()
    broken = table.copy()
    broken.loc[broken["feedback_positive"].eq(0).idxmax(), "positive_pe_magnitude"] = 1.0
    assert not regressor_checks(broken, support, KEYS, LIMITS, PREDICTORS).set_index("check").loc["nonzero_off_valence_values", "passed"]


def test_key_mismatch_raises():
    trials = toy_trials({"s1": [1, 0]})
    latents = trial_latents(trials, toy_fits(0.4, 0.2, 1.0, ["s1"]), "separate_rate", SETTINGS)
    with pytest.raises(ValueError):
        trial_regressors(trials, latents.iloc[:1], KEYS)
