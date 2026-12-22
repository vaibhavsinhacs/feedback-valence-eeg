"""Tests for marginal and valence-adjusted coefficient reliability, on synthetic data."""

import numpy as np
import pandas as pd
import pytest

from fbeeg import conditional_reliability as cr
from fbeeg import reliability, stats

SCHEMES = {"odd_even": ["odd", "even"], "first_second": ["first", "second"]}
COVARIATES = ["rt", "prog"]


def synthetic_trials(n_participants=20, n_trials=80, pe_overlap=0.0, seed=0):
    """Trials with participant valence and PE effects; PE is independent of valence when pe_overlap = 0."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_participants):
        valence_effect, pe_effect = rng.normal(0.5, 0.4), rng.normal(0.3, 0.3)
        for t in range(n_trials):
            negative = int(rng.random() < 0.5)
            pe = -pe_overlap * negative + rng.normal()
            rt, prog = rng.normal(), t / n_trials
            rows.append(
                {
                    "participant_id": f"sub-{p + 1:03d}",
                    "trial_id": f"{p}_{t}",
                    "order": t,
                    "negative": negative,
                    "pe": pe,
                    "rt": rt,
                    "prog": prog,
                    "theta": valence_effect * negative + pe_effect * pe + 0.2 * rt + rng.normal(scale=0.5),
                }
            )
    trials = pd.DataFrame(rows)
    splits = reliability.split_half_assignments(trials[["participant_id", "trial_id", "order"]], ["participant_id", "order"])
    return trials.merge(splits[["participant_id", "trial_id", "split_included", "odd_even_half", "first_second_half"]], on=["participant_id", "trial_id"])


def test_adjusted_equals_marginal_for_orthogonal_predictors():
    # Make PE exactly orthogonal to [1, valence, covariates] within each half, so joint and marginal fits coincide.
    trials = synthetic_trials(seed=1)
    half = trials.loc[trials["split_included"]]
    for _, frame in half.groupby(["participant_id", "odd_even_half"]):
        x = np.column_stack([np.ones(len(frame)), frame["negative"], frame["rt"], frame["prog"]])
        trials.loc[frame.index, "pe"] = frame["pe"] - x @ np.linalg.lstsq(x, frame["pe"].to_numpy(), rcond=None)[0]
    coefficients = cr.half_design_coefficients(trials, {"odd_even": ["odd", "even"]}, "theta", "negative", "pe", COVARIATES)
    assert (coefficients["rank"] == 5).all()
    assert np.allclose(coefficients["valence_adjusted"], coefficients["valence"], atol=1e-10)
    assert np.allclose(coefficients["signed_pe_adjusted"], coefficients["signed_pe"], atol=1e-10)


def test_rank_deficient_half_gives_missing_adjusted_coefficients():
    trials = synthetic_trials(n_participants=3, seed=2)
    trials.loc[trials["participant_id"].eq("sub-001"), "pe"] = 2.0 * trials["negative"]  # PE collinear with valence
    coefficients = cr.half_design_coefficients(trials, SCHEMES, "theta", "negative", "pe", COVARIATES)
    first = coefficients.loc[coefficients["participant_id"].eq("sub-001")]
    assert (first["rank"] == 4).all() and first["signed_pe_adjusted"].isna().all() and first["valence_adjusted"].isna().all()
    others = coefficients.loc[~coefficients["participant_id"].eq("sub-001")]
    assert (others["rank"] == 5).all() and others["signed_pe_adjusted"].notna().all()


def test_subsets_and_index_rule():
    rank = np.array([5, 5, 4, 5, 5])
    condition = np.array([10.0, 2000.0, 5.0, 50.0, 200.0])
    subsets = dict(cr.conditioning_subsets(rank, condition, 5, [100, 1000]))
    assert subsets["all_marginal"].tolist() == [0, 1, 2, 3, 4]
    assert subsets["full_rank"].tolist() == [0, 1, 3, 4]
    assert subsets["cond_100"].tolist() == [0, 3]
    assert subsets["cond_1000"].tolist() == [0, 3, 4]


def test_conditional_reliability_tables():
    trials = synthetic_trials(n_participants=24, seed=3, pe_overlap=0.5)
    participants = sorted(trials["participant_id"].unique())
    half = cr.half_design_coefficients(trials, SCHEMES, "theta", "negative", "pe", COVARIATES)
    full = stats.bootstrap_indices(len(participants), 300, 5)
    table, paired = cr.conditional_reliability(half, participants, SCHEMES, 5, [100, 1e6], full, 11, 300, [0.025, 0.975], 1e-15)
    marginal = table.loc[table["subset"].eq("all_marginal")]
    assert set(marginal["measure"]) == {"valence", "signed_pe"}
    full_rank = table.loc[table["subset"].eq("full_rank")]
    assert len(full_rank) == 2 * 4 and (full_rank["n"] == 24).all()
    assert (table["ci_lower"] <= table["ci_upper"]).all()
    # Paired difference equals the difference of the point estimates.
    row = paired.loc[(paired["scheme"] == "odd_even") & (paired["subset"] == "full_rank") & (paired["measure"] == "signed_pe")].iloc[0]
    sb = full_rank.loc[full_rank["scheme"].eq("odd_even")].set_index("measure")["spearman_brown_pearson"]
    assert row["difference"] == pytest.approx(sb["signed_pe"] - sb["signed_pe_adjusted"])
    # With every participant in a subset, the supplied indices are used: the interval is reproducible from them.
    wide = half.loc[half["scheme"].eq("odd_even")].pivot(index="participant_id", columns="half", values="valence").reindex(participants)
    r = stats.pearson_rows(wide["odd"].to_numpy()[full], wide["even"].to_numpy()[full])
    sb_draws = 2 * r / (1 + r)
    expected = np.quantile(sb_draws[np.isfinite(sb_draws)], [0.025, 0.975])
    got = marginal.loc[marginal["scheme"].eq("odd_even") & marginal["measure"].eq("valence"), ["ci_lower", "ci_upper"]].to_numpy()[0]
    assert np.allclose(got, expected, rtol=0, atol=0)


def test_influence_matches_direct_omission_and_aligns_vif_by_participant():
    trials = synthetic_trials(n_participants=8)
    half = cr.half_design_coefficients(trials, SCHEMES, "theta", "negative", "pe", COVARIATES)
    vif = pd.Series(np.arange(8) + 1, index=trials.participant_id.unique()[::-1])
    rows, summary = cr.conditional_influence(half, vif, 1e-12)
    assert len(rows) == 16
    assert len(summary) == 2
    for row in rows.itertuples():
        pairs = half[half.scheme == "odd_even"].pivot(index="participant_id", columns="half", values=row.measure)
        remaining = pairs.drop(row.participant_id)
        assert row.partial_vif == vif[row.participant_id]
        assert row.pearson_all == pytest.approx(pairs.odd.corr(pairs.even))
        assert row.pearson_without == pytest.approx(remaining.odd.corr(remaining.even))
