"""Refits of simulated choices with a choice_fit procedure (bounded ML, MAP, hierarchical)."""

import numpy as np
import pandas as pd

from fbeeg import config
from fbeeg.behavior_recovery import procedure_refits, simulate_and_refit, simulated_sequence
from fbeeg.choice_fit import procedure_settings

ANALYSIS = config.load_analysis_config()
BEHAVIOR = ANALYSIS["behavior"]


def participants(n=4, trials=120, seed=0):
    rng = np.random.default_rng(seed)
    out, rows = [], []
    for i in range(n):
        pairs = np.array([rng.choice(6, 2, replace=False) for _ in range(trials)])
        out.append({"participant_id": f"sub-{i:03d}", "participant_number": i, "offered_pairs": pairs})
        rows.append({"participant_id": f"sub-{i:03d}", "alpha_positive": 0.3, "alpha_negative": 0.1 + 0.05 * i, "beta": 3.0, "n_trials": trials,
                     "any_practical_boundary": False})
    return out, pd.DataFrame(rows).set_index("participant_id", drop=False)


def test_map_and_hierarchical_refits_feed_the_recovery_record():
    people, generating = participants()
    for p in people:
        p["sequence"] = simulated_sequence(p, generating.loc[p["participant_id"]], BEHAVIOR)
    map_settings = {**procedure_settings(ANALYSIS["choice_fit"], "map"), "n_generated_starts": 3}
    hier = procedure_settings(ANALYSIS["choice_fit"], "hierarchical")
    hier.update({"n_generated_starts": 2, "n_intermediate_starts": 1, "em": {**hier["em"], "max_iterations": 2},
                 "initial_settings": {**procedure_settings(ANALYSIS["choice_fit"], "bounded_ml"), "n_generated_starts": 3}})
    for procedure in (map_settings, hier):
        fits = procedure_refits(people, generating, BEHAVIOR, procedure)
        assert set(fits) == set(generating.index)
        record = simulate_and_refit(people[0], generating.loc[people[0]["participant_id"]], BEHAVIOR, fits[people[0]["participant_id"]])
        assert 0 < record["estimated_alpha_positive"] < 1 and record["estimated_beta"] > 0
        assert np.isfinite(record["signed_pe_pearson"])
