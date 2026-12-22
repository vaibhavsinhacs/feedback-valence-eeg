"""One additional dual-rate simplex from the fitted common-rate choice model."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import spearmanr

from fbeeg import choice_fit, qlearning
from fbeeg.punishment import MARKER

PARAMS = ["alpha_positive", "alpha_negative", "beta"]
INDEX = ["participant_id", "history", "coordinates"]


def nested_start(sequence, common, coordinates, settings):
    """Evaluate the common-rate fit embedded as (alpha, alpha, beta) and run :func:`simplex_start` from it."""
    alpha, beta = common
    return simplex_start(sequence, [alpha, alpha, beta], coordinates, settings)


def simplex_start(sequence, candidate, coordinates, settings):
    """Evaluate a feasible natural candidate, then run one Nelder-Mead simplex from it ('direct' or 'open_logit').

    A gain beta exactly at the softplus floor is started from a finite coordinate whose softplus vanishes to
    machine precision.
    """
    rates = np.asarray(candidate[:2], float)
    beta = candidate[2]
    floor = settings["beta_floor"]
    direct = coordinates == "direct"
    if coordinates not in ("direct", "open_logit") or beta < floor or not np.all((rates >= 0) & (rates <= 1)):
        raise ValueError("Incompatible common-rate parameters")
    if not direct and not np.all((rates > 0) & (rates < 1)):
        raise ValueError("An open rate cannot embed an exact endpoint")
    rate = rates if direct else np.log(rates) - np.log1p(-rates)
    gain = (np.log(np.spacing(floor)/4) if beta == floor else
            qlearning.inverse_softplus(beta - floor, settings["softplus_linear_threshold"]))
    initial = np.array([*rate, gain])

    def decode(x):
        rates = x[:2] if direct else np.clip(expit(x[:2]), np.nextafter(0., 1.), np.nextafter(1., 0.))
        return np.array([*rates, qlearning.softplus(x[2]) + floor])

    def nll(v):
        return choice_fit.negative_log_likelihood(sequence, qlearning.QLearningParameters(*v),
                                                settings["initial_value"], "logistic", settings["probability_epsilon"])

    embedded = np.array([*rates, beta])
    bounds = [(0., 1.), (0., 1.), (None, None)] if direct else None
    opt = minimize(lambda x: nll(decode(x)), initial, bounds=bounds, method="Nelder-Mead",
                   options=settings["nelder_mead"])
    fitted = decode(opt.x)
    values = dict(embedded_nll=nll(embedded), initial_nll=nll(decode(initial)), extra_nll=nll(fitted),
                  gain_at_floor=beta == floor, success=bool(opt.success), message=str(opt.message),
                  iterations=opt.nit, evaluations=opt.nfev)
    for name, vector in [("embedded", embedded), ("start", decode(initial)), ("coordinate", initial), ("extra", fitted)]:
        values.update({name + "_" + col: v for col, v in zip(PARAMS, vector)})
    return embedded, fitted, values


def select_candidate(nll):
    """Key of the lowest finite NLL; exact ties keep the earlier key (the earlier solution, then the feasible embedding)."""
    finite = [key for key in nll if np.isfinite(nll[key])]
    if not finite:
        raise ValueError("No finite candidate")
    return min(finite, key=nll.get)


def fit_task(task):
    """Compare the three candidates on one full choice history, then replay the selected dual rates."""
    fits, rows, starts, settings = task
    common = fits[fits.model.eq("one_rate")].iloc[0]
    ten = fits[fits.model.eq("separate_rate")].iloc[0]
    key = ten[INDEX].to_dict()
    hist = key["history"]
    g = rows.loc[rows[hist]].sort_values(MARKER)
    col = "chosen_option" if hist == "current" else "source_choice"
    chosen = np.array([ord(a)-65 for a in g[col]])
    seq = qlearning.ChoiceSequence(chosen, chosen ^ 1, g.reward.to_numpy(float))
    embedded, fitted, diag = nested_start(seq, (common.alpha, common.beta), key["coordinates"], settings)
    nll = dict(ten=ten.negative_log_likelihood, embedded=diag["embedded_nll"], extra=diag["extra_nll"])
    winner = select_candidate(nll)
    initial = ten[PARAMS].to_numpy(float)
    selected = dict(ten=initial, embedded=embedded, extra=fitted)[winner]
    best = nll[winner]
    np.testing.assert_allclose(diag["embedded_nll"], common.negative_log_likelihood, atol=1e-12, rtol=0)
    tol = settings["near_optimal_tolerance"]
    if best > common.negative_log_likelihood + tol or best > nll["ten"]:
        raise ValueError("Nested likelihood check failed")
    record = {**key, **dict(zip(PARAMS, selected)), "model": "separate_rate", "winner": winner,
              "negative_log_likelihood": best, "n_trials": seq.n_trials, "aic": 6 + 2*best,
              "best_optimizer_success": dict(ten=ten.best_optimizer_success, extra=diag["success"],
                                             embedded=common.best_optimizer_success)[winner],
              "n_successful_starts": ten.n_successful_starts + int(diag["success"]),
              "single_start_optimum": (np.abs(np.r_[starts, nll["extra"]]-best) <= tol).sum() == 1,
              **choice_fit.boundary_flags(selected, "separate_rate", settings["boundary_flags"])}
    def replay(v):
        return qlearning.trajectory(seq, qlearning.QLearningParameters(*v), settings)["q_chosen_pre"]
    old, q = replay(initial), replay(selected)
    neg = seq.reward == 0
    a, b = old[neg], q[neg]
    rho = spearmanr(a, b).statistic if min(np.unique(a).size, np.unique(b).size) > 1 else np.nan
    diag.update(**key, winner=winner, common_nll=common.negative_log_likelihood, ten_nll=nll["ten"],
                selected_nll=best, improvement=nll["ten"]-best, selected_success=record["best_optimizer_success"],
                rank_agreement=rho, before_sd=a.std(ddof=1), after_sd=b.std(ddof=1),
                before_unique=np.unique(a).size, after_unique=np.unique(b).size, max_q_change=np.abs(a-b).max())
    diag.update({"change_"+k: v for k, v in zip(PARAMS, selected-initial)})
    return record, diag, g[MARKER+["reward"]].assign(history=hist, coordinates=key["coordinates"],
                                                    model="separate_rate", q=q)


def transfer_task(task):
    """Evaluate and optimize a transferred or restarted fit on the same complete learning history."""
    incoming, donor, rows, settings = task
    key = incoming[INDEX].to_dict()
    g = rows[rows[key["history"]]].sort_values(MARKER)
    col = "chosen_option" if key["history"] == "current" else "source_choice"
    chosen = np.array([ord(a)-65 for a in g[col]])
    seq = qlearning.ChoiceSequence(chosen, chosen ^ 1, g.reward.to_numpy(float))
    raw = donor[PARAMS].to_numpy(float)
    candidate = raw.copy()
    if key["coordinates"] == "open_logit":
        candidate[:2] = np.clip(raw[:2], np.nextafter(0., 1.), np.nextafter(1., 0.))
    feasible, extra, info = simplex_start(seq, candidate, key["coordinates"], settings)
    base = incoming[PARAMS].to_numpy(float)
    scores = dict(incoming=incoming.negative_log_likelihood, candidate=info["embedded_nll"], simplex=info["extra_nll"])
    winner = select_candidate(scores)
    selected = dict(incoming=base, candidate=feasible, simplex=extra)[winner]
    flags = choice_fit.boundary_flags(selected, "separate_rate", settings["boundary_flags"])
    success = dict(incoming=incoming.best_optimizer_success, candidate=donor.best_optimizer_success,
                   simplex=info["success"])[winner]
    record = {**key, **dict(zip(PARAMS, selected)), **flags, "model": "separate_rate",
              "negative_log_likelihood": scores[winner], "aic": 6+2*scores[winner], "n_trials": seq.n_trials,
              "best_optimizer_success": success, "winner": winner}
    before, after = [qlearning.trajectory(seq, qlearning.QLearningParameters(*v), settings)["q_chosen_pre"]
                     for v in (base, selected)]
    mask = seq.reward == 0
    info.update(**key, **{"donor_"+name: value for name, value in zip(PARAMS, raw)},
                restart=incoming.coordinates == donor.coordinates, moved_endpoint=not np.array_equal(candidate, raw),
                incoming_nll=scores["incoming"], donor_nll=donor.negative_log_likelihood, selected_nll=scores[winner],
                winner=winner, selected_success=success, punishment_rho=spearmanr(before[mask], after[mask]).statistic)
    return record, info, after


def transfer_tasks(fits, ledger, settings):
    """Construct simultaneous reciprocal transfers and open-coordinate restarts, using NLL only."""
    source = fits[fits.history.eq("source")].set_index(["participant_id", "coordinates"])
    loss = source.negative_log_likelihood.unstack()
    discrepant = (loss.direct-loss.open_logit).abs() > settings["near_optimal_tolerance"]
    for _, row in fits.iterrows():
        if row.history == "source" and discrepant.at[row.participant_id]:
            other = "direct" if row.coordinates == "open_logit" else "open_logit"
            donor = source.loc[(row.participant_id, other)].copy()
            donor["coordinates"] = other
        elif row.coordinates == "open_logit" and not row.best_optimizer_success:
            donor = row
        else:
            continue
        yield row, donor, ledger[ledger.participant_id.eq(row.participant_id)], settings
