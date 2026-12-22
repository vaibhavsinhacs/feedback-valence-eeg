"""Punishment PE coupling at FCz following Cavanagh et al. (2019), Figure 3C.

Also reconciles the feedback-triggered and stimulus-defined learning histories of ds003474 that it uses.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from fbeeg import choice_fit, qlearning
from fbeeg.eeg_preprocessing import read_retained_epochs

KEY = ["participant_id", "trial_number_phase"]
MARKER = ["participant_id", "feedback_source_event_row"]


def membership(paths, cut):
    """Check workbook, BIDS and analysis identifiers and scores, then apply STEP3's BDI split.

    group: 'low' (BDI < cut), 'elevated' (BDI > cut), otherwise 'missing'.
    """
    root = paths["datasets"]["ds003474"]
    work = pd.read_excel(root / "code/Data_4_BIDS.xlsx").set_index("participant_id")
    work.columns = ["sex", "age", "BDI", "STAI"]
    raw = pd.read_csv(root / "participants.tsv", sep="\t").set_index("Original_ID")
    current = pd.read_csv(paths["tables"]["ds003474_participants"]).set_index("original_id")
    for table, cols in [(work, work.columns), (current, ["sex_code", "age_years", "bdi_total", "stai_trait_total"])]:
        if not table.index.is_unique or not table.index.sort_values().equals(raw.index.sort_values()):
            raise ValueError("Participant ID mismatch")
        np.testing.assert_equal(table.loc[raw.index, cols].apply(pd.to_numeric, errors="raise").to_numpy(float),
                                raw[work.columns].to_numpy(float))
    if not raw.participant_id.equals(current.loc[raw.index].participant_id):
        raise ValueError("BIDS ID mismatch")
    raw["group"] = np.select([raw.BDI < cut, raw.BDI > cut], ["low", "elevated"], "missing")
    raw["current"] = current.bdi_group.fillna("missing")
    return raw.reset_index()


def feedback_rows(events, participant):
    """Decode every feedback marker 94 (reward) / 104 (no reward) as in STEP1.

    The choice comes from the immediately preceding keypad1/keypad2 event and the stimulus code found among the
    four events before it (codes 10-21 training, 200-229 test). A preceding feedback does not reset this search.
    """
    codes = events.value.astype(str).tolist()
    stimuli = {str(i) for i in (*range(10, 22), *range(200, 230))}
    rows = []
    last_stim = None
    previous = -1
    for i, value in enumerate(codes):
        if value in stimuli:
            last_stim = i
        if value not in ("94", "104"):
            continue
        hand = codes[i - 1] if i else ""
        j = next((k for k in range(i - 2, max(-1, i - 6), -1) if codes[k] in stimuli), None)
        if hand not in ("keypad1", "keypad2"):
            reason = "nonbinary_key" if hand.startswith("keypad") else "no_immediate_key"
        elif j is None:
            reason = "no_stimulus_in_search"
        elif int(codes[j]) >= 200:
            reason = "test"
        else:
            reason = "valid"
        choice = None
        if reason == "valid":
            pair = ("AB", "BA", "CD", "DC", "EF", "FE")[(int(codes[j]) - 10) // 2]
            choice = pair[int(hand == "keypad1")]
        rows.append(dict(participant_id=participant, feedback_source_event_row=i, marker_number=len(rows) + 1,
                         onset=events.onset.iloc[i], stimulus_source_event_row=last_stim, preceding=hand,
                         repeated=last_stim is not None and previous > last_stim, source_reason=reason,
                         source_choice=choice, reward=int(value == "94"), context=" ".join(codes[max(0, i-5):i+1])))
        previous = i
    return pd.DataFrame(rows)


def ledger(paths):
    """Link all training stimuli and feedback markers, retaining missing and repeated events."""
    trials = pd.read_parquet(paths["derived"] / "ds003474/trials_all.parquet")
    trials = trials.loc[trials.phase.eq("training")].copy()
    root = paths["datasets"]["ds003474"]
    markers = pd.concat([feedback_rows(pd.read_csv(root / g.source_event_file.iloc[0], sep="\t"), s)
                         for s, g in trials.groupby("participant_id")], ignore_index=True)
    cols = ["participant_id", "stimulus_source_event_row", "trial_number_phase", "feedback_source_event_row",
            "chosen_option", "feedback_onset_sec", "reward", "usable_for_rl", "exclusion_reason", "raw_feedback_count",
            "raw_response_count", "mixed_response_sides", "feedback_before_first_response"]
    trial = trials[cols].rename(columns={"feedback_source_event_row": "current_row", "reward": "current_reward"})
    x = markers.merge(trial, how="outer", on=["participant_id", "stimulus_source_event_row"], validate="many_to_one")
    x["source"] = x.source_reason.eq("valid").fillna(False)
    x["current"] = (x.usable_for_rl & x.current_row.eq(x.feedback_source_event_row)).fillna(False).astype(bool)
    common = x.source & x.current
    if not x.loc[common, "source_choice"].eq(x.loc[common, "chosen_option"]).all():
        raise ValueError("Choice mismatch on common feedback markers")
    if x.current.sum() != trials.usable_for_rl.sum() or not x.loc[x.current, "reward"].eq(x.loc[x.current, "current_reward"]).all():
        raise ValueError("Incomplete current history or different rewards")
    np.testing.assert_allclose(x.loc[x.current, "onset"], x.loc[x.current, "feedback_onset_sec"], rtol=0, atol=1e-10)
    return x.sort_values(MARKER, ignore_index=True)


def fit_task(task):
    """Fit common and separate rates under both rate coordinates and replay all choices before EEG selection."""
    participant, rows, analysis = task
    settings = analysis["choice_fit"]
    spec = analysis["punishment_coupling"]
    opts = {**choice_fit.procedure_settings(settings, "unconstrained_ml"), **spec["fit"]}
    fits, starts, traces = [], [], []
    for history, col in [("source", "source_choice"), ("current", "chosen_option")]:
        g = rows[rows[history]]
        chosen = np.array([ord(a) - ord("A") for a in g[col]])
        sequence = qlearning.ChoiceSequence(chosen, chosen ^ 1, g.reward.to_numpy(float))
        for model in ("one_rate", "separate_rate"):
            seed = [spec["fit_seed"], int(participant.split("-")[1]), settings["model_codes"][model]]
            for coord in ("open_logit", "direct") if history == "source" else ("open_logit",):
                key = dict(participant_id=participant, history=history, coordinates=coord, seed=str(seed))
                fit = choice_fit.fit_choices(sequence, model, dict(opts, rate_coordinates=coord), seed=seed)
                record = choice_fit.fit_record(key, fit)
                fits.append(record)
                starts.append(fit["starts"].assign(**key, model=model))
                params = qlearning.QLearningParameters(record["alpha_positive"], record["alpha_negative"], record["beta"])
                q = qlearning.trajectory(sequence, params, opts)["q_chosen_pre"]
                traces.append(g[MARKER + ["reward"]].assign(history=history, coordinates=coord, model=model, q=q))
    return pd.DataFrame(fits), pd.concat(starts), pd.concat(traces)


def fit_tables(fits, people, tolerance):
    """STEP3 means and likelihood contrast alongside ordinary AIC and midpoint-interpolated quartiles."""
    from scipy.stats import chi2, mannwhitneyu

    summaries, parameters = [], []
    joined = fits.merge(people[["participant_id", "group"]], validate="many_to_one")
    for (history, coordinates), block in joined.groupby(["history", "coordinates"]):
        key = dict(history=history, coordinates=coordinates)
        for sample, sub in [("all", block), ("scored", block[block.group.ne("missing")])]:
            nll = sub.pivot(index="participant_id", columns="model", values="negative_log_likelihood")
            contrast = 2 * (nll.one_rate - nll.separate_rate).mean()
            for model, g in sub.groupby("model"):
                null = g.n_trials * np.log(2.)
                summaries.append(dict(**key, sample=sample, model=model, participants=len(g),
                                      choices=g.n_trials.sum(), mean_nll=g.negative_log_likelihood.mean(),
                                      pseudo_r2=(1 - g.negative_log_likelihood / null).mean(),
                                      step3_aic=g.aic.mean() - 1, aic=g.aic.mean(),
                                      twice_mean_gain=contrast, step3_p=chi2.sf(contrast, 1),
                                      dual_worse=int((nll.separate_rate > nll.one_rate + tolerance).sum()),
                                      converged=g.best_optimizer_success.sum(), successful=g.n_successful_starts.sum(),
                                      single=g.single_start_optimum.sum(), low=g.practical_alpha_low.sum(),
                                      high=g.practical_alpha_high.sum(), beta_high=g.practical_beta_high.sum(),
                                      any_boundary=g.any_practical_boundary.sum(),
                                      exact=g[["alpha_positive", "alpha_negative"]].isin([0., 1.]).any(axis=1).sum()))
        dual = block.loc[block.model.eq("separate_rate")]
        for name in ("alpha_positive", "alpha_negative", "beta"):
            groups = [dual.loc[dual.group.eq(label), name] for label in ("low", "elevated")]
            test = mannwhitneyu(*groups, alternative="two-sided", method="asymptotic")
            for label, values in zip(("low", "elevated"), groups):
                lo, med, hi = np.quantile(values, [.25, .5, .75], method="hazen")
                parameters.append(dict(**key, parameter=name, group=label, n=len(values), median=med,
                                       q1=lo, q3=hi, iqr=hi-lo, rank_sum_p=test.pvalue))
    return pd.DataFrame(summaries), pd.DataFrame(parameters)


def compare_histories(traces, fits):
    """Compare chosen values on common markers, including punishment rank agreement before EEG rejection."""
    from scipy.stats import spearmanr

    keys = ["participant_id", "model"]
    data = traces.merge(fits[keys + ["history", "coordinates", "negative_log_likelihood"]],
                        validate="many_to_one")
    rows = []
    for (pid, model), g in data.groupby(keys):
        base = g[g.history.eq("source") & g.coordinates.eq("open_logit")]
        for label, other in [("boundary", g[g.coordinates.eq("direct")]), ("history", g[g.history.eq("current")])]:
            paired = base.merge(other, on=MARKER + ["reward"], validate="one_to_one")
            neg = paired[paired.reward.eq(0)]
            rho = np.nan
            if min(neg.q_x.nunique(), neg.q_y.nunique()) > 1:
                rho = spearmanr(neg.q_x, neg.q_y).statistic
            rows.append(dict(participant_id=pid, model=model, comparison=label, common=len(paired),
                             identical_history=len(paired) == len(base) == len(other), punishments=len(neg),
                             mean_absolute_q=(paired.q_x - paired.q_y).abs().mean(),
                             max_absolute_q=(paired.q_x - paired.q_y).abs().max(), punishment_rho=rho,
                             nll_difference=other.negative_log_likelihood.iloc[0]-base.negative_log_likelihood.iloc[0]))
    return pd.DataFrame(rows)


def sample_columns(spec):
    """Labels ``uv_<ms>`` of the inclusive millisecond grid ``sample_ms`` for samplewise rank correlations."""
    start, stop, step = spec["sample_ms"]
    return [f"uv_{t}" for t in range(start, stop + 1, step)]


def waveform_task(task):
    """Low-pass FCz trace (µV) of one participant's retained epochs under the 'code' and 'paper' baselines."""
    path, dropout, erp, spec = task
    channel = read_retained_epochs(path, dropout).pick([erp["channel"]])
    channel.filter(l_freq=None, h_freq=float(erp["low_pass_hz"]), method="fir", phase="zero",
                   fir_design="firwin", picks=list(channel.ch_names), n_jobs=1, verbose="ERROR")
    times = channel.times * 1000
    start, stop, step = spec["sample_ms"]
    points = (times >= start - 1e-8) & (times <= stop + 1e-8)
    np.testing.assert_allclose(times[points], np.arange(start, stop + 1, step), atol=1e-8, rtol=0)
    lo, hi = spec["complete_window_ms"]
    display = (times >= lo - 1e-8) & (times <= hi + 1e-8)
    if display.sum() != (hi - lo) // step + 1:
        raise ValueError("Incomplete ERP display window")
    rows = channel.metadata[KEY + ["feedback_onset_sec", "feedback_negative"]].reset_index(drop=True)
    outputs = []
    for baseline in ("code", "paper"):
        trace = channel.copy().apply_baseline(tuple(spec[baseline + "_baseline_s"]), verbose="ERROR")
        uv = trace.get_data(copy=True)[:, 0] * 1e6
        keys = rows.assign(baseline=baseline, complete=np.isfinite(uv[:, display]).all(axis=1))
        outputs.append(pd.concat([keys, pd.DataFrame(uv[:, points], columns=sample_columns(spec))], axis=1))
    return pd.concat(outputs, ignore_index=True)


def rank_correlations(x, y):
    """Spearman correlations of a vector with columns, using midranks and NaN for zero variance."""
    a = rankdata(x)
    b = rankdata(y, axis=0)
    a -= a.mean()
    b -= b.mean(axis=0)
    den = np.linalg.norm(a) * np.linalg.norm(b, axis=0)
    return np.divide(a @ b, den, out=np.full(b.shape[1], np.nan), where=den > 0)


def coupling(pe, voltage, minimum):
    """Mean of samplewise rho and separate endpoint-difference rho on identical punishment trials."""
    x = np.asarray(pe, dtype=float)
    y = np.asarray(voltage, dtype=float)
    if y.ndim != 2 or len(x) != len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Expected complete aligned trials")
    distinct = np.unique(x).size
    reason = "too_few" if len(x) < minimum else "constant_pe" if distinct < 2 else "ok"
    r = np.full(y.shape[1] + 1, np.nan)
    if reason == "ok":
        r = rank_correlations(x, np.column_stack((y, y[:, -1] - y[:, 0])))
    undefined = int(np.isnan(r[:-1]).sum())
    return dict(n=len(x), distinct_pe=distinct, sd_pe=x.std(ddof=1) if len(x) > 1 else np.nan,
                undefined_samples=undefined, mean_rho=r[:-1].mean(), difference_rho=r[-1],
                mean_status="constant_voltage" if reason == "ok" and undefined else reason,
                difference_status="constant_difference" if reason == "ok" and np.isnan(r[-1]) else reason), r[:-1]


def match_trials(ledger, wave, traces, latents):
    """Map each retained epoch to a feedback marker before matching dual-rate trajectories."""
    current = ledger.loc[ledger.current, KEY + ["feedback_source_event_row", "reward", "onset", "source"]]
    base = wave.merge(current, on=KEY, how="left", validate="many_to_one")
    np.testing.assert_allclose(base.feedback_onset_sec, base.onset, rtol=0, atol=1e-9)
    if not base.feedback_negative.eq(base.reward.eq(0)).all() or base.duplicated(MARKER + ["baseline"]).any():
        raise ValueError("Epoch and feedback identifiers disagree")
    dual = latents.loc[latents.model.eq("separate_rate"), KEY + ["reward", "q_chosen_pre"]]
    h = current.merge(dual, on=KEY + ["reward"], validate="one_to_one")
    if len(h) != len(current) or len(h) != len(dual):
        raise ValueError("Incomplete hierarchical history")
    base = base.merge(h[MARKER + ["q_chosen_pre"]], on=MARKER, validate="many_to_one")
    base = base.rename(columns={"q_chosen_pre": "hierarchical"})
    traces = traces.loc[traces.model.eq("separate_rate")]
    for history, coord, label in [("source", "open_logit", "source_ml"), ("source", "direct", "direct_ml"),
                                  ("current", "open_logit", "current_ml")]:
        g = traces[traces.history.eq(history) & traces.coordinates.eq(coord)]
        base = base.merge(g[MARKER + ["q", "reward"]].rename(columns={"q": label}),
                          how="left", on=MARKER + ["reward"], validate="many_to_one")
        expected = base.source if history == "source" else np.ones(len(base), bool)
        if not np.array_equal(base[label].notna(), expected):
            raise ValueError("Trajectory coverage mismatch")
    return base


def participant_tables(matched, spec):
    """Calculate each participant's samplewise coefficients, eligibility and two epoch selections."""
    values, points = [], []
    labels = ["source_ml", "direct_ml", "current_ml", "hierarchical"]
    columns = sample_columns(spec)
    for (s, baseline), g in matched.groupby(["participant_id", "baseline"]):
        clean = g[g.reward.eq(0) & g.complete]
        common = clean[labels].notna().all(axis=1)
        for label in labels:
            for selection, use in [("available", clean[label].notna()), ("matched", common)]:
                v = clean.loc[use, columns].to_numpy(float)
                x = clean.loc[use, label].to_numpy(float)
                key = dict(participant_id=s, baseline=baseline, estimator=label, selection=selection)
                for threshold in spec["minimum_trials"]:
                    result, r = coupling(x, v, threshold)
                    values.append(dict(**key, minimum=threshold, **result))
                    if threshold == min(spec["minimum_trials"]):
                        points.append({**key, **dict(zip([c.replace("uv_", "rho_") for c in columns], r))})
    return pd.DataFrame(values), pd.DataFrame(points)


def symptom_residual(stai, bdi):
    """Rowwise raw STAI residual after regression on intercept and total BDI, a subscore proxy."""
    x = np.asarray(bdi, float)
    y = np.asarray(stai, float)
    x = x - x.mean(axis=-1, keepdims=True)
    y = y - y.mean(axis=-1, keepdims=True)
    denom = (x*x).sum(axis=-1, keepdims=True)
    slope = np.divide((x*y).sum(axis=-1, keepdims=True), denom, out=np.full_like(denom, np.nan), where=denom > 0)
    residual = y - slope*x
    scale = np.max(np.abs(y), axis=-1, keepdims=True)
    return np.where(np.abs(residual).max(axis=-1, keepdims=True) <= 16*np.finfo(float).eps*scale, np.nan, residual)


def inference(group, outcome, proxy, spec):
    """Spearman, paired participant bootstrap and two-sided permutation of coupling across participants.

    The total-BDI regression is refitted in each bootstrap resample of the elevated group before undefined
    coupling is masked. Permutations (``permutation_seed``) hold the symptom vector fixed; p = (extreme + 1) /
    (draws + 1). The hierarchy is conditional on its fit.
    """
    from fbeeg.stats import bootstrap_indices, pearson_rows, percentile_interval

    y = group[outcome].to_numpy(float)
    stai = group.STAI.to_numpy(float)
    bdi = group.BDI.to_numpy(float)
    x = symptom_residual(stai, bdi) if proxy else stai
    valid = np.isfinite(x) & np.isfinite(y)
    n = int(valid.sum())
    draws = spec["draws"]
    if n < 3 or min(np.unique(x[valid]).size, np.unique(y[valid]).size) < 2:
        return dict(n=n, rho=np.nan, n_valid=0, status="undefined")
    rho, p = spearmanr(x[valid], y[valid])
    idx = bootstrap_indices(len(y), draws, spec["bootstrap_seed"])
    xb = symptom_residual(stai[idx], bdi[idx]) if proxy else x[idx]
    yb = y[idx]
    # Preserve the entire symptom fit even when some couplings are undefined.
    # Group resamples by eligible size so each rank calculation uses complete pairs.
    mask = np.isfinite(xb) & np.isfinite(yb)
    counts = mask.sum(axis=1)
    boot = np.full(draws, np.nan)
    for size in np.unique(counts[counts >= 3]):
        take = counts == size
        a = xb[take][mask[take]].reshape(-1, size)
        b = yb[take][mask[take]].reshape(-1, size)
        boot[take] = pearson_rows(rankdata(a, axis=1), rankdata(b, axis=1))
    rng = np.random.default_rng(spec["permutation_seed"])
    a, b = rankdata(x[valid]), rankdata(y[valid])
    a -= a.mean()
    b -= b.mean()
    perm = rng.permuted(np.broadcast_to(b, (draws, n)), axis=1)
    extreme = int(np.count_nonzero(np.abs(perm @ a) >= abs(b @ a)))
    p_perm = (extreme + 1)/(draws + 1)
    return dict(n=n, rho=rho, p_asymptotic=p, status="ok", **percentile_interval(boot, spec["confidence"]),
                permutations=draws, extreme=extreme, p_permutation=p_perm, mcse=np.sqrt(p_perm*(1-p_perm)/draws))


def association_table(values, members, spec):
    """Elevated-group STAI associations with shared resampling streams across equivalent comparisons."""
    rows, cache = [], {}
    group = members[members.group.eq("elevated")].sort_values("participant_id")
    keys = ["baseline", "estimator", "selection", "minimum"]
    for labels, g in values.groupby(keys):
        data = group.merge(g, on="participant_id", validate="one_to_one")
        if len(data) != len(group):
            raise ValueError("Missing elevated participant")
        for outcome in ["mean_rho", "difference_rho"]:
            for proxy in (False, True):
                key = (proxy, data[outcome].to_numpy(float).tobytes())
                if key not in cache:
                    cache[key] = inference(data, outcome, proxy, spec)
                rows.append(dict(zip(keys, labels), outcome=outcome, symptom="total_bdi_residual" if proxy else "stai",
                                 trials=data.n.sum(), min_trials=data.n.min(),
                                 eligible_trials=data.loc[data[outcome].notna(), "n"].sum(), **cache[key]))
    return pd.DataFrame(rows)
