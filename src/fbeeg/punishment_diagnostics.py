"""Within-punishment support, rank coupling and fidelity for full learning histories."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from fbeeg import punishment as p, reliability, stats, time_frequency
from fbeeg.eeg_preprocessing import read_retained_epochs

PID = "participant_id"
ORDER = "trial_number_phase"
FITS = ["source_ml", "nested", "transfer", "hierarchical"]
METRICS = ["pearson", "spearman", "partial_pearson", "partial_spearman"]


def centered(x):
    """Center columns and preserve exact constants as zeros, including sub-unit predictor scales."""
    a = np.asarray(x, float)
    return np.where(np.ptp(a, axis=0) == 0, 0., a - a.mean(axis=0))


def residual(x, time):
    """Project centered columns off a centered trial covariate, guarding exact collinearity."""
    z = centered(time)
    a = centered(x)
    if not np.any(z):
        return np.full_like(a, np.nan)
    r = a - np.multiply.outer(z, (z @ a)/(z @ z))
    zero = np.linalg.norm(r, axis=0) <= 32*np.finfo(float).eps*np.linalg.norm(a, axis=0)
    return np.where(zero, 0., r)


def corr(x, y):
    """Correlations of centered columns, returning NaN for a degenerate vector."""
    denom = np.linalg.norm(x, axis=0)*np.linalg.norm(y, axis=0)
    return np.divide(np.sum(x*y, axis=0), denom, where=denom > 0,
                     out=np.full(np.shape(denom), np.nan))


def support(q, order, spec):
    """Size, scale, ties and rank trend of pre-update Q among punishments."""
    q = np.asarray(q, float)
    if not np.isfinite(q).all() or not len(q):
        raise ValueError("Expected finite Q values")
    counts = np.unique(q, return_counts=True)[1]
    low, tiny = spec["support_sd"]
    constant = len(counts) == 1
    sd = (0. if constant else q.std(ddof=1)) if len(q) > 1 else np.nan
    return dict(n=len(q), sd=sd, span=np.ptp(q), iqr=np.subtract(*np.percentile(q, [75, 25])),
                distinct=len(counts), ties=len(q)-len(counts), tied_observations=counts[counts > 1].sum(),
                constant=constant, low=not constant and sd <= low, tiny=not constant and sd <= tiny,
                order_rho=float(corr(centered(rankdata(q)), centered(rankdata(order)))))


def fidelity(q, fitted, order, spec):
    """Raw and rank trajectory correlations, with optional linear or rank trial trend removed."""
    a = np.column_stack((q, fitted))
    ans = {}
    for rank, name in [(False, "pearson"), (True, "spearman")]:
        x, z = (rankdata(a, axis=0), rankdata(order)) if rank else (a, order)
        for adjust in [False, True]:
            threshold = spec["partial_minimum"] if adjust else min(spec["minimum_trials"])
            v = residual(x, z) if adjust else centered(x)
            ans[("partial_" if adjust else "") + name] = float(corr(*v.T)) if len(a) >= threshold else np.nan
    for label, values in [("true", q), ("refit", fitted)]:
        ans.update({label+"_"+k: v for k, v in support(values, order, spec).items()})
    return ans


def repetition(task):
    """Read simulated punishments with training indices from the full pre-rejection choice ledger."""
    number, path, training, spec = task
    sim = pd.read_csv(path, float_precision="round_trip")
    merged = sim.merge(training, on=[PID, "trial"], validate="one_to_one")
    if len(merged) != len(sim) or len(merged) != len(training):
        raise ValueError("Simulated trial ledger mismatch")
    rows = []
    for pid, g in merged.groupby(PID):
        neg = g[g.valence == 1]
        if (neg[["true_pe", "refit_pe"]] > 0).any().any():
            raise ValueError("Inconsistent punishment signs")
        values = fidelity(-neg.true_pe.to_numpy(), -neg.refit_pe.to_numpy(), neg[ORDER].to_numpy(), spec)
        rows.append(dict(participant_id=pid, repetition=number, **values))
    return pd.DataFrame(rows)


def cohorts(rows):
    """Include all EEG participants in the full cohort, even when symptoms are missing."""
    yield "all", rows
    for label in ["low", "elevated"]:
        yield label, rows[rows.group.eq(label)]


def summarize_fidelity(rows):
    """Summarize within each repetition first, then compute means and MC SE across repetitions."""
    parts = []
    for number, frame in rows.groupby("repetition"):
        for label, g in cohorts(frame):
            result = dict(repetition=number, cohort=label, participants=len(g))
            for name in METRICS:
                y = g[name]
                result.update({name+"_median": y.median(), name+"_valid": y.count(),
                               name+"_negative": (y < 0).sum(), name+"_undefined": y.isna().sum()})
            for col in g.filter(regex="^(true|refit)_"):
                result[col] = g[col].sum() if g[col].dtype == bool else g[col].median()
                if col.endswith("_ties"):
                    result[col+"_present"] = g[col].gt(0).sum()
            parts.append(result)
    summaries = pd.DataFrame(parts)
    means = []
    for label, g in summaries.groupby("cohort"):
        for k in g.columns.difference(["cohort", "repetition"]):
            v = g[k].dropna()
            means.append(dict(cohort=label, measure=k, valid_repetitions=len(v), mean=v.mean(),
                              mcse=v.sem(), minimum=v.min(), maximum=v.max()))
    return summaries, pd.DataFrame(means)


def source_grid(analysis):
    """Return the one-based STEP3b frequency indices and STEP2 wavelet scales."""
    grid = analysis["timefreq"]["grid"]
    spec = analysis["punishment_coupling"]
    all_f, all_c = time_frequency.frequency_grid(dict(grid, band_hz=[0., np.inf]))
    lo, hi = spec["theta_indices"]
    idx = np.arange(lo, hi+1)
    f, c = all_f[idx-1], all_c[idx-1]
    return pd.DataFrame(dict(index=idx, hz=f, cycles=c, sigma_s=c/(2*np.pi*f)))


def concatenated_power(data, analysis):
    """STEP2 linear convolution of contiguous FCz epoch rows with unnormalized complex Morlet kernels.

    Return raw squared magnitudes over the inclusive target window and a conservative bound on
    the contribution of neighbouring epochs relative to the smallest observed coefficient.
    """
    spec = analysis["punishment_coupling"]
    fs = analysis["preprocessing"]["ds003474"]["sampling_frequency_hz"]
    half = int(spec["wavelet_half_s"]*fs)
    if data.shape[1] != 2*half or not np.isfinite(data).all():
        raise ValueError("Expected finite, half-open feedback epochs")
    lo, hi = np.rint(np.asarray(analysis["timefreq"]["fcz_theta"]["window_s"])*fs).astype(int)
    t = np.arange(-half, half+1)/fs
    length = data.size + 2*half
    fft_size = 1 << (length-1).bit_length()
    signal = np.fft.fft(data.ravel(), fft_size)
    power, bounds = [], []
    for row in source_grid(analysis).itertuples():
        kernel = np.exp(2j*np.pi*row.hz*t) * np.exp(-.5*(t/row.sigma_s)**2)
        result = np.fft.ifft(signal*np.fft.fft(kernel, fft_size))
        amplitude = np.abs(result[half:half+data.size].reshape(data.shape)[:, half+lo:half+hi+1])
        if not np.isfinite(amplitude).all() or amplitude.min() <= 0:
            raise ValueError("Invalid wavelet amplitudes")
        power.append(amplitude**2)
        # At the last sample the first value from the next epoch is half-hi samples away.
        tail = np.abs(kernel[:hi+1]).sum() * np.max(np.abs(data))
        bounds.append(dict(index=row.index, tail_bound=tail, min_amplitude=amplitude.min(),
                           relative_bound=tail/amplitude.min()))
    return np.stack(power, axis=1), pd.DataFrame(bounds)


def marker_values(q, order, y, adjust, spec):
    """Average pointwise Spearman or partial Spearman over columns for all fitted predictors."""
    minimum = spec["partial_minimum"] if adjust else min(spec["minimum_trials"])
    if len(q) < minimum:
        return np.full(q.shape[1], np.nan), np.full(q.shape[1], y.shape[1])
    a, b = rankdata(q, axis=0), rankdata(y, axis=0)
    if adjust:
        z = rankdata(order)
        a, b = residual(a, z), residual(b, z)
    else:
        a, b = centered(a), centered(b)
    den = np.outer(np.linalg.norm(a, axis=0), np.linalg.norm(b, axis=0))
    r = np.divide(a.T @ b, den, out=np.full_like(den, np.nan), where=den > 0)
    return r.mean(axis=1), np.isnan(r).sum(axis=1)


def empirical_task(task):
    """Convolve all retained epochs before selecting matched punishment trials and their halves."""
    path, dropout, g, analysis = task
    spec = analysis["punishment_coupling"]
    s = g[PID].iloc[0]
    epochs = read_retained_epochs(path, dropout).pick([analysis["erp"]["channel"]])
    order = epochs.metadata[ORDER].to_numpy(int)
    if not np.all(np.diff(order) > 0) or np.any(epochs.times[[0, -1]] != [-2., 2.]):
        raise ValueError("Unexpected epoch order or extent")
    if epochs.info["sfreq"] != analysis["preprocessing"]["ds003474"]["sampling_frequency_hz"]:
        raise ValueError("Sampling frequency mismatch")
    data = epochs.get_data(copy=True)[:, 0, :-1]*1e6
    power, bounds = concatenated_power(data, analysis)
    g = reliability.split_half_assignments(g, [PID, ORDER]).reset_index(drop=True)
    loc = pd.Index(order).get_indexer(g[ORDER])
    if (loc < 0).any():
        raise ValueError("Missing epoch key")
    v = g[p.sample_columns(spec)].to_numpy()
    matrices = dict(erp=v, adjusted=v, paper=g.filter(regex="^paper_uv_").to_numpy(),
                    difference=v[:, -1:] - v[:, :1], scalar=g[["fcz_theta_pooled_db"]].to_numpy(),
                    tf=power[loc].reshape(len(g), -1))
    portions = {"whole": np.ones(len(g), bool)}
    for scheme, halves in analysis["reliability"]["split_schemes"].items():
        for half in halves:
            portions[half] = g[scheme+"_half"].eq(half).to_numpy(bool)
    summaries, features = [], []
    for half, use in portions.items():
        q, time = g.loc[use, FITS].to_numpy(), g.loc[use, ORDER].to_numpy()
        for j, fit in enumerate(FITS):
            key = dict(participant_id=s, estimator=fit, half=half)
            summaries.append(dict(**key, **support(q[:, j], time, spec)))
        for name, y in matrices.items():
            r, missing = marker_values(q, time, y[use], name == "adjusted", spec)
            for fit, value, bad in zip(FITS, r, missing):
                features.append(dict(participant_id=s, estimator=fit, half=half, marker=name,
                                     n=len(time), coupling=value, undefined_points=bad))
    return pd.DataFrame(summaries), pd.DataFrame(features), bounds.assign(participant_id=s)


def summarize_support(data):
    """Participant medians, counts and denominators by fitting method, cohort and portion."""
    summaries = []
    for (fit, half), frame in data.groupby(["estimator", "half"]):
        for label, g in cohorts(frame):
            row = dict(cohort=label, estimator=fit, half=half, participants=len(g), trials=g.n.sum(),
                       min_n=g.n.min(), max_n=g.n.max(), with_ties=g.ties.gt(0).sum(),
                       trend_undefined=g.order_rho.isna().sum())
            for col in ["n", "sd", "span", "iqr", "distinct", "ties", "tied_observations", "order_rho"]:
                row[col] = g[col].median()
            for col in ["constant", "low", "tiny"]:
                row[col] = g[col].sum()
            summaries.append(row)
    return pd.DataFrame(summaries)


def reliability_intervals(x, y, cfg):
    """Paired percentile bootstrap with midranks recomputed inside each participant resample."""
    tol = cfg["spearman_brown_tolerance"]
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return dict(status="undefined")
    estimates = reliability.reliability_statistics(x, y, tol)
    ix = stats.bootstrap_indices(len(x), cfg["bootstrap_replicates"], cfg["bootstrap_seed"],
                                 cfg["bootstrap_index_dtype"])
    a, b = x[ix], y[ix]
    result = dict(status="ok", draws=len(ix))
    for key, raw in [("pearson", stats.pearson_rows(a, b)),
                     ("spearman", stats.pearson_rows(rankdata(a, axis=1), rankdata(b, axis=1)))]:
        for name, code, distribution in [(key+"_raw", key+"_r", raw),
                                          (key, "spearman_brown_"+key, stats.spearman_brown(raw, tol))]:
            ci = stats.percentile_interval(distribution, cfg["confidence_level"])
            if ci["valid_fraction"] < cfg["minimum_valid_fraction"]:
                raise ValueError("Insufficient valid bootstrap draws")
            result[name] = estimates[code]
            result.update({name+"_"+field: ci[field] for field in ("lower", "upper", "n_valid", "n_invalid")})
    result["gap_above_point_one"] = abs(result["pearson"] - result["spearman"]) > .1
    return result


def summarize_marker(task):
    """Participant-paired reliability and raw and total-BDI-residual STAI associations for one measure."""
    data, people, analysis = task
    cfg = analysis["reliability"]
    spec = analysis["punishment_coupling"]
    marker = data.marker.iloc[0]
    key = dict(marker=marker, estimator=data.estimator.iloc[0])
    wide = data.pivot(index=PID, columns="half", values="coupling")
    counts = data.pivot(index=PID, columns="half", values="n")
    wide = wide.join(people.set_index(PID)[["group", "STAI", "BDI"]]).sort_index()
    half_min = spec["partial_minimum"] if marker == "adjusted" else min(spec["minimum_trials"])
    cutoff = max(spec["minimum_trials"])
    results, associations = [], []
    for threshold in [half_min, cutoff]:
        sub = wide[wide.group.eq("elevated")].copy()
        sub.loc[counts.whole.reindex(sub.index) < threshold, "whole"] = np.nan
        for proxy in [False, True]:
            associations.append(dict(**key, minimum=threshold, symptom="total_bdi_residual" if proxy else "stai",
                                     trials=counts.whole.loc[sub.index[sub.whole.notna()]].sum(),
                                     **p.inference(sub, "whole", proxy, spec)))
    for label, group in cohorts(wide):
        ns = counts.loc[group.index]
        for scheme, (first, second) in cfg["split_schemes"].items():
            cache = {}
            for rule, full_min, each in [("primary", half_min, half_min), ("overall", cutoff, half_min),
                                          ("per_half", cutoff, cutoff)]:
                enough = (ns.whole >= full_min) & (ns[first] >= each) & (ns[second] >= each)
                valid = enough & group[[first, second]].notna().all(axis=1)
                g = group.loc[valid]
                trials = ns.loc[valid]
                sample = tuple(g.index)
                if sample not in cache:
                    cache[sample] = reliability_intervals(g[first].to_numpy(), g[second].to_numpy(), cfg)
                results.append(dict(**key, cohort=label, scheme=scheme, rule=rule, minimum_overall=full_min,
                                    minimum_each=each, total=len(group), n=len(g), too_few=(~enough).sum(),
                                    undefined=(enough & ~valid).sum(), undefined_first=group.loc[enough, first].isna().sum(),
                                    undefined_second=group.loc[enough, second].isna().sum(),
                                    whole_trials=trials.whole.sum(), trials_per_half=trials[first].sum(),
                                    omitted=(trials.whole % 2).sum(), min_half=trials[first].min(),
                                    median_half=trials[first].median(), max_half=trials[first].max(),
                                    sd_whole=g.whole.std(), sd_first=g[first].std(), sd_second=g[second].std(),
                                    **cache[sample]))
    return pd.DataFrame(results), pd.DataFrame(associations)
