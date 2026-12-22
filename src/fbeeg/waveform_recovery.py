"""Recovery of finite-sample punishment rank coupling and native-Q slopes."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar, brentq
from scipy.stats import chi2, norm
from fbeeg.punishment import KEY, sample_columns


def empirical(root, spec):
    """Return matched code-baseline voltage and two native Q designs in chronological order."""
    base = root / "punishment_coupling"
    people = pd.read_csv(base / "membership.csv").query("group=='elevated'").sort_values("participant_id")
    data = pd.read_parquet(root / "punishment_transfer/trial_matches.parquet")
    wave = pd.read_parquet(base / "waveforms.parquet")
    frame = data.query("baseline=='code' and source and complete and reward==0").merge(
        wave.query("baseline=='code'")[KEY+sample_columns(spec)], on=KEY, validate="one_to_one")
    frames = dict(tuple(frame.sort_values(KEY).groupby("participant_id")))
    return people, [frames[s] for s in people.participant_id]


def reml(blocks, level):
    """Profile REML in the n_i - 1 dimensional centered subspaces using rank-one inverses.

    Columns are centered native Q, training order and voltage. The ratio of slope to residual variance is
    optimized with the residual variance profiled out; profile-likelihood intervals at ``level``.
    """
    gram = np.stack([z.T @ z for z in blocks])
    df = sum(len(z)-1 for z in blocks)-2
    cross = gram[:, :, :1] * gram[:, :1, :]
    scale = gram[:, 0, 0]
    def evaluate(ratio, variance=None):
        denom = 1+ratio*scale
        a = (gram-cross*(ratio/denom)[:, None, None]).sum(0)
        inv = np.linalg.inv(a[:2, :2])
        coef = inv @ a[:2, 2]
        rss = a[2, 2] - coef @ a[:2, 2]
        v = rss/df if variance is None else variance
        dev = df*np.log(v)+np.log(denom).sum()+np.linalg.slogdet(a[:2, :2])[1]+rss/v
        return dev, coef, inv*v, v

    def minimum(fn):
        ans = minimize_scalar(fn, bounds=(-30, 30), method="bounded")
        if not ans.success or ans.x > 29.99:
            raise RuntimeError("Variance optimization failed")
        return ans.fun, np.exp(ans.x)
    best, ratio = minimum(lambda t: evaluate(np.exp(t))[0])
    null = evaluate(0)[0]
    if null <= best + 1e-9:
        ratio, best = 0., null
    _, coef, cov, v = evaluate(ratio)
    cutoff = best+chi2.ppf(level, 1)
    se = np.sqrt(cov[0, 0])
    width = norm.ppf((1+level)/2)*se
    row = dict(df=df, mean=coef[0], mean_se=se, mean_lo=coef[0]-width, mean_hi=coef[0]+width,
               trend=coef[1], slope_sd=np.sqrt(v*ratio), residual_sd=np.sqrt(v), boundary=ratio==0,
               null_delta=null-best, deviance=best)
    for name in ["slope", "residual"]:
        def profile(sd):
            if name == "slope":
                return minimum(lambda t: evaluate(sd**2/np.exp(t), np.exp(t))[0])[0]-cutoff
            dev = minimum(lambda t: evaluate(np.exp(t), sd**2)[0])[0]
            return min(dev, evaluate(0, sd**2)[0])-cutoff
        lo = 0. if name == "slope" else 1e-4
        mid = row[name+"_sd"]
        hi = max(1., 2*mid)
        while profile(hi) < 0:
            hi *= 2
        row[name+"_lo"] = lo if profile(lo) <= 0 else brentq(profile, lo, mid)
        row[name+"_hi"] = brentq(profile, mid, hi)
    return row


def calibrate(frames, spec):
    """Sustained projection REML and equal-weight temporal correlations with RMS residual SDs."""
    blocks, correlations, rows = [], [], []
    for g in frames:
        y = g[sample_columns(spec)].to_numpy()
        x = g[["hierarchical","trial_number_phase"]].to_numpy(float)
        x -= x.mean(0)
        z = np.column_stack((x, y.mean(1)-y.mean()))
        blocks.append(z)
        design = np.column_stack((np.ones(len(x)), x))
        coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
        resid = y-design@coef
        correlations.append(np.corrcoef(resid.T))
        sd = np.sqrt(np.sum(resid**2)/(len(g)-rank)/y.shape[1])
        lag = np.corrcoef(resid[:-1].mean(1), resid[1:].mean(1))[0, 1]
        rows.append(dict(participant_id=g.participant_id.iloc[0], n=len(g), rank=rank, sd=sd, lag=lag))
    cfg = spec["recovery"]
    result = reml(blocks, cfg["confidence"])
    corr = np.mean(correlations, axis=0)
    eig, vec = np.linalg.eigh(corr)
    if eig.min() < -cfg["psd_tolerance"]:
        raise ValueError("Indefinite temporal correlation")
    factor = vec*np.sqrt(np.maximum(eig, 0))
    factor /= np.linalg.norm(factor, axis=1)[:, None]
    result.update(min_eig=eig.min(), clipped=int(sum(eig < 0)), max_change=np.max(abs(factor@factor.T-corr)))
    return result, pd.DataFrame(rows), factor


def profiles(n):
    """Unit RMS sustained and exactly antisymmetric linear modulation."""
    ramp = np.arange(n)-(n-1)/2
    return {"sustained": np.ones(n), "biphasic": ramp/np.sqrt(np.mean(ramp**2))}


def weights(q):
    """Midranks divided by their norm and the norm of untied response ranks."""
    from scipy.stats import rankdata
    n = len(q)
    r = rankdata(q)-(n+1)/2
    norm_r = np.linalg.norm(r)*np.sqrt(n*(n*n-1)/12)
    return r/norm_r if norm_r else np.full(n, np.nan)


def expectation(signal, w, slope_sd_ratio, profile):
    """Finite-trial E[rho] from P(Y_i>Y_j)-1/2 = erf((mu_i-mu_j)/(2 sigma))/2.

    Rows of w correspond to different estimators of the same voltage trials.
    With equal marginal variances symmetric profiles cancel pair by pair.
    """
    from scipy.special import erf
    ratios = np.atleast_1d(slope_sd_ratio)
    if np.array_equal(profile, -profile[::-1]):
        return np.zeros((len(ratios), len(w))) + 0*w.sum(axis=1)
    if not np.all(profile == 1):
        raise ValueError("Unsupported profile")
    i, j = np.triu_indices(len(signal), 1)
    delta = (signal[i]-signal[j])/2
    return erf(np.outer(ratios, delta)) @ (w[:, i]-w[:, j]).T / 2


def measure(voltage, w):
    """Mean pointwise trial Spearman correlations for draw × trial × sample voltages."""
    from scipy.stats import rankdata
    # Sort weights in voltage order. Continuous Gaussian responses are untied almost surely.
    order = voltage.argsort(axis=1)
    n = voltage.shape[1]
    values = np.take_along_axis(voltage, order, axis=1)
    if np.any(values[:, 1:] == values[:, :-1]):
        ranks = rankdata(voltage, axis=1)-(n+1)/2
        norm_y = np.linalg.norm(ranks, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            ranks *= (np.sqrt(n*(n*n-1)/12)/norm_y)[:, None, :]
        return ranks.mean(axis=2) @ w.T
    ranks = np.empty_like(voltage)
    np.put_along_axis(ranks, order, (np.arange(n)-(n-1)/2)[None, :, None], axis=1)
    return ranks.mean(axis=2) @ w.T


def metrics(beta, stai, reference, own, observed):
    """Draw-level across-participant metrics on common finite rows. Sign excludes zero targets."""
    from scipy.stats import rankdata
    from fbeeg.stats import pearson_rows
    refs = {"expected": reference, "slope": beta, "own": own, "observed": observed,
            "stai": np.broadcast_to(stai, beta.shape)}
    keep = np.logical_and.reduce([np.isfinite(v) for v in refs.values()])
    if not keep.all():
        rows = []
        for i, mask in enumerate(keep):
            if mask.sum() < 3:
                raise ValueError("Too few finite participants")
            rows.append(metrics(beta[i:i+1, mask], stai[mask], reference[i:i+1, mask],
                                own[i:i+1, mask], observed[i:i+1, mask]))
        return pd.concat(rows, ignore_index=True)
    errors = observed-reference
    result = dict(n=keep.sum(1), bias=errors.mean(1), rmse=np.sqrt((errors**2).mean(1)),
                  own_shift_rmse=np.sqrt(((own-reference)**2).mean(1)))
    for label in ["expected", "slope"]:
        target = refs[label]
        valid = target != 0
        denom = valid.sum(1)
        result[label+"_sign_n"] = denom
        result[label+"_sign"] = np.divide(((np.sign(target) == np.sign(observed)) & valid).sum(1),
                                          denom, out=np.full(len(beta), np.nan), where=denom > 0)
    for kind in ["pearson", "spearman"]:
        vals = refs if kind == "pearson" else {k: rankdata(v, axis=1) for k, v in refs.items()}
        for name in ["expected", "slope", "observed", "own"]:
            for other in (["observed", "stai"] if name in ("expected", "slope") else ["stai"]):
                x, y = vals[name], vals[other]
                r = pearson_rows(x, y)
                r[(np.ptp(x, axis=1)==0) | (np.ptp(y, axis=1)==0)] = np.nan
                result[f"{name}_{other}_{kind}"] = r
    return pd.DataFrame(result)


def simulate(task):
    """Generate paired empirical designs or one behavioural cluster using independent draw streams.

    Draws from ``default_rng([seed, design == 'exact', outer, start])``: slope normals first, then per participant
    the temporally correlated noise.
    """
    design, outer, start, count, predictors, stai, fit, scales, factor, cfg = task
    exact = design == "exact"
    labels = ["hierarchical", "transfer"] if exact else ["oracle", "refit"]
    rng = np.random.default_rng([cfg["seed"], int(exact), outer, start])
    slopes = {rho: fit["mean"] + fit["slope_sd"]*(rho*stai+np.sqrt(1-rho*rho)*z)
              for z in [rng.normal(size=(count,len(stai)))] for rho in cfg["symptom_correlations"]}
    shapes = profiles(len(factor))
    keys = [(rho, mult, name) for rho in slopes for mult in cfg["noise_sd_multipliers"] for name in cfg["profiles"]]
    arrays = {key: np.empty((2, count, len(stai), 2)) for key in keys}
    for i, (q, scale) in enumerate(zip(predictors, scales, strict=True)):
        w = np.stack([weights(v) for v in q])
        noise = rng.normal(size=(count,len(q[0]),len(factor))) @ factor.T
        for rho, mult, name in keys:
            h = shapes[name]
            sd = scale*mult
            beta = slopes[rho][:, i]
            target, estimate = arrays[rho, mult, name]
            for j in range(2 if exact else 1):
                use = slice(j, j+1) if exact else slice(None)
                signal = q[j] - q[j].mean()
                voltage = beta[:, None, None]*signal[None, :, None]*h + sd*noise
                estimate[:, i, use] = measure(voltage, w[use])
                target[:, i, use] = expectation(signal, w[use], beta/sd, h)
    parts = []
    for (rho, mult, name), (target, estimate) in arrays.items():
        for j, label in enumerate(labels):
            frame = metrics(slopes[rho], stai, target[:, :, j if exact else 0], target[:, :, j], estimate[:, :, j])
            parts.append(frame.assign(design=design, outer=outer, draw=start+np.arange(count), method=label,
                                      association=rho, noise=mult, profile=name))
    return pd.concat(parts, ignore_index=True)


def summarize(draws):
    """MC SE across independent exact draws or equally weighted outer behavioural means."""
    keys = ["design", "method", "association", "noise", "profile"]
    fields = draws.columns.difference(keys+["outer", "draw"])
    rows = []
    for key, g in draws.groupby(keys):
        units = g[fields] if key[0]=="exact" else g.groupby("outer")[fields].mean()
        for field in fields:
            rows.append(dict(zip(keys, key), metric=field, mean=units[field].mean(), mcse=units[field].sem(),
                             units=units[field].count(), valid=g[field].count(), undefined=g[field].isna().sum()))
    return pd.DataFrame(rows)
