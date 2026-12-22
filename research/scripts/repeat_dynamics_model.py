"""Probability of a human cell dividing, conditional on its age and the observed sister history."""

from functools import partial
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import ndtr, ndtri, log_ndtr
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from repeat_dynamics_data import visits

NODES = (np.arange(32) + 0.5) / 32


def clock_probability(cdf, age, sister, rho, horizon=6.0):
    age = np.asarray(age)
    sister = np.asarray(sister)
    za = ndtri(np.clip(cdf(age), 1e-6, 1 - 1e-6))
    zb = ndtri(np.clip(cdf(age + horizon), 1e-6, 1 - 1e-6))
    p = np.zeros(len(age))
    conditional_sd = np.sqrt(1 - rho * rho)
    for seen in (False, True):
        take = np.isfinite(sister) == seen
        if not take.any():
            continue
        if seen:
            z = ndtri(np.clip(cdf(sister[take]), 1e-6, 1 - 1e-6))[:, None]
        else:
            a = ndtr(za[take])[:, None]
            z = ndtri(a + (1 - a) * NODES)
        prob_a = ndtr((rho * z - za[take, None]) / conditional_sd).mean(1)
        prob_b = ndtr((rho * z - zb[take, None]) / conditional_sd).mean(1)
        p[take] = 1 - prob_b / np.maximum(prob_a, 1e-12)
    return np.clip(p, 0, 1)


def marginal_fit(pairs):
    times = np.r_[pairs[:, 0], pairs[:, 2]]
    observed = np.r_[pairs[:, 1], pairs[:, 3]].astype(bool)
    keep = times > 0
    t = times[keep]
    seen = observed[keep]
    logs = np.log(t)

    def score(params):
        loc, sd = params
        z = (logs - loc) / sd
        return float(np.mean(np.where(seen, 0.5 * z * z + np.log(sd), -log_ndtr(-z))))

    pars = minimize(
        score,
        [np.log(22), 0.35],
        bounds=[(np.log(6), np.log(130)), (0.12, 1.3)],
        method="L-BFGS-B",
    ).x
    durations = np.unique(t)
    ordered = np.sort(t)
    risk = len(t) - np.searchsorted(ordered, durations)
    deaths = np.bincount(np.searchsorted(durations, t[seen]), minlength=len(durations))
    empirical = 1 - np.cumprod(1 - deaths / risk)

    def cdf(x, mix):
        x = np.asarray(x)
        normal = ndtr((np.log(np.maximum(x, 1e-5)) - pars[0]) / pars[1])
        return (1 - mix) * normal + mix * np.interp(
            x, np.r_[0, durations], np.r_[0, empirical]
        )

    return cdf, np.exp(pars[0])


def fit_rho(cdf, pairs):
    # A finite end without division censors that sister. Pairs with both ends
    # censored constrain the upper-tail survival together.
    v = np.clip(cdf(pairs[:, [0, 2]]), 0.002, 0.998)
    z = ndtri(v)
    e = pairs[:, [1, 3]].astype(bool)

    def loss(r):
        total = 0.0
        sd = np.sqrt(1 - r * r)
        both = e.all(axis=1)
        z1, z2 = z[both].T
        total += np.sum(
            -np.log(sd)
            + 0.5 * (z1 * z1 + z2 * z2)
            - 0.5 * (z1 * z1 + z2 * z2 - 2 * r * z1 * z2) / (sd * sd)
        )
        for i, j in ((0, 1), (1, 0)):
            take = e[:, i] & ~e[:, j]
            total += log_ndtr((r * z[take, i] - z[take, j]) / sd).sum()
        take = ~e.any(axis=1)
        z1, z2 = z[take].T
        if len(z1):
            u = v[take, 1, None] + (1 - v[take, 1, None]) * NODES
            total += np.log(
                np.maximum(
                    (1 - v[take, 1]) * ndtr((r * ndtri(u) - z1[:, None]) / sd).mean(1),
                    1e-12,
                )
            ).sum()
        return -total

    return float(minimize_scalar(loss, bounds=(0, 0.95), method="bounded").x)


def make_clock(pairs, prior=None):
    cdf, median = marginal_fit(pairs)
    # Large microscopy datasets contain many censored rows. Cap likelihood work
    # deterministically while keeping both sisters from a pair together.
    sampled = (
        pairs
        if len(pairs) <= 3500
        else pairs[
            np.random.default_rng(20261206).choice(len(pairs), 3500, replace=False)
        ]
    )
    r = fit_rho(partial(cdf, mix=0.5), sampled)
    if prior is not None:
        n = (sampled[:, 1] * sampled[:, 3]).sum()
        r = (r * n + prior * 12) / (n + 12)
    return cdf, median, r


def inputs(pairs):
    x, y, index = visits(pairs)
    valid = np.isfinite(y)
    return x[valid], y[valid], index[valid, 0]


def direct_features(x, clock):
    cdf, median, _ = clock
    age, sis = x.T
    valid = np.isfinite(sis)
    b = np.where(valid, sis, age)
    norm_age = age / median
    lag = (age - b) / median
    u0 = cdf(age, 0.5)
    u1 = cdf(age + 6, 0.5)
    return np.column_stack(
        (
            norm_age,
            norm_age**2,
            lag,
            lag**2,
            valid,
            b / median,
            u0,
            u1,
            cdf(b, 0.5),
            6 / np.full(len(age), median),
            age / 24,
        )
    )


def clock_bank(x, clock):
    cdf, _, r = clock
    a, s = x.T
    out = {
        f"clock_{w}": clock_probability(partial(cdf, mix=w), a, s, r)
        for w in (0.0, 0.5, 0.9)
    }
    out["age_only"] = clock_probability(partial(cdf, mix=0.5), a, s, 0.0)
    out["fixed_correlation"] = clock_probability(partial(cdf, mix=0.5), a, s, 0.55)
    return out


def direct_bank(train, query, weights):
    x, y = train
    w = weights / weights.mean()
    scaler = StandardScaler().fit(x, sample_weight=w)
    z, q = scaler.transform(x), scaler.transform(query)
    out = {}
    for c in (0.05, 1):
        m = LogisticRegression(C=c, max_iter=400).fit(z, y, sample_weight=w)
        out[f"logistic_{c}"] = m.predict_proba(q)[:, 1]
    for leaf in (12, 45):
        m = ExtraTreesClassifier(
            n_estimators=64,
            min_samples_leaf=leaf,
            max_features=0.8,
            random_state=112,
            n_jobs=1,
        ).fit(z, y, sample_weight=w)
        out[f"trees_{leaf}"] = m.predict_proba(q)[:, 1]
    m = HistGradientBoostingClassifier(
        max_iter=70,
        max_leaf_nodes=15,
        min_samples_leaf=35,
        l2_regularization=1,
        random_state=112,
    ).fit(z, y, sample_weight=w)
    out["boosted"] = m.predict_proba(q)[:, 1]
    for k in (32, 128):
        finder = NearestNeighbors(n_neighbors=min(k, len(y))).fit(z[:, [0, 2, 4, 5, 9]])
        _, ii = finder.kneighbors(q[:, [0, 2, 4, 5, 9]])
        out[f"neighbor_{k}"] = (y[ii] * w[ii]).sum(1) / w[ii].sum(1)
    return out


def produce(sources, cal, query):
    source_clocks = [make_clock(p) for _, p in sources]
    prior = np.mean([c[2] for c in source_clocks])
    local_clock = make_clock(cal[1], prior)
    xq = direct_features(query, local_clock)
    blocks = []
    ys = []
    weights = []
    for (groups, pairs), clock in zip([*sources, cal], [*source_clocks, local_clock]):
        x, y, ii = inputs(pairs)
        group = groups[ii]
        if len(y) > 18000:
            keep = np.random.default_rng(529).choice(len(y), 18000, replace=False)
            x, y, group = x[keep], y[keep], group[keep]
        f = direct_features(x, clock)
        _, ix, num = np.unique(group, return_inverse=True, return_counts=True)
        w = 1 / num[ix]
        blocks.append(f)
        ys.append(y)
        weights.append(w / w.sum())
    pool_w = np.concatenate([v / len(sources) for v in weights[:-1]] + [weights[-1]])
    out = clock_bank(query, local_clock)
    for label, xx, yy, ww in [
        ("pooled", np.vstack(blocks), np.concatenate(ys), pool_w),
        ("local", blocks[-1], ys[-1], weights[-1]),
    ]:
        if len(np.unique(yy)) < 2:
            raise ValueError("Insufficient calibration events")
        out.update(
            {label + "_" + k: v for k, v in direct_bank((xx, yy), xq, ww).items()}
        )
    return out
