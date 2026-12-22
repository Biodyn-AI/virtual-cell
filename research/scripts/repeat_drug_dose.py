"""Estimate a physically measured central-dose response from four neighboring concentrations."""

import argparse
import hashlib
import io
import sys
import numpy as np
from scipy.special import expit, logsumexp
from scipy.linalg import solve
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor


def interpolation(t, u):
    f = (t[:, 2] - t[:, 1]) / (t[:, 3] - t[:, 1])
    return u[:, 1] + f * (u[:, 2] - u[:, 1])


def hill_basis(t):
    center = np.repeat(np.linspace(-0.4, 1.4, 19), 6)
    slope = np.tile(np.array([2.0, 4.0, 7.0, 12.0, 22.0, 40.0]), 19)
    return expit((center[None, :, None] - t[:, None, :]) * slope[None, :, None])


def sigmoid_states(t, u, noise):
    h = hill_basis(t)
    hf = h[:, :, [0, 1, 3, 4]]
    # Fit the bottom and amplitude separately for each hypothesized midpoint and slope.
    # A weak prior on the upper asymptote regularizes series entirely below the transition.
    lower_precision = (noise / 0.65) ** 2
    upper_precision = (noise / 0.13) ** 2
    count = 4 + lower_precision + upper_precision
    total = hf.sum(2) + upper_precision
    total2 = (hf**2).sum(2) + upper_precision
    rhs_y = u.sum(1)[:, None] + upper_precision
    rhs_h = (hf * u[:, None]).sum(2) + upper_precision
    amplitude = np.clip(
        (rhs_h - total * rhs_y / count) / np.maximum(total2 - total**2 / count, 1e-8),
        0.0,
        1.7,
    )
    lower = (rhs_y - total * amplitude) / count
    prediction = lower + amplitude * h[:, :, 2]
    error = np.sum(
        (u[:, None] - lower[:, :, None] - amplitude[:, :, None] * hf) ** 2, axis=2
    )
    error += lower_precision * lower**2 + upper_precision * (lower + amplitude - 1) ** 2
    logw = -0.5 * error / (noise**2)
    return prediction, logw


def normalize(logw):
    return np.exp(logw - logsumexp(logw, axis=1, keepdims=True))


def cubic(t, u):
    a, b, c = np.diff(t[:, [0, 1, 3, 4]], axis=1).T
    p = (u[:, 1] - u[:, 0]) / a
    q = (u[:, 2] - u[:, 1]) / b
    r = (u[:, 3] - u[:, 2]) / c

    def slope(a, b, p, q):
        w1 = 2 * b + a
        w2 = b + 2 * a
        good = p * q > 0
        out = np.zeros_like(p)
        out[good] = (w1[good] + w2[good]) / (w1[good] / p[good] + w2[good] / q[good])
        return out

    left = slope(a, b, p, q)
    right = slope(b, c, q, r)
    v = (t[:, 2] - t[:, 1]) / b
    return (
        (2 * v**3 - 3 * v**2 + 1) * u[:, 1]
        + (v**3 - 2 * v**2 + v) * b * left
        + (-2 * v**3 + 3 * v**2) * u[:, 2]
        + (v**3 - v**2) * b * right
    )


def source_prior(state, logw, y, site, drug, tr, q, noise):
    # A complete historical five-point series estimates which latent shapes commonly occur.
    full = normalize(logw[tr] - 0.5 * ((state[tr] - y[tr, None]) / noise) ** 2)
    global_prior = (full.sum(0) + 1) / (len(full) + full.shape[1])
    prior = np.tile(global_prior, (len(q), 1))
    siteonly = prior.copy()
    for s in np.unique(site[q]):
        intra = site[tr] == s
        prior_site = (full[intra].sum(0) + 30 * global_prior) / (np.sum(intra) + 30)
        here = site[q] == s
        siteonly[here] = prior_site
        for g in np.unique(drug[q][here]):
            bydrug = drug[tr] == g
            local = bydrug & intra
            drug_prior = (full[bydrug].sum(0) + 14 * global_prior) / (
                np.sum(bydrug) + 14
            )
            prior[here & (drug[q] == g)] = (
                full[local].sum(0) + 8 * drug_prior + 8 * prior_site
            ) / (np.sum(local) + 16)
    return tuple(
        np.sum(state[q] * normalize(logw[q] + np.log(np.maximum(a, 1e-12))), axis=1)
        for a in (siteonly, prior)
    )


def unit_weights(families):
    _, index, counts = np.unique(families, return_inverse=True, return_counts=True)
    wt = 1.0 / counts[index]
    return wt / wt.sum()


def solve_mix(matrix, y, family):
    p = matrix.shape[1]
    initial = np.ones(p) / p
    residual = matrix - y[:, None]
    mass = unit_weights(family)

    def score(w):
        e = residual @ w
        smooth = np.sqrt(e**2 + 1e-6)
        return (
            mass @ smooth + 0.00018 * np.mean((w - initial) ** 2),
            residual.T @ (mass * e / smooth) + 0.00036 * (w - initial) / p,
        )

    res = minimize(
        score,
        initial,
        jac=True,
        method="SLSQP",
        constraints=[
            dict(type="eq", fun=lambda w: w.sum() - 1, jac=lambda w: np.ones_like(w))
        ],
        bounds=[(0, 1)] * p,
        options={"maxiter": 160, "ftol": 1e-10},
    )
    if not res.success:
        raise ValueError(res.message)
    w = np.maximum(res.x, 0)
    return w / w.sum()


def build_features(d):
    doses = d["concentrations_log10"]
    u = d["neighbors"]
    span = doses[:, -1] - doses[:, 0]
    t = (doses - doses[:, :1]) / span[:, None]
    lin = interpolation(t, u)
    logit = np.log(np.clip(u, 0.01, 0.99) / (1 - np.clip(u, 0.01, 0.99)))
    states = {noise: sigmoid_states(t, u, noise) for noise in (0.045, 0.10, 0.18)}
    basic = {
        "log_linear": lin,
        "pchip": cubic(t, u),
        "logit_interpolation": expit(interpolation(t, logit)),
        "adjacent_median": np.median(u[:, 1:3], axis=1),
    }
    for noise, (pred, logw) in states.items():
        basic[f"hill_fit_{noise}"] = pred[np.arange(len(u)), logw.argmax(1)]
        basic[f"hill_mean_{noise}"] = (pred * normalize(logw)).sum(1)
    varying = np.c_[
        u,
        np.diff(u, axis=1),
        span,
        doses[:, 2],
        lin,
        basic["pchip"] - lin,
        basic["hill_mean_0.045"] - lin,
        basic["hill_mean_0.1"] - lin,
        np.maximum(0, u[:, 0] - u[:, -1]),
        (u[:, 0] - u[:, -1]) * (lin - 0.5),
        t[:, 1:4],
    ]
    return lin, states, basic, varying


def neighbors(x, y, tr, q, site, drug):
    models = {name: np.zeros(len(q)) for name in ("knn_global", "knn_site", "knn_drug")}
    # Three nested estimates; the chemical-specific one partially pools with similar curves across the site.
    for name in models:
        if name == "knn_global":
            groups = np.zeros(len(y), dtype=int)
        elif name == "knn_site":
            groups = site
        else:
            groups = np.array([s + "/" + g for s, g in zip(site, drug)])
        for label in np.unique(groups[q]):
            train = tr[groups[tr] == label]
            query = q[groups[q] == label]
            j = np.flatnonzero(groups[q] == label)
            if len(train) < 3:
                models[name][j] = models["knn_site"][j]
                continue
            n = min(len(train), 32)
            dist, index = cKDTree(x[train]).query(x[query], k=n)
            w = 1 / (0.4 + dist) ** 2
            estimate = np.sum(w * y[train][index], axis=1) / np.sum(w, axis=1)
            if name == "knn_drug":
                estimate = (n * estimate + 10 * models["knn_site"][j]) / (n + 10)
            models[name][j] = estimate
    return models


def bank(d, features, tr, q):
    y = d["target_train"]
    site = d["site"]
    drug = d["drug"]
    lin, states, basic, z = features
    preds = {k: v[q] for k, v in basic.items()}
    target = y - lin
    numeric = (z - np.mean(z[tr], axis=0)) / np.maximum(np.std(z[tr], axis=0), 0.035)
    numeric = np.clip(numeric, -8, 8)
    flags = np.c_[
        site[:, None] == np.unique(site[tr]), drug[:, None] == np.unique(drug[tr])
    ]
    full = np.c_[numeric, flags]
    for lam in (2.0, 30.0):
        x = full[tr]
        offset = np.median(target[tr])
        gram = x.T @ x + lam * np.eye(x.shape[1])
        preds[f"ridge_{lam}"] = (
            lin[q]
            + offset
            + full[q] @ solve(gram, x.T @ (target[tr] - offset), assume_a="pos")
        )
    empirical = neighbors(numeric[:, [0, 1, 2, 3, 7, 8, 9]], target, tr, q, site, drug)
    for k, v in empirical.items():
        preds[k] = lin[q] + v
    for noise, (state, logw) in states.items():
        gs, cs = source_prior(state, logw, y, site, drug, tr, q, noise)
        preds[f"site_hill_{noise}"] = gs
        preds[f"chemical_hill_{noise}"] = cs
    for leaf in (5, 20):
        forest = ExtraTreesRegressor(
            n_estimators=90,
            min_samples_leaf=leaf,
            max_features=0.8,
            n_jobs=1,
            random_state=63001,
        )
        preds[f"trees_{leaf}"] = lin[q] + forest.fit(full[tr], target[tr]).predict(
            full[q]
        )
    boost = HistGradientBoostingRegressor(
        max_iter=100,
        max_leaf_nodes=12,
        min_samples_leaf=20,
        l2_regularization=2,
        random_state=984,
    )
    preds["boosted_residual"] = lin[q] + boost.fit(full[tr], target[tr]).predict(
        full[q]
    )
    # Learn how much of a historical compound's interpolation bias survives in its current cell.
    # Similar response shapes encode assay floor, dynamic range, and local curvature.
    for noise, (state, logw) in states.items():
        lo, individual = source_prior(
            state, logw, y, site, drug, tr, np.arange(len(y)), noise
        )
        residual = y - individual
        advanced = neighbors(
            numeric[:, [0, 1, 2, 3, 7, 8, 9]], residual, tr, q, site, drug
        )
        preds[f"chemical_hill_residual_{noise}"] = individual[q] + advanced["knn_drug"]
    return preds


def forecast(d):
    tr = np.flatnonzero(d["training"])
    q = np.flatnonzero(~d["training"])
    groups = d["family"]
    site = d["site"]
    y = d["target_train"]
    features = build_features(d)
    f = np.array(
        [int(hashlib.sha256(v.encode()).hexdigest()[:10], 16) % 4 for v in groups[tr]]
    )
    cv = {}
    for i in range(4):
        estimates = bank(d, features, tr[f != i], tr[f == i])
        for k, v in estimates.items():
            cv.setdefault(k, np.full(len(y), np.nan))[tr[f == i]] = v
    predictions = bank(d, features, tr, q)
    base = list(predictions)
    general = [k for k in base if not k.startswith("chemical_hill")]
    for methods, label in ((general, "conventional_stack"), (base, "shaped_stack")):
        hist = np.column_stack([cv[k][tr] for k in methods])
        query = np.column_stack([predictions[k] for k in methods])
        global_w = solve_mix(hist, y[tr], groups[tr])
        estimate = np.zeros(len(q))
        best = np.zeros(len(q))
        equal = np.zeros(len(q))
        for s in np.unique(site[q]):
            prior = site[tr] == s
            test = site[q] == s
            per = solve_mix(hist[prior], y[tr][prior], groups[tr][prior])
            n = len(np.unique(groups[tr][prior]))
            w = (n * per + 20 * global_w) / (n + 20)
            estimate[test] = query[test] @ w
            loss = unit_weights(groups[tr][prior]) @ abs(
                hist[prior] - y[tr][prior, None]
            )
            order = np.argsort(loss)
            best[test] = query[test, order[0]]
            equal[test] = query[test][:, order[:3]].mean(1)
        predictions[label] = estimate
        predictions[label + "_choice"] = best
        predictions[label + "_top3"] = equal
    predictions["equal_specialized"] = 0.5 * (
        predictions["conventional_stack"] + predictions["chemical_hill_residual_0.1"]
    )
    return dict(
        names=np.array(list(predictions)),
        values=np.array(list(predictions.values()), dtype="f4"),
        families=groups[q],
        sites=site[q],
        drugs=d["drug"][q],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs")
    p.add_argument("output")
    a = p.parse_args()
    with np.load(
        io.BytesIO(sys.stdin.buffer.read()) if a.inputs == "-" else a.inputs
    ) as f:
        d = dict(f)
    values = forecast(d)
    if a.output == "-":
        stream = io.BytesIO()
        np.savez_compressed(stream, **values)
        sys.stdout.buffer.write(stream.getvalue())
    else:
        np.savez_compressed(a.output, **values)
