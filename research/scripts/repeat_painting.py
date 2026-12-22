"""Reconstruct drug-induced U2OS morphology at a new acquisition laboratory."""

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge


def standard(x):
    center = np.median(x, axis=0)
    scale = np.maximum(0.15, np.median(abs(x - center), axis=0) * 1.4826)
    return center, scale


def diag_fit(x, y):
    # Slopes for each feature incorporate mostly matching compounds. Saturating large
    # residuals prevents a single very active compound from calibrating an entire source.
    center, scale = standard(x)
    target, _ = standard(y)
    xc = (x - center) / scale
    yc = y - target
    weights = np.ones_like(y)
    for _ in range(5):
        rate = ((weights * xc * yc).sum(0) + 2 * scale) / (
            (weights * xc * xc).sum(0) + 2
        )
        intercept = np.median(y - xc * rate, axis=0)
        resid = y - intercept - xc * rate
        width = np.maximum(0.12, np.median(abs(resid), axis=0))
        weights = 1 / np.maximum(1, abs(resid) / width)
    return center, scale, rate, intercept


def apply_diag(x, fit):
    center, scale, rate, b = fit
    return (x - center) / scale * rate + b


def robust_change(x, y, test, penalty):
    X = np.column_stack([np.ones(len(x)), x])
    T = np.column_stack([np.ones(len(test)), test])
    outputs = []
    for target in y.T:
        weights = np.ones(len(X))
        for _ in range(4):
            coef = np.linalg.solve(
                (X.T * weights) @ X + np.diag(np.r_[0.4, np.full(x.shape[1], penalty)]),
                (X.T * weights) @ target,
            )
            d = np.abs(X @ coef - target)
            weights = 1 / np.maximum(1, d / max(0.16, np.median(d)))
        outputs.append(T @ coef)
    return np.stack(outputs, axis=1)


def bank(x, y, c, xt, ct):
    sources, features = x.shape[1:]
    consensus = np.median(x, axis=1)
    cons_t = np.median(xt, axis=1)
    center, scale = standard(consensus)
    xc = np.clip((consensus - center) / scale, -12, 12)
    tc = np.clip((cons_t - center) / scale, -12, 12)
    full = x.reshape(len(x), -1)
    tt = xt.reshape(len(xt), -1)
    fc, fs = standard(full)
    full = np.clip((full - fc) / fs, -12, 12)
    tt = np.clip((tt - fc) / fs, -12, 12)
    pred = {
        "no_effect": np.zeros_like(cons_t),
        "mean_anchor": np.broadcast_to(y.mean(0), cons_t.shape),
        "median_anchor": np.broadcast_to(np.median(y, axis=0), cons_t.shape),
        "median_donor": cons_t,
        "mean_donor": xt.mean(1),
    }
    pos = np.c_[c, c**2, c[:, 0] * c[:, 1]]
    pt = np.c_[ct, ct**2, ct[:, 0] * ct[:, 1]]
    pred["position_only"] = Ridge(alpha=5).fit(pos, y).predict(pt)
    direct = []
    transfer = []
    for i in range(sources):
        p = diag_fit(x[:, i], y)
        direct.append(apply_diag(x[:, i], p))
        transfer.append(apply_diag(xt[:, i], p))
        pred[f"donor_{i}"] = xt[:, i]
        pred[f"calibrated_donor_{i}"] = transfer[-1]
    direct = np.stack(direct, axis=1)
    transfer = np.stack(transfer, axis=1)
    reliability = (
        1 / np.maximum(0.15, np.median(abs(direct - y[:, None, :]), axis=0)) ** 2
    )
    reliability /= reliability.sum(0)
    baseline = (direct * reliability).sum(1)
    bt = (transfer * reliability).sum(1)
    pred["weighted_transfer"] = bt
    pred["pooled_diagonal"] = apply_diag(cons_t, diag_fit(consensus, y))
    pred["donor_diagonal_mean"] = transfer.mean(1)
    pred["ridge_same_feature"] = np.stack(
        [
            Ridge(alpha=8).fit(x[:, :, j], y[:, j]).predict(xt[:, :, j])
            for j in range(features)
        ],
        axis=1,
    )
    for key, source, target in [("consensus", xc, tc), ("all", full, tt)]:
        for a in (2, 20, 100):
            pred[f"ridge_{key}_{a}"] = Ridge(alpha=a).fit(source, y).predict(target)
    for size in (2, 5, 8):
        pred[f"pls_{size}"] = (
            PLSRegression(n_components=min(size, len(y) - 1), max_iter=400)
            .fit(full, y)
            .predict(tt)
        )
    dist = cdist(tc, xc, metric="cityblock")
    for k in (3, 8):
        ind = np.argsort(dist, axis=1)[:, :k]
        pred[f"nearest_{k}"] = y[ind].mean(1)
    tree = ExtraTreesRegressor(
        n_estimators=96,
        min_samples_leaf=2,
        max_features=0.8,
        n_jobs=2,
        random_state=2436,
    )
    pred["trees"] = tree.fit(full, y).predict(tt)
    # Use disagreement between independently measured source effects to attenuate
    # the unreliable part of a perturbation without suppressing a reproducible large effect.
    denom = np.maximum(0.2, np.abs(baseline) + 0.3)
    agree = 1 / (1 + np.median(abs(direct - baseline[:, None, :]), axis=1) / denom)
    agt = 1 / (
        1
        + np.median(abs(transfer - bt[:, None, :]), axis=1)
        / np.maximum(0.2, np.abs(bt) + 0.3)
    )
    bc, bs = standard(baseline)

    def design(base, agreement):
        z = np.clip((base - bc) / bs, -12, 12)
        return np.c_[z, np.maximum(z, 0), z * (agreement - 0.5)]

    X, T = design(baseline, agree), design(bt, agt)
    candidates = {}
    for pen in (6.0, 25.0, 100.0):
        candidates[f"coupled_{pen}"] = bt + robust_change(X, y - baseline, T, pen)
    nobio = []
    for j in range(features):
        ix = np.array([j, j + features, j + 2 * features])
        nobio.append(
            bt[:, j]
            + robust_change(X[:, ix], (y - baseline)[:, [j]], T[:, ix], 25)[:, 0]
        )
    pred["no_cross_features"] = np.stack(nobio, axis=1)
    # Permit other shape features from the same compartment in this stronger ablation.
    same = np.empty_like(bt)
    for half in np.array_split(np.arange(features), 2):
        ix = np.r_[half, half + features, half + 2 * features]
        same[:, half] = bt[:, half] + robust_change(
            X[:, ix], (y - baseline)[:, half], T[:, ix], 25
        )
    pred["no_cross_compartment"] = same
    pred["no_agreement"] = bt + robust_change(
        X[:, : 2 * features], y - baseline, T[:, : 2 * features], 25
    )
    return pred, candidates


def mixed(bank, y):
    keys = sorted(bank)
    V = np.stack([bank[k].ravel() for k in keys])
    target = y.ravel()

    def f(w):
        r = w @ V - target
        d = np.sqrt(r * r + 0.0001)
        return d.mean() + 0.001 * (w @ w), V @ (r / d) / len(r) + 0.002 * w

    fit = minimize(
        f,
        np.full(len(keys), 1 / len(keys)),
        jac=True,
        method="SLSQP",
        bounds=[(0, 1)] * len(keys),
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
        options={"maxiter": 400, "ftol": 1e-10},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    w = fit.x.clip(0)
    w /= w.sum()
    return dict(zip(keys, w.tolist()))


def combine(bank, w):
    return sum(weight * bank[k] for k, weight in w.items())


def estimate(x, y, coords, xt, ct):
    folds = np.random.default_rng(417).permutation(len(y)) % 4
    oof = {}
    physical = {}
    for f in range(4):
        h = folds == f
        gen, can = bank(x[~h], y[~h], coords[~h], x[h], coords[h])
        for saved, group in ((oof, gen), (physical, can)):
            for k, v in group.items():
                saved.setdefault(k, np.zeros_like(y))[h] = v
    generic = [k for k in oof if not k.startswith("no_cross") and k != "no_agreement"]
    mix = mixed({k: oof[k] for k in generic}, y)
    physical["generic_stack"] = combine(oof, mix)
    w = mixed(physical, y)
    g, c = bank(x, y, coords, xt, ct)
    g["generic_stack"] = combine(g, mix)
    c["generic_stack"] = g["generic_stack"]
    g["coupled_shape"] = combine(c, w)
    g.update({k: v for k, v in c.items() if k.startswith("coupled_")})
    return g, dict(generic=mix, coupled=w)
