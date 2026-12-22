"""Conventional local, historical and pooled controls on frozen morphology inputs."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from repeat_painting_eu_replicates import finite_mean, stack
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge


def balanced_weights(groups):
    groups, ix, n = np.unique(groups, return_inverse=True, return_counts=True)
    return 1.0 / (len(groups) * n[ix])


def keyed_order(ids):
    return sorted(
        range(len(ids)),
        key=lambda j: hashlib.sha256(
            ("history-generic-v1/" + str(ids[j])).encode()
        ).digest(),
    )


def chemical_folds(ids):
    folds = np.empty(len(ids), int)
    folds[keyed_order(ids)] = np.arange(len(ids)) % (5 if len(ids) >= 30 else 3)
    return folds


def check_separation(left, right):
    def connectivity(ids):
        return {str(k).split("-")[0] for k in ids if k}

    if connectivity(left) & connectivity(right):
        raise ValueError("Training and receiving data share a chemical connectivity")


def site_arrays(z, site):
    nuclei = z["nuclei" + site]
    d = len(z["features"]) - nuclei.shape[-1] if "features" in z else 8
    body = z["profile" + site][:, :, :d]
    if np.isfinite(body[:, ~z["anchor"]]).any():
        raise ValueError("Held receiving targets must be masked")
    available = np.isfinite(nuclei).all(2)
    paired = available & np.isfinite(body).all(2)
    x = finite_mean(np.where(available[:, :, None], nuclei, np.nan))
    y = finite_mean(np.where(paired[:, :, None], body, np.nan))
    xy = z["coords" + site]
    u, v = xy[:, :, 0], xy[:, :, 1]
    location = np.stack([u, v, u * v, u * u, v * v], axis=2)
    geometry = finite_mean(np.where(available[:, :, None], location, np.nan))
    cover = available / np.maximum(1, available.sum(0))
    physical = np.nan_to_num(np.c_[geometry, cover.T])
    return (
        x,
        y,
        physical,
        np.flatnonzero(z["anchor"] & paired.any(0)),
        np.flatnonzero(~z["anchor"] & available.any(0)),
    )


def ridge(x, y, q, weight=None):
    loc = np.median(x, axis=0)
    scale = np.maximum(1.4826 * np.median(np.abs(x - loc), axis=0), 0.1)

    def design(a):
        return np.clip((a - loc) / scale, -15, 15)

    return (
        Ridge(alpha=4, solver="cholesky")
        .fit(design(x), y, sample_weight=weight)
        .predict(design(q))
    )


def forest_prediction(x, target, q, weights):
    # Advance the same estimator seed stream, then add trees in sklearn's original
    # order. A large historical forest can be issued without retaining every tree.
    state = np.random.RandomState(62027)
    total = np.zeros((len(q), target.shape[1]))
    for _ in range(10):
        batch = ExtraTreesRegressor(
            n_estimators=8,
            min_samples_leaf=2,
            max_features=0.85,
            random_state=state,
            n_jobs=1,
        ).fit(x, target, sample_weight=weights)
        for estimator in batch.estimators_:
            total += estimator.predict(q)
    return total / 80


def trees(x, y, q, weights=None):
    # Scale target dispersion so an especially variable output does not dominate joint forest splits.
    loc = np.median(y, axis=0)
    scale = np.maximum(1.4826 * np.median(np.abs(y - loc), axis=0), 0.1)
    target = (y - loc) / scale
    seed = 62027
    a = forest_prediction(x, target, q, weights) * scale + loc
    boosted = []
    for j in range(y.shape[1]):
        model = HistGradientBoostingRegressor(
            loss="absolute_error",
            learning_rate=0.10,
            max_iter=65,
            max_leaf_nodes=15,
            min_samples_leaf=max(2, min(15, len(y) // 12)),
            l2_regularization=1,
            early_stopping=False,
            random_state=seed,
        )
        boosted.append(
            model.fit(x, target[:, j], sample_weight=weights).predict(q) * scale[j]
            + loc[j]
        )
    return a, np.column_stack(boosted)


def history_prior(h, x, columns):
    hx, hy, sites = h["x"], h["y"][:, columns], h["site"]
    if not np.isfinite(hx).all() or not np.isfinite(hy).all():
        raise ValueError("Nonfinite historical paired profiles")
    weight = balanced_weights(sites)
    prior = {"ridge": ridge(hx, hy, x, weight * len(hx))}
    prior["forest"], prior["boost"] = trees(hx, hy, x, weight * len(hx))
    subset = []
    for site in np.unique(sites):
        rows = np.flatnonzero(sites == site)
        subset.extend(rows[keyed_order(h["id"][rows])[:1024]])
    subset = np.array(subset)
    return prior, (hx, hy, weight, subset, balanced_weights(sites[subset]))


def fit_fold(x, y, geometry, c, q, prior, history):
    a, b = x[c], y[c]
    gx = np.c_[x, geometry]
    estimates = {
        "local_ridge": ridge(a, b, x[q]),
        "local_ridge_physical": ridge(gx[c], b, gx[q]),
        "local_mean": np.broadcast_to(np.median(b, axis=0), (len(q), b.shape[1])),
    }
    estimates["local_forest"], estimates["local_boost"] = trees(gx[c], b, gx[q])
    for k, p in prior.items():
        residual = b - p[c]
        estimates["historic_" + k] = p[q]
        estimates["offset_" + k] = p[q] + np.median(residual, axis=0)
        estimates["residual_" + k] = p[q] + ridge(gx[c], residual, gx[q])
    aug = np.column_stack([gx, *prior.values()])
    estimates["calibrated_history_ridge"] = ridge(aug[c], b, aug[q])
    estimates["calibrated_history_forest"], estimates["calibrated_history_boost"] = (
        trees(aug[c], b, aug[q])
    )
    hx, hy, hw, subset, sw = history
    estimates["pooled_ridge"] = ridge(
        np.r_[hx, a], np.r_[hy, b], x[q], np.r_[hw * len(c), np.ones(len(c))]
    )
    # Batch and spatial indicators have no corresponding historical measurements. Pooled fits use common nuclei only.
    weights = np.r_[sw * len(c), np.ones(len(c))]
    estimates["pooled_forest"], estimates["pooled_boost"] = trees(
        np.r_[hx[subset], a], np.r_[hy[subset], b], x[q], weights
    )
    return estimates


def predict_site(z, h, site, columns):
    x, y, g, cal, query = site_arrays(z, site)
    if len(cal) < 6 or not len(query):
        raise ValueError("Insufficient eligible receiving parents")
    selected = np.r_[cal, query]
    x, y, g = x[selected], y[selected], g[selected]
    ids = z["ids"][selected]
    prior, history = history_prior(h, x, columns)
    folds = chemical_folds(ids[: len(cal)])
    oof = {}
    for f in np.unique(folds):
        train = np.flatnonzero(folds != f)
        valid = np.flatnonzero(folds == f)
        unit = fit_fold(x, y, g, train, valid, prior, history)
        for k, v in unit.items():
            if k not in oof:
                oof[k] = np.zeros((len(cal), y.shape[1]))
            oof[k][valid] = v
    idx = np.arange(len(cal))
    held = np.arange(len(cal), len(ids))
    issued = fit_fold(x, y, g, idx, held, prior, history)
    for prefix, names in [
        ("local", [k for k in oof if k.startswith("local_")]),
        ("all", list(oof)),
    ]:
        best = min(names, key=lambda k: np.abs(oof[k] - y[idx]).mean())
        issued[prefix + "_oof_winner"] = issued[best]
        issued[prefix + "_oof_ensemble"] = stack(
            {k: oof[k] for k in names}, {k: issued[k] for k in names}, y[idx]
        )
    names = list(issued)
    values = np.stack([issued[k] for k in names], axis=1)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite issued forecasts")
    return {
        "ids": ids[held],
        "anchors": ids[idx],
        "labels": np.array(names),
        "values": values,
        "oof_labels": np.array(list(oof)),
        "oof": np.stack(list(oof.values()), axis=1),
        "fold": folds,
    }


def run(z, h, sites):
    # The separately registered seven-output panel omits Cells_AreaShape_FormFactor.
    columns = np.array([i for i in range(8) if len(z["features"]) == 16 or i != 4])
    if len(columns) != len(z["features"]) - 8:
        raise ValueError("Unrecognized morphology endpoints")
    return {
        k + site: v
        for site in sites
        for k, v in predict_site(z, h, site, columns).items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sites", nargs="+")
    args = parser.parse_args()
    with np.load(args.inputs) as z, np.load(args.history) as h:
        np.savez_compressed(args.output, **run(z, h, args.sites))
