"""Forecast pharmacologic response from a fixed genetic screen and tissue."""

import argparse
import hashlib
import sys
import warnings

import numpy as np
from scipy.linalg import solve
from sklearn.ensemble import ExtraTreesRegressor


def family_bucket(patient):
    digest = hashlib.sha256(
        ("vhcell-dependency-bridge-v1/" + patient).encode()
    ).digest()
    return int.from_bytes(digest[:8], "big") % 10


def features(source, receiving):
    center = np.nanmean(source, axis=0)
    scale = np.nanstd(source, axis=0)
    return tuple(
        np.nan_to_num((x - center) / np.maximum(scale, 0.03), nan=0.0)
        for x in (source, receiving)
    )


def ridge(kernel, cross, y, penalty):
    # Assays have distinct missing measurements for each compound.
    outcome = np.empty((len(cross), y.shape[1]))
    for j, column in enumerate(y.T):
        keep = np.isfinite(column)
        observed = column[keep]
        center = np.median(observed)
        gram = kernel[np.ix_(keep, keep)].copy()
        gram.flat[:: len(gram) + 1] += penalty
        coef = solve(gram, observed - center, assume_a="pos")
        outcome[:, j] = center + cross[:, keep] @ coef
    return outcome


def inferred_targets(source, measured, receiving, direct):
    x, q = features(source, receiving)
    inferred = ridge(x @ x.T / x.shape[1], q @ x.T / x.shape[1], measured, 0.25)
    for j, col in enumerate(direct):
        if col >= 0:
            keep = np.isfinite(receiving[:, col])
            inferred[keep, j] = receiving[keep, col]
    return inferred


def positive_response(x, y, q):
    # Both assays encode stronger inhibition as a lower numerical value.
    observed = np.isfinite(y)
    center = np.nanmedian(np.where(observed, x, np.nan), axis=0)
    baseline = np.nanmedian(y, axis=0)
    residual = np.where(observed, x - center, 0.0)
    variation = np.sum(residual**2, axis=0)
    slope = np.sum(residual * np.nan_to_num(y - baseline), axis=0)
    slope = np.maximum(0.0, slope / np.maximum(variation, 1e-10))
    return baseline + (q - center) * slope


def select_blend(y, general, target):
    grid = np.linspace(0.0, 1.0, 11)
    errors = np.array(
        [np.nanmean(abs(y - (general + w * (target - general))), axis=0) for w in grid]
    )
    best = grid[errors.argmin(axis=0)]
    # Stabilize compound-specific choices towards the best average on calibration families.
    return 0.65 * best + 0.35 * grid[np.argmin(errors.mean(axis=1))]


def candidates(x, t, inferred, y, idx, query, target_index, sham_index):
    z, q = features(x[idx], x[query])
    g, h = features(inferred[idx], inferred[query])
    labels, future = t[idx], t[query]
    same = np.equal.outer(labels, labels).astype(float)
    future_same = np.equal.outer(future, labels).astype(float)
    k, c = z @ z.T / z.shape[1], q @ z.T / z.shape[1]
    result = {"median": np.tile(np.nanmedian(y, axis=0), (len(q), 1))}
    tissue = result["median"].copy()
    for label in np.unique(future):
        mask = labels == label
        if mask.any():
            observed = np.isfinite(y[mask]).sum(axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                local = np.nanmedian(y[mask], axis=0)
            tissue[future == label] += (
                np.nan_to_num(local - tissue[future == label])
                * observed
                / (observed + 5)
            )
    result["tissue"] = tissue
    for penalty in (0.05, 0.5, 2.0):
        result[f"linear_{penalty}"] = ridge(
            k + 0.5 * same, c + 0.5 * future_same, y, penalty
        )
    d = np.maximum(0, np.diag(k)[:, None] + np.diag(k)[None, :] - 2 * k)
    dq = np.maximum(0, (q * q).mean(axis=1)[:, None] + np.diag(k)[None, :] - 2 * c)
    result["rbf"] = ridge(
        np.exp(-d / 2) + 0.5 * same, np.exp(-dq / 2) + 0.5 * future_same, y, 0.25
    )
    result["all_inferred"] = ridge(
        k + g @ g.T / g.shape[1] + 0.5 * same,
        c + h @ g.T / g.shape[1] + 0.5 * future_same,
        y,
        0.5,
    )
    onehot = np.unique(labels)
    tx = np.c_[z, g, np.equal.outer(labels, onehot)]
    tq = np.c_[q, h, np.equal.outer(future, onehot)]
    forest = ExtraTreesRegressor(
        n_estimators=100,
        max_features=0.6,
        min_samples_leaf=4,
        random_state=203,
        n_jobs=1,
    )
    forest.fit(tx, np.where(np.isfinite(y), y, np.nanmedian(y, axis=0)))
    result["trees"] = forest.predict(tq).reshape(len(q), y.shape[1])
    for name, mapping in (("target", target_index), ("sham", sham_index)):
        result[name] = positive_response(
            inferred[idx][:, mapping], y, inferred[query][:, mapping]
        )
    return result


def fit(inputs):
    x, tissue = inputs["x"], inputs["tissue"]
    y, historical = inputs["y"], inputs["training"]
    inferred = inferred_targets(
        inputs["aux_x"], inputs["aux_measured"], x, inputs["direct"]
    )
    target = inputs["target_index"]
    if inferred.shape[1] < 2:
        raise ValueError("Need distinct biological targets for the pairing control")
    sham = (target + 1) % inferred.shape[1]
    hist_idx = np.flatnonzero(historical)
    query_idx = np.flatnonzero(~historical)
    # There is one line per family. Split by ID, before training a drug model.
    folds = np.array(
        [
            int(hashlib.sha256(i.encode()).hexdigest()[:8], 16) % 4
            for i in inputs["patients"][hist_idx]
        ]
    )
    oof = {}
    for fold in range(4):
        train, valid = folds != fold, folds == fold
        preds = candidates(
            x,
            tissue,
            inferred,
            y[train],
            hist_idx[train],
            hist_idx[valid],
            target,
            sham,
        )
        for name, values in preds.items():
            oof.setdefault(name, np.full_like(y, np.nan))[valid] = values
    preds = candidates(x, tissue, inferred, y, hist_idx, query_idx, target, sham)
    generic = [k for k in preds if k not in ("target", "sham")]
    errors = np.array([np.nanmean(abs(oof[k] - y), axis=0) for k in generic])
    best = errors.argmin(axis=0)
    cols = np.arange(y.shape[1])
    base = np.stack([preds[k] for k in generic])[best, :, cols].T
    cvbase = np.stack([oof[k] for k in generic])[best, :, cols].T
    preds["generic_cv"] = base
    preds["equal_blend"] = (base + preds["target"]) / 2
    for name, source in (("coupled", "target"), ("shuffled_coupling", "sham")):
        w = select_blend(y, cvbase, oof[source])
        preds[name] = base + w * (preds[source] - base)
    return dict(
        names=np.array(list(preds)),
        values=np.array(list(preds.values()), dtype="f4"),
        patients=inputs["patients"][query_idx],
        ids=inputs["ids"][query_idx],
        bucket=inputs["bucket"][query_idx],
        drugs=inputs["drugs"],
        targets=inputs["gene_names"][target],
        inferred_dependencies=inferred[query_idx].astype("f4"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs", help="Training and receiving features NPZ, or '-' for stdin"
    )
    parser.add_argument("forecasts", help="Forecast NPZ, or '-' for stdout")
    args = parser.parse_args()
    import io

    with np.load(
        io.BytesIO(sys.stdin.buffer.read()) if args.inputs == "-" else args.inputs
    ) as bundle:
        forecasts = fit(dict(bundle))
    if args.forecasts == "-":
        buf = io.BytesIO()
        np.savez_compressed(buf, **forecasts)
        sys.stdout.buffer.write(buf.getvalue())
    else:
        np.savez_compressed(args.forecasts, **forecasts)
