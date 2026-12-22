"""Estimate whole-field counts by summing positive rates over spatially distinct image regions."""

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.special import logsumexp


def local_features(plane):
    x = np.asarray(plane, np.float32)
    if x.ndim != 2 or min(x.shape) < 32 or not np.isfinite(x).all():
        raise ValueError("Expected finite two-dimensional field")
    scale = min(1.0, 512 / max(x.shape))
    if scale < 1:
        x = ndimage.zoom(x, scale, order=1, prefilter=False)
    lo, hi = np.percentile(x, [1, 99])
    x = np.clip((x - lo) / max(float(hi - lo), 1e-8), -2, 3)
    tiles = []
    for yi in np.array_split(np.arange(x.shape[0]), 4):
        for xi in np.array_split(np.arange(x.shape[1]), 4):
            tiles.append((slice(yi[0], yi[-1] + 1), slice(xi[0], xi[-1] + 1)))
    cols = []
    for radius in (2, 4, 8):
        contrast = ndimage.gaussian_filter(x, radius / 2) - ndimage.gaussian_filter(
            x, 1.5 * radius
        )
        contrast = contrast - np.median(contrast)
        noise = max(0.008, 1.4826 * float(np.median(np.abs(contrast))))
        clean = contrast / noise
        bright = (clean > 2) & (
            clean == ndimage.maximum_filter(clean, size=2 * radius + 1)
        )
        dark = (-clean > 2) & (
            -clean == ndimage.maximum_filter(-clean, size=2 * radius + 1)
        )
        for arr in [
            np.abs(contrast),
            np.abs(clean) > 1,
            np.abs(clean) > 2,
            bright,
            dark,
        ]:
            cols.append([float(np.mean(arr[t])) for t in tiles])
    return np.array(cols).T


def field_log_rate(x, beta):
    eta = x @ beta
    return logsumexp(eta, axis=1) - np.log(eta.shape[1])


def standardized(x, query):
    center = np.mean(x, axis=(0, 1))
    scale = np.maximum(1e-6, np.std(x, axis=(0, 1)))
    return np.clip((x - center) / scale, -5, 5), np.clip(
        (query - center) / scale, -5, 5
    )


def tile_statistics(arr):
    return np.column_stack(
        [
            arr.mean(1),
            arr.std(1),
            np.quantile(arr, 0.25, axis=1),
            np.quantile(arr, 0.75, axis=1),
        ]
    )


def slopes(images, centered_targets, sizes, penalty):
    ids = np.repeat(np.arange(len(sizes)), sizes)
    weights = np.repeat(1 / np.sqrt(sizes * len(sizes)), sizes)
    regularizer = np.sqrt(penalty) * np.eye(images.shape[2])

    def centered(v):
        # Fit a separate intercept for each source seeding density.
        return v - (np.bincount(ids, weights=v) / sizes)[ids]

    def error(beta):
        return np.r_[
            (centered(field_log_rate(images, beta)) - centered_targets) * weights,
            regularizer @ beta,
        ]

    def jacobian(beta):
        eta = images @ beta
        tile_weight = np.exp(eta - logsumexp(eta, axis=1)[:, None])
        derivatives = np.einsum("nt,ntp->np", tile_weight, images)
        derivatives = np.column_stack([centered(column) for column in derivatives.T])
        return np.vstack([derivatives * weights[:, None], regularizer])

    fit = least_squares(error, np.zeros(images.shape[2]), jac=jacobian, max_nfev=100)
    if not fit.success:
        raise RuntimeError("Spatial density fit did not converge")
    return fit.x


def numerical_bank(histories, cal_x, cal_y, q_x):
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import Ridge

    cx, qx = standardized(np.asarray(cal_x), np.asarray(q_x))
    cy = np.log1p(cal_y)
    sources = [
        (standardized(np.asarray(x), np.asarray(x))[0], np.log1p(y))
        for x, y in histories
    ]
    sources.append((cx, cy))
    scores = {}
    for mode, panels in [
        ("local", sources[-1:]),
        ("combined", sources),
        ("history", sources[:-1]),
    ]:
        if not panels:
            continue
        for kind in ["heterogeneous", "mean_first"]:
            xx = np.concatenate(
                [
                    x if kind == "heterogeneous" else x.mean(axis=1, keepdims=True)
                    for x, y in panels
                ]
            )
            yy = np.concatenate([y - y.mean() for x, y in panels])
            sizes = np.array([len(y) for x, y in panels])
            for penalty in (0.01, 0.1):
                beta = slopes(xx, yy, sizes, penalty)
                a = cx if kind == "heterogeneous" else cx.mean(axis=1, keepdims=True)
                b = qx if kind == "heterogeneous" else qx.mean(axis=1, keepdims=True)
                offset = np.median(cy - field_log_rate(a, beta))
                scores[f"{mode}/{kind}/{penalty}"] = np.expm1(
                    np.clip(field_log_rate(b, beta) + offset, 0, 20)
                )
        X = np.vstack([tile_statistics(x) for x, y in panels])
        yy = np.concatenate([y - np.mean(y) for x, y in panels])
        ww = np.concatenate([np.full(len(y), 24 / len(y)) for x, y in panels])
        for k, model in [
            ("ridge_3", Ridge(alpha=3)),
            ("ridge_30", Ridge(alpha=30)),
            (
                "extra_tree",
                ExtraTreesRegressor(
                    n_estimators=64, min_samples_leaf=2, random_state=54, n_jobs=1
                ),
            ),
        ]:
            model.fit(X, yy, sample_weight=ww)
            offset = np.median(cy - model.predict(tile_statistics(cx)))
            scores[f"{mode}/{k}"] = np.expm1(
                np.clip(model.predict(tile_statistics(qx)) + offset, 0, 20)
            )
    return scores
