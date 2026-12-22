"""Estimate whole-field nuclear counts from calibrated spatial frequencies in a brightfield image."""

from itertools import pairwise

import numpy as np
from scipy import ndimage


def spectrum(plane):
    image = np.asarray(plane, dtype=np.float64)
    if image.ndim != 2 or min(image.shape) < 32 or not np.isfinite(image).all():
        raise ValueError("Expected finite brightfield image")
    factor = min(1.0, 512 / max(image.shape))
    if factor < 1:
        image = ndimage.zoom(image, factor, order=1, prefilter=False)
    area = image.size
    # Retain absolute field contrast after removing slow illumination and camera intensity scale.
    scale = max(
        abs(float(np.median(image))),
        np.finfo(float).eps * max(float(np.max(np.abs(image))), 1.0),
    )
    residual = (image - ndimage.gaussian_filter(image, 24)) / scale
    window = np.outer(np.hanning(image.shape[0]), np.hanning(image.shape[1]))
    periodogram = np.abs(np.fft.fft2(residual * window)) ** 2 / np.sum(window**2)
    radius = np.hypot(
        np.fft.fftfreq(image.shape[0])[:, None], np.fft.fftfreq(image.shape[1])[None, :]
    )
    edges = (1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 3 / 8)
    power = np.array(
        [
            periodogram[(radius >= left) & (radius < right)].mean()
            for left, right in pairwise(edges)
        ]
    )
    # Flat white-noise periodogram ordinates are exponentially distributed.
    noise = np.median(periodogram[(radius >= 0.42) & (radius < 0.49)]) / np.log(2.0)
    return np.r_[power, np.maximum(power - noise, 0), noise] * area


def inverse_count(calibration, counts, queries, prior, diagonal):
    raw = np.asarray(calibration, dtype=float)
    y = np.asarray(counts, dtype=float)
    q = np.asarray(queries, dtype=float)
    if (
        not len(raw)
        or len(raw) != len(y)
        or raw.ndim != 2
        or q.ndim != 2
        or q.shape[1] != raw.shape[1]
        or not all(np.isfinite(v).all() for v in (raw, y, q))
    ):
        raise ValueError("Invalid observed counts or spectral-band matrices")
    location = np.mean(raw, axis=0)
    scale = np.maximum(np.std(raw, axis=0), 1e-12)
    x = (raw - location) / scale
    z = (q - location) / scale
    count_mean = y.mean()
    centered = y - count_mean
    if np.var(centered) < 1e-12:
        return np.full(len(q), count_mean)
    slopes = centered @ x / (centered @ centered)
    residual = x - centered[:, None] * slopes
    cov = residual.T @ residual / max(1, len(x) - 2)
    diag = np.diag(np.diag(cov))
    covariance = (diag if diagonal else 0.5 * (cov + diag)) + np.eye(len(slopes)) * 1e-8
    weighted = np.linalg.solve(covariance, slopes)
    precision = float(slopes @ weighted) + (1 / np.var(centered) if prior else 0.0)
    if precision <= 1e-12:
        return np.full(len(q), count_mean)
    return np.maximum(0.0, count_mean + z @ weighted / precision)


def forecasts(cal_x, cal_y, q_x):
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cal = np.asarray(cal_x)
    y = np.asarray(cal_y)
    query = np.asarray(q_x)
    pred = {"median": np.full(len(query), np.median(y))}
    for name, cols in [("corrected", slice(5, 10)), ("raw", slice(0, 5))]:
        a, b = cal[:, cols], query[:, cols]
        for mode, prior, diag in [
            ("nominated", True, False),
            ("independent_bands", True, True),
            ("unregularized", False, False),
        ]:
            pred[f"{name}/{mode}"] = inverse_count(a, y, b, prior, diag)
    for name, cols in [
        ("corrected", slice(5, 10)),
        ("raw", slice(0, 5)),
        ("all", slice(None)),
    ]:
        a, b = np.log1p(cal[:, cols]), np.log1p(query[:, cols])
        for strength in (1, 10):
            fit = make_pipeline(StandardScaler(), Ridge(strength)).fit(a, np.log1p(y))
            pred[f"{name}/ridge_{strength}"] = np.maximum(
                0.0, np.expm1(np.clip(fit.predict(b), -20, 20))
            )
        fit = make_pipeline(
            StandardScaler(),
            KNeighborsRegressor(n_neighbors=min(3, len(y)), weights="distance"),
        ).fit(a, y)
        pred[f"{name}/knn_3"] = fit.predict(b)
        forest = ExtraTreesRegressor(
            n_estimators=96, min_samples_leaf=2, random_state=54, n_jobs=1
        ).fit(a, y)
        pred[f"{name}/extra_trees"] = forest.predict(b)
    if not all(np.isfinite(v).all() for v in pred.values()):
        raise ValueError("Nonfinite spectral count")
    return pred
