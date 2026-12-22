"""Estimate a nucleus count from the background and sensitivity of optical detectors."""

import numpy as np


def fit_response(measurements, counts, background=True):
    """Fit the nonnegative intercept and gain in E[detections | nuclei]."""
    measurements = np.asarray(measurements, dtype=float)
    counts = np.asarray(counts, dtype=float)
    centered = counts - counts.mean()
    through_zero = counts @ measurements / max(counts @ counts, 1e-12)
    if not background:
        return np.zeros(measurements.shape[1]), through_zero
    gain = np.maximum(0, centered @ measurements / max(centered @ centered, 1e-12))
    floor = measurements.mean(axis=0) - gain * counts.mean()
    # With one predictor and nonnegative counts, the constrained optimum either
    # lies inside the quadrant or fits on the intercept-only / zero-intercept edge.
    return np.maximum(0, floor), np.where(floor < 0, through_zero, gain)


def detection_inverse(
    measurements,
    counts,
    query,
    *,
    background=True,
    covariance=True,
    stabilize=True,
    prior=True,
):
    measurements, counts, query = [
        np.asarray(v, dtype=float) for v in (measurements, counts, query)
    ]
    if (
        measurements.ndim != 2
        or query.ndim != 2
        or counts.shape != (len(measurements),)
        or measurements.shape[1] != query.shape[1]
    ):
        raise ValueError("Detector and label dimensions differ")
    if (
        len(counts) < 2
        or measurements.shape[1] == 0
        or any(
            not np.isfinite(v).all() or np.any(v < 0)
            for v in (measurements, counts, query)
        )
    ):
        raise ValueError("Expected finite nonnegative detector and calibration counts")
    if np.ptp(counts) == 0:
        return np.full(len(query), counts[0])
    floor, gain = fit_response(measurements, counts, background)
    if not np.any(gain > 0):
        return np.full(len(query), np.median(counts))

    def transform(v):
        return 2 * np.sqrt(v + 3 / 8) if stabilize else v

    residuals = transform(measurements) - transform(floor + np.outer(counts, gain))
    raw = np.atleast_2d(np.cov(residuals, rowvar=False))
    diagonal = np.diag(raw).copy()
    # A perfectly constant detector has no information about count. A small
    # variance floor also avoids singular inverses in tiny calibration panels.
    noise_floor = max(1e-6, 0.001 * np.median(diagonal))
    scatter = raw / 2 + np.diag(diagonal / 2) if covariance else np.diag(diagonal)
    scatter += np.eye(len(gain)) * noise_floor
    grid_log = np.linspace(0, np.log1p(max(128, 4 * counts.max())), 2049)
    grid = np.expm1(grid_log)
    expected = transform(floor + np.outer(grid, gain))
    # Terms depending only on the receiving image cancel in the minimization.
    projected = np.linalg.solve(scatter, expected.T)
    cost = (
        np.sum(expected.T * projected, axis=0)[None, :]
        - 2 * transform(query) @ projected
    )
    if prior:
        logs = np.log1p(counts)
        center = np.median(logs)
        spread = max(0.1, 1.4826 * np.median(np.abs(logs - center)))
        cost += ((grid_log - center) / (2 * spread)) ** 2
    return grid[np.argmin(cost, axis=1)]


def forecasts(rows, labels, query, native):
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.preprocessing import StandardScaler

    rows, labels, query = map(np.asarray, (rows, labels, query))
    native = np.asarray(native, dtype=bool)
    estimates = {
        "nominated": detection_inverse(rows, labels, query),
        "zero_background": detection_inverse(rows, labels, query, background=False),
        "independent": detection_inverse(rows, labels, query, covariance=False),
        "constant_variance": detection_inverse(rows, labels, query, stabilize=False),
        "no_prior": detection_inverse(rows, labels, query, prior=False),
        "without_native": detection_inverse(
            rows[:, ~native], labels, query[:, ~native]
        ),
        "native_only": detection_inverse(rows[:, native], labels, query[:, native]),
    }
    # Direct regressors see exactly the same observations and annotated local fields.
    scaler = StandardScaler().fit(np.log1p(rows))
    x, q = scaler.transform(np.log1p(rows)), scaler.transform(np.log1p(query))
    target = np.log1p(labels)
    for name, model in (
        ("ridge_1", Ridge(1)),
        ("ridge_10", Ridge(10)),
        ("pls_1", PLSRegression(n_components=1, scale=False)),
        ("pls_3", PLSRegression(n_components=3, scale=False)),
        ("nearest_3", KNeighborsRegressor(3)),
        (
            "tree",
            ExtraTreesRegressor(
                n_estimators=96, min_samples_leaf=2, random_state=54, n_jobs=1
            ),
        ),
    ):
        model.fit(x, target)
        pred = np.ravel(model.predict(q))
        estimates[name] = np.expm1(
            np.clip(pred, 0, np.log1p(max(128, 4 * max(labels))))
        )
        if name == "pls_1":
            calibration_index = np.ravel(model.predict(x))
            monotone = IsotonicRegression(out_of_bounds="clip").fit(
                calibration_index, target
            )
            estimates["monotone_index"] = np.expm1(monotone.predict(pred))
    return {name: v.tolist() for name, v in estimates.items()}
