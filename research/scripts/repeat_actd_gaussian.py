"""Gaussian-process residual interpolation for relative RNA abundance."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def squared_distances(training, query):
    """Return each train-to-query squared Euclidean distance without a 3-D array."""
    x = np.asarray(training, dtype=float)
    q = np.asarray(query, dtype=float)
    if x.ndim != 2 or q.ndim != 2 or x.shape[1] != q.shape[1]:
        raise ValueError("Expected feature matrices with equal numbers of columns")
    distances = (x*x).sum(1)[:, None] + (q*q).sum(1) - 2 * x @ q.T
    return np.maximum(distances, 0.)


def residual_gp(train_distances, query_distances, residuals, measurement_weight, length, noise):
    """Fit a constant residual offset and a squared-exponential covariance.

    Noise is the observation variance relative to the process variance. A row
    with larger measurement uncertainty contributes less to the posterior.
    Multiple prior means can share the same covariance factorization.
    """
    distance = np.asarray(train_distances, dtype=float)
    cross = np.asarray(query_distances, dtype=float)
    y = np.asarray(residuals, dtype=float)
    weight = np.asarray(measurement_weight, dtype=float)
    if (distance.shape != (len(y), len(y)) or cross.ndim != 2 or cross.shape[0] != len(y)
            or weight.shape != (len(y),) or not np.isfinite(weight).all() or (weight <= 0).any()
            or length <= 0 or noise <= 0 or not np.isfinite(y).all()):
        raise ValueError("Invalid distances, residuals, or noise weights")
    scale = -.5 / length**2
    kernel = np.exp(scale * distance)
    kernel.flat[::len(y)+1] += noise * weight + 1e-8
    center = np.median(y, axis=0)
    weights = cho_solve(cho_factor(kernel, lower=True, check_finite=False), y-center, check_finite=False)
    return np.exp(scale * cross.T) @ weights + center
