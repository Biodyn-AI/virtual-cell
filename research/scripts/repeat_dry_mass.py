"""Estimate an individual cell's growth from early dry-mass measurements with measurement error."""

import numpy as np
from scipy.optimize import nnls


def integrated_covariance(times, persistence):
    """Covariance of integrated unit-variance OU growth velocity, from the analytic double integral."""
    t = np.asarray(times, dtype=float)
    if persistence <= 0 or np.any(t < 0):
        raise ValueError("Elapsed times and persistence must be physical")
    left = t[..., :, None]
    right = t[..., None, :]
    short = np.minimum(left, right)
    gap = np.abs(left - right)
    return 2 * persistence * short + persistence**2 * np.expm1(-short / persistence) * (
        1 + np.exp(-gap / persistence)
    )


def conditional_change(
    early_times, log_mass, target_time, mean_velocity, persistence, variance
):
    """Project the next measured log2 mass conditional on the observed increments."""
    t = np.asarray(early_times, dtype=float)
    mass = np.asarray(log_mass, dtype=float)
    variance = np.asarray(variance, dtype=float)
    if (
        t.ndim != 1
        or t.shape != mass.shape
        or len(t) < 2
        or np.any(np.diff(t) <= 0)
        or target_time <= t[-1]
        or not np.isfinite(
            np.r_[t, mass, target_time, mean_velocity, persistence, variance]
        ).all()
        or variance.shape != (3,)
        or np.any(variance < 0)
    ):
        raise ValueError("Invalid clock, mass or growth variance")
    clocks = np.r_[t, target_time] - t[0]
    dt = np.diff(clocks)
    # Persistent cell-to-cell variation, transient velocity and independent imaging noise.
    cov = variance[0] * np.outer(clocks, clocks)
    cov += variance[1] * integrated_covariance(clocks, persistence)
    cov += max(variance[2], 1e-14) * np.eye(len(clocks))
    d = np.diff(np.diff(cov, axis=0), axis=1)
    weights = np.linalg.solve(d[:-1, :-1], d[:-1, -1])
    return float(
        mean_velocity * dt[-1] + weights @ (np.diff(mass) - mean_velocity * dt[:-1])
    )


def estimate_dynamics(early_times, log_mass, weights=None):
    """Fit the measured increment covariance, pooling only supplied calibration or early traces."""
    t = np.asarray(early_times, dtype=float)
    m = np.asarray(log_mass, dtype=float)
    if (
        t.ndim != 2
        or t.shape != m.shape
        or len(t) < 3
        or t.shape[1] < 3
        or not np.isfinite(t).all()
        or not np.isfinite(m).all()
        or (np.diff(t, axis=1) <= 0).any()
    ):
        raise ValueError(
            "At least three complete early trajectories with ordered clocks are required"
        )
    if weights is None:
        w = np.ones(len(t))
    else:
        w = np.array(weights, dtype=float, copy=True)
    if w.shape != (len(t),) or not np.isfinite(w).all() or min(w) < 0 or w.sum() <= 0:
        raise ValueError("Invalid physical trajectory weights")
    w = w / w.sum()
    t = t - t[:, :1]
    duration = t[:, -1]
    mean_velocity = float(np.sum(w * (m[:, -1] - m[:, 0]) / duration))
    residual = np.diff(m, axis=1) - mean_velocity * np.diff(t, axis=1)
    observed = residual.T @ (w[:, None] * residual)
    clocks, inv = np.unique(t, axis=0, return_inverse=True)
    shares = np.bincount(inv, weights=w)
    intervals = np.diff(clocks, axis=1)
    between = intervals.T @ (shares[:, None] * intervals)
    # Differencing independent observation noise gives negative covariance between adjacent increments.
    noise = np.diff(np.diff(np.eye(t.shape[1]), axis=0), axis=1)
    best = None
    for tau in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
        transient = np.einsum(
            "i,ijk->jk",
            shares,
            np.diff(np.diff(integrated_covariance(clocks, tau), axis=1), axis=2),
        )
        design = np.column_stack([v.ravel() for v in (between, transient, noise)])
        scale = np.linalg.norm(design, axis=0)
        coef, distance = nnls(design / scale, observed.ravel())
        if best is None or distance < best["fit_error"]:
            best = {
                "mean_velocity": mean_velocity,
                "persistence_hours": tau,
                "variance": (coef / scale).tolist(),
                "fit_error": float(distance),
            }
    return best
