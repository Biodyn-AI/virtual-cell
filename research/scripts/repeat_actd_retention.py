"""Estimate relative RNA retention from an early decline and an independent lifetime assay."""

import numpy as np
from scipy.optimize import minimize


def centered_change(expression, baseline, reference, pseudocount):
    """Use only the designated reference genes to center each physical library."""
    values = np.asarray(expression, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    mask = np.asarray(reference, dtype=bool)
    if (values.ndim != 2 or baseline.shape != (len(values),) or mask.shape != baseline.shape
            or not mask.any() or pseudocount < 0 or np.any(values[np.isfinite(values)] < 0)):
        raise ValueError("Invalid gene abundance or reference panel")
    change = np.log2(values + pseudocount) - baseline[:, None]
    sampled = change[mask]
    if not np.isfinite(sampled).all():
        raise ValueError("A reference library is incomplete")
    offsets = np.median(sampled, axis=0)
    return (change - offsets).mean(axis=1), offsets


def kinetic_forecast(early_change, prior_change, outcome, training):
    """Fit the remaining two-hour drift using early-trend and gene-lifetime increments."""
    early, donor, y = [np.asarray(v, dtype=float) for v in (early_change, prior_change, outcome)]
    mask = np.asarray(training, dtype=bool)
    if (early.shape != y.shape or donor.shape != y.shape or mask.shape != y.shape or not mask.any()
            or not np.isfinite(early).all() or not np.isfinite(donor).all() or not np.isfinite(y[mask]).all()):
        raise ValueError("Invalid training or query genes")
    features = np.column_stack((early / 2, donor, np.ones(len(early))))
    design = features[mask]
    target = y[mask] - early[mask]

    def fit_loss(coef):
        residual = design @ coef - target
        smooth = np.hypot(residual, .01)
        penalty = .001 * np.sum((coef[:2] - .5) ** 2)
        gradient = design.T @ (residual / smooth) / len(target)
        gradient[:2] += .002 * (coef[:2] - .5)
        return smooth.mean() + penalty, gradient

    fit = minimize(fit_loss, [.5, .5, 0.], jac=True, method="SLSQP",
                   bounds=[(0., 2.), (0., 2.), (None, None)],
                   constraints=[{"type": "ineq", "fun": lambda w: 2. - w[0] - w[1]}],
                   options={"ftol": 1e-12, "maxiter": 300})
    if not fit.success:
        raise ValueError(fit.message)
    return early + features @ fit.x, fit.x


def convex_mix(predictions, target):
    """Choose one simplex mixture from calibration forecasts made out of fold."""
    matrix = np.asarray(predictions, dtype=float)
    y = np.asarray(target, dtype=float)
    if (matrix.ndim != 2 or matrix.shape[0] != len(y) or not matrix.shape[1] or not len(y)
            or not np.isfinite(matrix).all() or not np.isfinite(y).all()):
        raise ValueError("Invalid out-of-fold predictions")
    uniform = np.full(matrix.shape[1], 1 / matrix.shape[1])

    def loss(weights):
        residual = matrix @ weights - y
        smooth = np.hypot(residual, .005)
        objective = smooth.mean() + .001 * np.sum((weights - uniform) ** 2)
        gradient = matrix.T @ (residual / smooth) / len(y) + .002 * (weights - uniform)
        return objective, gradient

    fit = minimize(loss, uniform, jac=True, method="SLSQP",
                   bounds=[(0., 1.)] * len(uniform),
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                   options={"ftol": 1e-12, "maxiter": 300})
    if not fit.success or abs(fit.x.sum() - 1) > 1e-8:
        raise ValueError(fit.message)
    return fit.x
