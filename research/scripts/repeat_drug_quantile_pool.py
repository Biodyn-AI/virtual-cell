"""Combine ordered drug-response forecasts with a concentration-based location correction."""

import numpy as np
from scipy.optimize import minimize

LEVELS = np.array([.05, .25, .5, .75, .95])


def pool_inputs(quantiles, hill, linear):
    """Express bounded center discrepancies in the observed viability scale."""
    predictions = np.asarray(quantiles, dtype=float)
    center = np.median(predictions[:, :, 2], axis=1)
    spread = np.median(predictions[:, :, -1] - predictions[:, :, 0], axis=1)
    scale = np.clip(spread / 3.29, .005, .5)
    offsets = np.column_stack((hill - center, linear - center))
    return np.column_stack((scale, scale[:, None] * np.clip(offsets / scale[:, None], -3, 3)))


def predict_pool(quantiles, design, coefficients):
    """Shared mixture weights and a shared location shift preserve quantile ordering."""
    engines = quantiles.shape[1]
    return np.einsum("neq,e->nq", quantiles, coefficients[:engines]) + (design @ coefficients[engines:])[:, None]


def fit_pool(quantiles, design, observed, weights):
    """Minimize smooth calibration pinball loss and check the convex optimality gap."""
    values = np.asarray(quantiles, dtype=float)
    design = np.asarray(design, dtype=float)
    observed = np.asarray(observed, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if (values.ndim != 3 or values.shape[2] != 5 or design.ndim != 2 or
            design.shape[0] != len(values) or observed.shape != (len(values),) or weights.shape != observed.shape):
        raise ValueError("Incompatible quantiles, covariates, outcomes or weights")
    if (not all(np.isfinite(v).all() for v in (values, design, observed, weights)) or
            np.any(weights <= 0) or (np.diff(values, axis=2) < 0).any()):
        raise ValueError("Expected finite ordered inputs and positive weights")
    weights = weights / weights.sum()
    engines = values.shape[1]
    initial = np.r_[np.full(engines, 1 / engines), np.zeros(design.shape[1])]
    raw = observed[:, None] - values.mean(axis=1)
    scale = max(float(weights @ (2 * np.maximum(LEVELS * raw, (LEVELS - 1) * raw)).mean(axis=1)), 1e-12)

    def objective(coef):
        residual = observed[:, None] - predict_pool(values, design, coef)
        radius = np.hypot(residual, .0001)
        loss = weights @ (radius + (2 * LEVELS - 1) * residual).mean(axis=1)
        derivative = -weights[:, None] * (residual / radius + 2 * LEVELS - 1) / 5
        gradient = np.r_[np.einsum("nq,neq->e", derivative, values), design.T @ derivative.sum(axis=1)]
        return loss / scale + .02 * np.sum((coef - initial) ** 2), gradient / scale + .04 * (coef - initial)

    constraint = np.r_[np.ones(engines), np.zeros(design.shape[1])]
    fitted = minimize(objective, initial, jac=True, method="SLSQP",
                      constraints=[dict(type="eq", fun=lambda c: constraint @ c - 1, jac=lambda c: constraint)],
                      bounds=[(0., 1.)] * engines + [(-1., 1.)] * design.shape[1],
                      options=dict(ftol=1e-13, maxiter=500))
    coef = fitted.x
    _, grad = objective(coef)
    # Minimize the tangent plane exactly over the simplex and independent bounds.
    gap = grad @ coef - grad[:engines].min() + np.abs(grad[engines:]).sum()
    if not fitted.success or gap > 1e-5 or abs(coef[:engines].sum() - 1) > 1e-8:
        raise RuntimeError(f"Unverified calibration fit, gap {gap}: {fitted.message}")
    return coef
