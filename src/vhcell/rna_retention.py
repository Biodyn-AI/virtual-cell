"""Estimate relative six-hour RNA retention after a four-hour abundance measurement."""
import numpy as np
from scipy.optimize import minimize


def retention_basis(early_change, lifetime_increment, abundance_rank):
    """Interpolate slopes between the lowest and highest baseline-abundance quartiles.

    Both changes are in log2 units. The lifetime increment describes two hours.
    A missing lifetime is represented by the centered calibration median, zero.
    """
    early, prior, rank = [np.asarray(v, dtype=float) for v in (early_change, lifetime_increment, abundance_rank)]
    if (early.ndim != 1 or prior.shape != early.shape or rank.shape != early.shape
            or not all(np.isfinite(v).all() for v in (early, prior, rank)) or np.any((rank < 0) | (rank > 1))):
        raise ValueError("Expected finite per-gene changes and baseline percentiles in [0, 1]")
    high = np.clip((rank - .25) / .5, 0., 1.)
    return np.column_stack((early * (1-high), early * high, prior * (1-high), prior * high))


def predict_retention(early_change, lifetime_increment, abundance_rank, coefficients):
    """Predict calibrated log2 retention for new genes using the two slopes per input and intercept."""
    coefficients = np.asarray(coefficients, dtype=float)
    if coefficients.shape != (5,) or not np.isfinite(coefficients).all():
        raise ValueError("Expected four slope coefficients and one intercept")
    return retention_basis(early_change, lifetime_increment, abundance_rank) @ coefficients[:4] + coefficients[4]


def fit_retention(early_change, lifetime_increment, abundance_rank, outcome, *, varying=True,
                  ordered=True, minimum_early_slope=0.):
    """Fit robust slopes using only the supplied calibration genes and their measured outcomes."""
    basis = retention_basis(early_change, lifetime_increment, abundance_rank)
    y = np.asarray(outcome, dtype=float)
    if y.shape != (len(basis),) or not len(y) or not np.isfinite(y).all() or not 0 <= minimum_early_slope <= 2:
        raise ValueError("Expected finite calibration outcomes and a minimum early slope in [0, 2]")
    # Collapsing each pair gives exactly the rank-invariant model, including its penalty.
    if varying:
        features = basis
        bounds = [(minimum_early_slope, 2.)] * 2 + [(0., 3.)] * 2
        initial = [max(1., minimum_early_slope)] * 2 + [.5, .5]
    else:
        features = basis.reshape(-1, 2, 2).sum(axis=2)
        bounds = [(minimum_early_slope, 2.), (0., 3.)]
        initial = [max(1., minimum_early_slope), .5]
    design = np.column_stack((features, np.ones(len(y))))

    def objective(weights):
        residuals = design @ weights - y
        smoothed = np.hypot(residuals, .02)
        value = smoothed.mean()
        gradient = design.T @ (residuals / smoothed) / len(y)
        if varying:
            # Partial pooling reduces differences between the quartiles on sparse panels.
            gaps = weights[[0, 2]] - weights[[1, 3]]
            value += .002 * (gaps @ gaps)
            gradient[[0, 2]] += .004 * gaps
            gradient[[1, 3]] -= .004 * gaps
        return value, gradient

    constraints = []
    if varying and ordered:
        constraints = [{"type": "ineq", "fun": lambda w: np.array([w[1] - w[0], w[2] - w[3]])}]
    fit = minimize(objective, [*initial, np.median(y - features @ initial)], jac=True, method="SLSQP",
                   bounds=[*bounds, (None, None)], constraints=constraints,
                   options={"ftol": 1e-12, "maxiter": 300})
    if not fit.success:
        raise RuntimeError(f"RNA retention fit failed: {fit.message}")
    if varying:
        return fit.x
    early, prior, intercept = fit.x
    return np.array([early, early, prior, prior, intercept])
