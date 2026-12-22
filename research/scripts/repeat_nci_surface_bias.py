"""Learn persistent calibration errors on historical combination-growth surfaces."""
import numpy as np
from scipy.optimize import minimize


def design(bank, lines, levels):
    """Use one row per position, with unobserved cell lines receiving no line correction."""
    keys = ('pooled', 'neural_stack', 'per_dose', 'tree_stack', 'minimum', 'nci')
    if (len(set(levels)) != len(levels) or not len(lines)
            or any(k not in bank or bank[k].shape != (len(lines), 8)
                   or not np.isfinite(bank[k]).all() for k in keys)):
        raise ValueError('Require single-valued line levels and complete eight-position estimates')
    base = .5*(bank['pooled']+bank['neural_stack'])
    growth = base.ravel()
    centered = (growth-50.)/50.
    differences = [((bank[k]-base).ravel()/10.).clip(-4., 4.)
                   for k in ('pooled', 'per_dose', 'tree_stack', 'minimum', 'nci')]
    membership = np.repeat(lines, 8)[:, None] == np.asarray(levels)
    features = np.column_stack([np.ones(len(growth)), centered,
                                np.maximum(growth[:, None]-[0., 50., 100.], 0.)/50.,
                                np.tile(np.eye(8), (len(lines), 1)),
                                (base-base.mean(1, keepdims=True)).ravel()/25.,
                                *differences, membership, membership*centered[:, None]])
    return base, features


def objective(coefficients, design, target, weights):
    """Smooth absolute error with unpenalized common intercept."""
    residual = design @ coefficients - target
    length = np.hypot(residual, 1.)
    penalty = coefficients.copy()
    penalty[0] = 0.
    value = weights @ (length-1.) + .001*(penalty @ penalty)
    gradient = design.T @ (weights*residual/length) + .002*penalty
    return value, gradient


def fit(features, errors, pairs):
    """Fit signed growth corrections with equal total weight per drug pair."""
    if (features.ndim != 2 or errors.shape != (len(pairs), 8) or len(features) != errors.size
            or not len(features) or not np.all(features[:, 0] == 1.)
            or not np.isfinite(features).all() or not np.isfinite(errors).all()):
        raise ValueError('Require complete historical errors and a leading intercept')
    _, codes, counts = np.unique(pairs, return_inverse=True, return_counts=True)
    weights = np.repeat(1./(8*len(counts)*counts[codes]), 8)
    start = np.zeros(features.shape[1])
    start[0] = np.median(errors)
    solution = minimize(objective, start, args=(features, errors.ravel(), weights), jac=True,
                        method='BFGS', options=dict(gtol=1.e-10, maxiter=1000))
    # A line search can stall when the remaining decrease is smaller than
    # floating-point precision. Refine near-stationary fits by Newton's method.
    beta = solution.x
    for _ in range(5):
        value, gradient = objective(beta, features, errors.ravel(), weights)
        if not np.isfinite(value) or np.max(np.abs(gradient)) > .001:
            break
        if np.max(np.abs(gradient)) < 1.e-10:
            return beta
        residual = features @ beta - errors.ravel()
        curvature = weights/np.hypot(residual, 1.)**3
        hessian = (features.T*curvature) @ features
        hessian[1:, 1:] += .002*np.eye(len(beta)-1)
        beta = beta - np.linalg.solve(hessian, gradient)
    raise ArithmeticError(solution.message)
