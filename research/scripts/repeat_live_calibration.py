"""Calibrate neural and tree split risks using completed earlier decisions."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def _design(p, offset):
    if p.ndim != 2 or not p.size or not (p.min() >= 0 and p.max() <= 1):
        raise ValueError('Require a matrix of probabilities')
    return np.column_stack((np.ones(len(p)), logit(p.clip(1.e-5, 1.-1.e-5))-offset))


def fit(probabilities, field, y):
    """Estimate an intercept and nonnegative slopes with equal weight per recording."""
    if (y.shape != (len(probabilities),) or field.shape != y.shape
            or not np.array_equal(np.unique(y), [0, 1])):
        raise ValueError('Require one recording and binary outcome per row and both outcomes')
    _, group, counts = np.unique(field, return_inverse=True, return_counts=True)
    mass = len(y)/(len(counts)*counts[group])
    offset = logit(mass @ y / len(y))
    design = _design(probabilities, offset)

    def cost(w):
        logits = offset+design @ w
        loss = mass @ (np.logaddexp(0., logits)-y*logits)+2*(w @ w)
        gradient = design.T @ (mass*(expit(logits)-y))+4*w
        return loss/len(y), gradient/len(y)

    params = np.zeros(design.shape[1])
    fit = minimize(cost, params, jac=True, method='L-BFGS-B',
                   bounds=[(None, None)]+[(0., None)]*(len(params)-1),
                   options={'ftol': 1.e-15, 'gtol': 1.e-11, 'maxiter': 500})
    w = fit.x
    _, gradient = cost(w)
    # A positive derivative at an active lower bound is consistent with optimality.
    gradient[1:] = np.where(w[1:] == 0., gradient[1:].clip(max=0.), gradient[1:])
    if not np.isfinite(w).all() or not np.max(np.abs(gradient)) < 1.e-7:
        raise ArithmeticError('Calibration did not reach a constrained optimum')
    return offset, w


def predict(probabilities, offset, weights):
    return expit(offset+_design(probabilities, offset) @ weights)
