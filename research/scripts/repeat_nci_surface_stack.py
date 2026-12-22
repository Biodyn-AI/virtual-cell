"""Calibrate mixtures of historical growth predictions on disjoint drug pairs."""
from hashlib import sha256

import numpy as np
from scipy.optimize import minimize


def folds(pairs):
    """Use one assignment per unordered drug pair across laboratories."""
    keys, index = np.unique(pairs, return_inverse=True)
    split = [int(sha256(('dose232/'+str(k)).encode()).hexdigest()[:16],16)%5 for k in keys]
    return np.array(split)[index]


def _solve(x, y, weight):
    # Penalize extreme weights slightly, on the growth percentage-point scale.
    # Subtract the first predictor to keep gradients well scaled on the simplex.
    y = y - x[:, 0]
    x = x - x[:, :1]
    n = x.shape[1]

    def value(w):
        delta = x @ w - y
        error = np.hypot(delta, .05)
        cost = weight @ error + .001*(w @ w)
        gradient = x.T @ (weight*delta/error) + .002*w
        return cost, gradient

    optimum = minimize(value, np.full(n,1/n), jac=True, method='SLSQP',
                       bounds=[(0.,1.)]*n, constraints={'type':'eq','fun':lambda w:w.sum()-1.,
                                                       'jac':lambda w:np.ones_like(w)},
                       options={'ftol':1.e-10, 'maxiter':500})
    if not optimum.success or not np.isclose(optimum.x.sum(),1.) or optimum.x.min() < -1.e-10:
        raise ValueError(optimum.message)
    w = np.maximum(0., optimum.x)
    return w/w.sum()


def learn(z, y, pairs, *, by_dose):
    """Allow one simplex per position or pool all positions together."""
    if (z.ndim != 3 or z.shape[:2] != (len(pairs),8) or y.shape != z.shape[:2] or z.shape[2] < 2
            or not len(z) or not np.isfinite(z).all() or not np.isfinite(y).all()):
        raise ValueError('Require matching complete eight-position forecasts and labels')
    _, idx, sizes = np.unique(pairs, return_inverse=True, return_counts=True)
    mass = 1./(len(sizes)*sizes[idx])
    if by_dose:
        return np.stack([_solve(z[:,j], y[:,j], mass) for j in range(8)])
    shared = _solve(z.reshape(-1,z.shape[-1]), y.ravel(), np.repeat(mass/8,8))
    return np.broadcast_to(shared,(8,len(shared))).copy()


def predict(z, weights):
    if (z.ndim != 3 or z.shape[1:] != weights.shape or z.shape[1] != 8
            or not np.allclose(weights.sum(1),1.) or weights.min() < 0
            or not np.isfinite(z).all()):
        raise ValueError('Require one convex mixture per position')
    return np.einsum('ndm,dm->nd',z,weights)


def crossfit(z, y, pairs, *, by_dose):
    assigned = folds(pairs)
    if len(set(assigned)) != 5:
        raise ValueError('All five calibration folds must be populated')
    forecasts = np.empty_like(y,dtype=float)
    fitted = []
    for fold in range(5):
        test = assigned == fold
        w = learn(z[~test], y[~test], pairs[~test], by_dose=by_dose)
        forecasts[test] = predict(z[test],w)
        fitted.append(w)
    return forecasts, np.stack(fitted)
