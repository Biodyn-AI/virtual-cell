"""Predict positive labeled citrate fractions using measured precursor spectra."""
import numpy as np
from scipy.special import log_softmax, softmax


def _design(x, spectra):
    # Each measured feature has one coefficient per channel. A template's
    # coefficient is shared across all six channels.
    features = (x[:, None, :, None] * np.eye(6)[None, :, None, :]).reshape(len(x), 6, -1)
    return np.concatenate([features, spectra.swapaxes(1, 2)], axis=-1)


def _evaluate(theta, design, y, weights, curvature, offset):
    logp = log_softmax(design @ theta + offset, axis=1)
    probability = np.exp(logp)
    error = (probability - y) * weights[:, None]
    objective = -(weights @ (y * logp).sum(1)) + .5 * (curvature @ theta**2)
    gradient = np.einsum('nck,nc->k', design, error) + curvature * theta
    return objective, gradient, probability


def loss(theta, x, y, spectra, weights, penalty):
    """Objective in coefficients centered on the equal template prior."""
    curvature = np.r_[np.full(6, .0001), np.full((x.shape[1]-1)*6, penalty),
                      np.full(spectra.shape[1], .01)]
    return _evaluate(theta, _design(x, spectra), y, weights, curvature, spectra.sum(1)*.5)[:2]


def _solve(design, y, weights, penalty, offset, channels):
    curvature = np.r_[np.full(6, .0001), np.full(design.shape[2]-channels-6, penalty),
                      np.full(channels, .01)]
    theta = np.zeros(len(curvature))
    for step in range(60):
        value, gradient, p = _evaluate(theta, design, y, weights, curvature, offset)
        if abs(gradient).max() < 1.e-11:
            return theta, float(abs(gradient).max()), step
        # The softmax Hessian is the probability-weighted covariance of the
        # six design rows, averaged over the training specimens.
        centered = design - np.einsum('nck,nc->nk', design, p)[:, None, :]
        weighted = centered * np.sqrt(weights[:, None, None] * p[:, :, None])
        flat = weighted.reshape(-1, len(theta))
        direction = np.linalg.solve(flat.T @ flat + np.diag(curvature), gradient)
        for rate in .5**np.arange(30):
            candidate = theta - rate*direction
            updated = _evaluate(candidate, design, y, weights, curvature, offset)[0]
            if updated <= value - 1.e-4*rate*(gradient @ direction) + 1.e-14:
                theta = candidate
                break
        else:
            raise ArithmeticError('No Newton step accepted')
    raise ArithmeticError('No stationary composition')


def forecast(x, y, basis, mass, donors, held, *, template='free', penalty=.1, weighted=True):
    """Train without any outcomes from the person whose fragments are predicted."""
    n = len(x)
    if (held.dtype != np.bool_ or held.shape != (n,) or not held.any() or held.all()
            or donors.shape != (n,) or np.intersect1d(donors[held], donors[~held]).size
            or y.shape != (n, 6) or basis.shape != (n, 2, 6) or x.ndim != 2 or mass.shape != (n,)
            or template not in ('free', 'fixed', 'absent') or not 0 < penalty < np.inf
            or not np.isfinite(x).all() or x.min() < 0 or not (mass.min() > 0 and mass.max() <= 1)):
        raise ValueError('Require separate donors and finite measured inputs')
    train = ~held
    for profiles in (y[train], basis):
        if (not np.isfinite(profiles).all() or profiles.min() < 0 or
                not np.allclose(profiles.sum(-1), 1., atol=1e-10, rtol=0)):
            raise ValueError('Invalid conditional composition')
    _, code, count = np.unique(donors[train], return_inverse=True, return_counts=True)
    wt = 1. / (count[code]*len(count))
    z = np.sqrt(x)
    z -= wt @ z[train]
    sd = np.sqrt(wt @ z[train]**2)
    features = np.column_stack((np.ones(n), z/np.where(sd > 1e-12, sd, 1.)))
    if weighted:
        wt *= mass[train]
        wt /= wt.sum()

    log_basis = np.log(.99*basis + .01/6.)
    beta = np.full(2, 0. if template == 'absent' else .5)
    offset = np.einsum('nmc,m->nc', log_basis, beta)
    width = 2 if template == 'free' else 0
    design = _design(features, log_basis[:, :width])
    theta, gradient, steps = _solve(design[train], y[train], wt, penalty, offset[train], width)
    if width:
        beta += theta[-width:]
    q = softmax(design[held] @ theta + offset[held], axis=1)
    if not np.isfinite(q).all() or q.min() <= 0.:
        raise ArithmeticError('Invalid predicted composition')
    return q, dict(beta=beta.tolist(), gradient=gradient, steps=steps)
