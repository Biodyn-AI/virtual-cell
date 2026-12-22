"""Robust conditional spectra, with exact conservation across the six fitted channels."""
import numpy as np

from scripts.repeat_citrate_joint import _minimum
from scripts.repeat_citrate_condensation import normalized


def _quadratic(design, targets, weights, closed):
    """Eliminate all regression terms, then solve the small template simplex."""
    width = design.shape[1]
    weighted = design.T[None, :, :]*weights.T[:, None, :]
    gram = weighted@design + np.diag([0.]+[2.]*(width-1))
    response = targets.transpose(1, 0, 2)
    slopes = np.linalg.solve(gram, weighted@response)
    if closed:
        # A shared Lagrange multiplier makes the six channel slopes sum to zero.
        # Apply the same projection to the outcome and each template direction.
        inverse = np.linalg.inv(gram)
        multiplier = np.linalg.solve(inverse.sum(0), slopes.sum(0))
        slopes -= inverse@multiplier
    k = targets.shape[2]-1
    if not k:
        return slopes[:, :, 0].T, np.empty(0)
    residual = response-design@slopes
    cross = np.einsum('cnk,cn,cnj->kj', response[:, :, 1:], weights.T, residual)
    beta = _minimum(cross[:, 1:], cross[:, 0], np.vstack([np.zeros(k), np.eye(k)]))
    return (slopes[:, :, 0]-slopes[:, :, 1:]@beta).T, beta


def forecast(x, y, basis, mass, donors, held, *, h=.03, closed=True, weighted=True):
    """Keep donors disjoint. Only measured inputs and precursor profiles enter at test time."""
    n = len(donors)
    if (x.ndim != 2 or x.shape[0] != n or not np.isfinite(x).all() or x.min() < 0
            or y.shape != (n, 6) or basis.ndim != 3 or basis.shape[0] != n
            or basis.shape[2] != 6 or basis.shape[1] > 3 or mass.shape != (n,)
            or not (mass.min() > 0 and mass.max() <= 1.) or donors.shape != (n,)
            or held.shape != (n,) or held.dtype != np.bool_ or held.all() or not held.any()
            or np.intersect1d(donors[held], donors[~held]).size
            or (h is not None and not (0 < h < np.inf))):
        raise ValueError('Require valid measured features, positive mass and separate donors')
    train = ~held
    for profiles in (y[train], basis):
        if (not np.isfinite(profiles).all() or (profiles < 0.).any()
                or not np.allclose(profiles.sum(-1), 1., atol=1.e-10, rtol=0.)):
            raise ValueError('Require valid nonnegative spectra summing to one')

    _, code, count = np.unique(donors[train], return_inverse=True, return_counts=True)
    wt = 1./(count[code]*len(count))
    z = np.sqrt(x)
    z -= wt@z[train]
    sd = np.sqrt(wt@(z[train]**2))
    design = np.column_stack((np.ones(n), z/np.where(sd > 1.e-12, sd, 1.)))
    if weighted:
        wt *= mass[train]
        wt /= wt.sum()

    # Working around the uniform composition makes closure a homogeneous constraint.
    profiles = basis.transpose(0, 2, 1)-1./6.
    targets = np.concatenate((y[train, :, None]-1./6., profiles[train]), axis=2)
    residual = np.zeros_like(y[train])
    for step in range(1, 1001):
        effective = np.broadcast_to(wt[:, None], residual.shape)
        if h is not None:
            effective = effective/np.hypot(1., residual/h)
        coefficients, beta = _quadratic(design[train], targets, effective, closed)
        fitted = 1./6. + design@coefficients + profiles@beta
        update = fitted[train]-y[train]
        if h is None or np.max(abs(update-residual)) < 1.e-11:
            break
        residual = update
    else:
        raise ArithmeticError('Conditional spectrum did not converge')

    # Check first-order optimality independently of the reweighted normal equations.
    score = wt[:, None]*update
    if h is not None:
        score /= np.hypot(1., update/h)
    gradient = design[train].T@score
    gradient[1:] += 2.*coefficients[1:]
    if closed:
        gradient -= gradient.mean(1, keepdims=True)
    template = np.einsum('njk,nj->k', profiles[train], score)
    gap = template@beta-min([0., *template])
    raw = fitted[held]
    checks = dict(steps=step, beta=beta.tolist(), imbalance=float(np.max(abs(raw.sum(1)-1.))),
                  negative=int((raw < 0).sum()), stationarity=float(max(abs(gradient).max(), gap)))
    return normalized(raw.clip(min=0.)), checks
