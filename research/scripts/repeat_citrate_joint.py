"""Fit precursor composition and reliability jointly, with a local ridge correction."""
from itertools import combinations

import numpy as np

from scripts.repeat_citrate_condensation import normalized


def _minimum(gram, linear, vertices):
    """Minimize a convex quadratic on the hull of at most four vertices."""
    # The optimum is stationary on its smallest face. Enumerating all 15
    # nonempty faces also handles collinear profiles without optimizer tuning.
    best, cost = None, np.inf
    for size in range(1, len(vertices)+1):
        for face in combinations(vertices, size):
            v = np.stack(face)
            anchor = v[0]
            direction = v[1:]-anchor
            if size == 1:
                b = anchor
            else:
                h = direction @ gram @ direction.T
                rhs = direction @ (linear-gram @ anchor)
                u = np.linalg.lstsq(h, rhs, rcond=None)[0]
                if u.min() < 0 or u.sum() > 1:
                    continue
                b = np.r_[1.-u.sum(), u] @ v
            value = b @ gram @ b - 2*linear @ b
            if value < cost:
                best, cost = b, value
    return best


def forecast(x, y, profiles, mass, donors, held, *, mode='joint'):
    """Fit one nonnegative weight per profile and return the relative spectrum."""
    n = len(donors)
    choices = {'joint': [0, 1, 2, 3], 'endpoints': [0, 2, 3], 'single': [0, 1],
               'no_profile': [0], 'full_weight': [1, 2, 3]}
    if (mode not in choices or x.shape != (n, 17) or y.shape != (n, 6)
            or profiles.shape != (n, 3, 6) or mass.shape != (n,) or donors.shape != (n,)
            or held.shape != (n,) or held.dtype != np.bool_ or held.all() or not held.any()
            or np.intersect1d(donors[held], donors[~held]).size
            or not np.isfinite(x).all() or x.min() < 0
            or not (mass.min() > 0 and mass.max() <= 1)):
        raise ValueError('Require a known fit, valid features and separate donors')
    train = ~held
    for fractions in (y[train], profiles):
        if (fractions.min() < 0 or not np.isfinite(fractions).all()
                or not np.allclose(fractions.sum(-1), 1., atol=1e-10, rtol=0.)):
            raise ValueError('Require normalized nonnegative profiles')
    _, index, counts = np.unique(donors[train], return_inverse=True, return_counts=True)
    w = 1./(counts[index]*len(counts))
    z = np.sqrt(x)
    z -= w @ z[train]
    sd = np.sqrt(w @ (z[train]**2))
    z = np.column_stack([np.ones(n), z/np.where(sd > 1.e-12, sd, 1.)])
    w *= mass[train]
    w /= w.sum()

    # Ridge is linear in both the observed spectrum and the three templates.
    # Eliminate the intercept and slopes once for all feasible coefficients.
    weighted = z[train].T*w
    smoother = z @ np.linalg.solve(weighted @ z[train]+np.diag([0.]+[2.]*17), weighted)
    fitted = smoother @ y[train]
    delta = profiles - (smoother @ profiles[train].reshape(len(w), -1)).reshape(n, 3, 6)
    gram = np.einsum('n,nij,nkj->ik', w, profiles[train], delta[train])
    linear = np.einsum('n,nij,nj->i', w, profiles[train], y[train]-fitted[train])
    vertices = np.vstack([np.zeros(3), np.eye(3)])[choices[mode]]
    weights = _minimum(gram, linear, vertices)
    predicted = fitted[held] + np.einsum('nij,i->nj', delta[held], weights)
    return normalized(np.maximum(predicted, 0.)), weights
