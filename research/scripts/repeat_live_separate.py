"""Fit image-level split incidence separately from within-image risk contrasts."""

import numpy as np


def _images(prob, field, hour):
    p, field, hour = np.asarray(prob), np.asarray(field), np.asarray(hour, dtype=float)
    if (p.ndim != 2 or not p.size or p.dtype.kind not in "fiub"
            or not (p.min() >= 0 and p.max() <= 1)
            or field.shape != (len(p),) or hour.shape != field.shape
            or not np.isfinite(hour).all()
            or (field.dtype.kind in "if" and not np.isfinite(field).all())):
        raise ValueError("Require one field, issue hour and valid probability vector per cell")
    _, unit, size = np.unique(field, return_inverse=True, return_counts=True)
    clocks, tick = np.unique(hour, return_inverse=True)
    keys, image, counts = np.unique(unit*len(clocks) + tick, return_inverse=True, return_counts=True)
    mass = 1. / (len(size)*size[keys // len(clocks)])
    return p, image, counts, mass


def _solve(gram):
    """Minimize a convex quadratic on the simplex using an active set."""
    n = len(gram)
    w = np.full(n, 1/n)
    span = np.ptp(gram)
    if span == 0:
        return w
    # Subtracting a common constant leaves the simplex optimum unchanged.
    q = ((gram+gram.T)/2-gram.mean()) / span
    tolerance = 1e-10 + 64*np.spacing(abs(gram).max())/span
    active = np.ones(n, dtype=bool)
    for _ in range(10*n + 20):
        # Solve the equality-constrained optimum on this face. Least squares
        # permits duplicate forecasts without a penalty on their weights.
        ids = np.flatnonzero(active)
        kkt = np.ones((len(ids)+1, len(ids)+1))
        kkt[:-1, :-1] = q[np.ix_(ids, ids)]
        kkt[-1, -1] = 0.
        solution = np.linalg.lstsq(kkt, np.r_[np.zeros(len(ids)), 1.], rcond=None)[0][:-1]
        negative = solution < -1e-12
        if negative.any():
            # Move only as far as the first binding nonnegativity constraint.
            current = w[ids]
            step = np.min(current[negative] / (current[negative] - solution[negative]))
            w[ids] = current + step*(solution-current)
            active = w > 1e-13
            w[~active] = 0.
        else:
            w[ids] = np.maximum(0., solution)
        w /= w.sum()
        slope = 2*(q @ w)
        # The best vertex of the tangent plane certifies the remaining gap.
        best = slope.argmin()
        gap = w @ slope - slope[best]
        if gap <= tolerance:
            return w
        if not negative.any() or step == 0:
            # Nearly identical methods can make the face singular. Use exact
            # line search toward the best vertex before reopening that face.
            direction = -w
            direction[best] += 1.
            curvature = 2*direction @ q @ direction
            w += min(1., gap/max(gap, curvature))*direction
            active = w > 0
    raise ArithmeticError("No certified simplex optimum")


def fit(prob, field, hour, y, *, separate=True):
    """Minimize equal-field Brier loss before enforcing the probability bounds."""
    p, image, counts, mass = _images(prob, field, hour)
    y = np.asarray(y, dtype=float)
    if y.shape != (len(p),) or not np.isin(y, [0., 1.]).all():
        raise ValueError("Require one binary outcome per cell")
    # Image means and centered residuals are orthogonal because all cells
    # in an image have the same weight. Each field has total mass 1/F.
    means = np.column_stack([np.bincount(image, weights=col-y) for col in p.T]) / counts[:, None]
    between = means.T @ (means * (counts*mass)[:, None])
    within = np.zeros_like(between)
    for start in range(0, len(p), 16384):
        rows = slice(start, start+16384)
        ids = image[rows]
        residual = p[rows] - y[rows, None] - means[ids]
        within += residual.T @ (residual * mass[ids, None])
    if separate:
        return np.stack([_solve(between), _solve(within)])
    return np.tile(_solve(between+within), (2, 1))


def predict(prob, field, hour, weights):
    """Project onto [0,1] at each cell while preserving the desired image mean."""
    p, image, counts, _ = _images(prob, field, hour)
    w = np.asarray(weights, dtype=float)
    if (w.shape != (2, p.shape[1]) or w.min() < 0
            or not np.allclose(w.sum(1), 1., atol=1e-12, rtol=0.)):
        raise ValueError("Require two probability vectors over the methods")
    level = p @ w[0]
    if np.array_equal(w[0], w[1]):
        return level
    target = np.bincount(image, weights=level)
    risk = p @ w[1]
    # Euclidean projection shifts all cells in an image by the same amount
    # before clipping. Find that shift by monotone bisection over all images.
    lo, hi = -np.ones(len(counts)), np.ones(len(counts))
    for _ in range(55):
        shift = (lo+hi)/2
        total = np.bincount(image, weights=np.clip(risk+shift[image], 0., 1.))
        lo = np.where(total < target, shift, lo)
        hi = np.where(total < target, hi, shift)
    shift[target <= 0.] = -1.
    shift[target >= counts] = 1.
    return np.clip(risk+shift[image], 0., 1.)
