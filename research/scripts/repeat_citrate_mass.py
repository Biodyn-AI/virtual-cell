"""Calibrate relative citrate profiles with a smooth absolute loss and measured mass."""
import numpy as np

from scripts.repeat_citrate_condensation import normalized


def _solve(x, y, prior, weights):
    """Eliminate the slopes and intercept before fitting one bounded precursor weight."""
    # The effective weights differ by channel after the first robust update.
    xtw = x.T[None, :, :]*weights.T[:, None, :]
    gram = xtw @ x + np.diag([0.] + [2.]*(x.shape[1]-1))
    response = np.stack((y.T, prior.T), axis=-1)
    coefs = np.linalg.solve(gram, xtw @ response)
    residual = response - x @ coefs
    cross = (weights.T*prior.T)[:, :, None]*residual
    numerator, denominator = cross.sum((0, 1))
    beta = np.clip(numerator/denominator, 0., 1.) if denominator > 1e-14 else 0.
    return (coefs[:, :, 0]-beta*coefs[:, :, 1]).T, beta


def forecast(x, y, prior, mass, donors, held, *, weighted=True, robust=True, anchor=True):
    """Fit on complete training donors and predict the conditional labeled profile."""
    n = len(donors)
    if (x.shape != (n, 17) or y.shape != (n, 6) or prior.shape != y.shape
            or mass.shape != (n,) or donors.shape != (n,) or held.shape != (n,)
            or held.dtype != np.bool_ or held.all() or not held.any()
            or np.intersect1d(donors[held], donors[~held]).size
            or not np.isfinite(x).all() or x.min() < 0
            or not (mass.min() > 0 and mass.max() <= 1)):
        raise ValueError('Require disjoint donors, nonnegative features and positive labeled mass')
    train = ~held
    target = y[train]
    for fractions in (target, prior):
        if (fractions.min() < 0 or not np.isfinite(fractions).all()
                or not np.allclose(fractions.sum(1), 1., atol=1e-10, rtol=0.)):
            raise ValueError('Require normalized nonnegative profiles')
    precursor = prior if anchor else np.zeros_like(prior)
    _, index, counts = np.unique(donors[train], return_inverse=True, return_counts=True)
    weight = 1./(counts[index]*len(counts))
    terms = np.sqrt(x)
    terms -= weight @ terms[train]
    sd = np.sqrt(weight @ (terms[train]**2))
    design = np.column_stack((np.ones(n), terms/np.where(sd > 1e-12, sd, 1.)))
    if weighted:
        weight *= mass[train]
        weight /= weight.sum()
    # Each iteration minimizes a quadratic upper bound tight at the previous
    # residual. The derivative of the smooth loss determines the reweighting.
    residual = np.zeros_like(target)
    for _ in range(500):
        effective = weight[:, None]/np.hypot(1., residual/.03)
        slopes, beta = _solve(design[train], target, precursor[train], effective)
        updated = design[train] @ slopes + beta*precursor[train] - target
        if not robust or np.max(np.abs(updated-residual)) < 1e-11:
            break
        residual = updated
    else:
        raise ArithmeticError('Citrate profile fit did not converge')
    fitted = design[held] @ slopes + beta*precursor[held]
    return normalized(np.maximum(fitted, 0.)), beta
