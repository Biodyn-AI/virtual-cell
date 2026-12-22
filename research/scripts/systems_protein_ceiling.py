"""Hindsight bounds for shared or marker-specific mixtures of rank errors."""
import numpy as np
from scipy.optimize import minimize
from scripts.repeat_five_simplex import simplex


def products(loss, n):
    """Recover every empirical error product and replay the other quartiles."""
    pairs = n * (n - 1) // 2
    if n < 2 or loss.ndim != 2 or loss.shape[1] != n + 3 * pairs or not np.isfinite(loss).all():
        raise ValueError('Incomplete single and pair losses')
    i, j = np.triu_indices(n, 1)
    singles = loss[:, :n]
    gram = np.empty((len(loss), n, n))
    gram[:, np.arange(n), np.arange(n)] = singles
    cross = 2 * loss[:, n:n + pairs] - .5 * (singles[:, i] + singles[:, j])
    gram[:, i, j] = gram[:, j, i] = cross
    gap = 0.
    for k, p in enumerate((.25, .75), start=1):
        estimate = singles[:, i] * p**2 + singles[:, j] * (1 - p)**2 + (2 * p * (1 - p)) * cross
        gap = max(gap, float(abs(estimate - loss[:, n + k * pairs:n + (k + 1) * pairs]).max()))
    if gap > 2e-14:
        raise ValueError('Quartile products disagree')
    return gram, gap


def personal(gram, weights):
    """Apply each fixed solution to a participant, weighting all markers equally."""
    columns = weights.transpose(1, 0, 2)
    return ((columns @ gram) * columns).sum(2).mean(0)


def floor(products):
    if (products.ndim != 4 or products.shape[-1] != products.shape[-2] or not products.size
            or not np.isfinite(products).all()
            or np.max(abs(products - products.swapaxes(2, 3))) > 1e-12):
        raise ValueError('Need finite symmetric site and marker products')
    minimum = float(np.linalg.eigvalsh(products).min())
    if minimum < -1e-9:
        raise ValueError('Indefinite products')
    return min(0., minimum) - 1e-11


def certificate(grams, w, dual, separate, eigen_floor):
    """Unpenalized lower and upper loss bounds, irrespective of how weights were found.

    A convex combination of the site losses underestimates their maximum.
    Replace each quadratic in that combination by its tangent and minimize
    the linear part at a simplex vertex. The squared simplex diameter is 2.
    """
    s, m, n, _ = grams.shape
    if (w.shape != (m, n) or dual.shape != (s,) or not np.all(np.isfinite(w))
            or not np.all(np.isfinite(dual)) or min(w.min(), dual.min()) < 0
            or np.max(abs(w.sum(1) - 1)) > 1e-12 or abs(dual.sum() - 1) > 1e-12
            or (not separate and not (w == w[0]).all()) or eigen_floor > 0):
        raise ValueError('Infeasible simplex certificate')
    direction = (grams @ w[..., None])[..., 0]
    costs = (direction * w).sum(2).mean(1)
    gradient = 2 * np.einsum('s,smi->mi', dual, direction)
    linear = gradient.min(1).mean() if separate else gradient.mean(0).min()
    lower = float(linear - dual @ costs + 2 * eigen_floor - 1e-12)
    return lower, float(costs.max())


def optimum(grams, separate, eigen_floor=None):
    """Seek dual weights on sites using exact simplex subproblems and their slopes."""
    if eigen_floor is None:
        eigen_floor = floor(grams)
    sites, markers, n, _ = grams.shape
    ridge = np.eye(n) * 1e-10
    start = np.ones(sites) / sites
    best = None

    def objective(raw, scale):
        nonlocal best
        alpha = raw.clip(min=0.)
        alpha /= alpha.sum()
        joint = np.einsum('s,smij->mij', alpha, grams)
        if separate:
            w = np.stack([simplex(q + ridge)[0] for q in joint])
        else:
            shared = simplex(joint.mean(0) + ridge)[0]
            w = np.tile(shared, (markers, 1))
        lo, hi = certificate(grams, w, alpha, separate, eigen_floor)
        if best is None or hi - lo < best[3] - best[2]:
            best = w, alpha, lo, hi
        # The slope of the dual at alpha is the vector of site losses at w.
        costs = ((grams @ w[..., None])[..., 0] * w).sum(2).mean(1)
        slope = (1 - costs - (w**2).sum(1).mean() * ridge[0, 0]) * scale
        return float(raw @ slope), slope

    if sites == 1:
        objective(start, 1.)
    else:
        equality = dict(type='eq', fun=lambda x: x.sum() - 1, jac=lambda x: np.ones(sites))
        for scale in (100., 1., 1000.):
            minimize(objective, start, args=(scale,), method='SLSQP', jac=True,
                     bounds=[(0., 1.)] * sites, constraints=equality,
                     options=dict(ftol=1e-14, maxiter=100))
            if best[3] - best[2] < 1e-8:
                break
            start = best[1]
    if not 0 <= best[3] - best[2] < 1e-7:
        raise ArithmeticError(f'Unresolved ratio bounds {best[2:]}')
    return best
