"""Cross-cohort probability mixtures learned from per-marker count error products."""
from itertools import product
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import nnls

BLEND = (0., .5, 1.)
PENALTY = (.00001, .0001, .001, .01)


def simplex(cost):
    """Minimize w' C w on the simplex via a nonnegative least-squares problem.

    Write C = L L'. Minimizing ||L' x - L^-1 1||² over x >= 0 minimizes
    x' C x - 2 sum(x). For x = t w the optimal t is 1/(w' C w), so
    normalization yields exactly the desired minimizer. The first-order
    bound below independently certifies the solution, including boundary optima.
    """
    if (cost.ndim != 2 or not cost.size or cost.shape[0] != cost.shape[1]
            or not np.isfinite(cost).all() or not np.allclose(cost, cost.T, atol=1e-12, rtol=0)):
        raise ValueError('require a symmetric cost matrix')
    try:
        factor = np.linalg.cholesky(cost)
    except np.linalg.LinAlgError as error:
        raise ValueError('cost must be positive definite after regularization') from error
    target = solve_triangular(factor, np.ones(len(cost)), lower=True)
    raw, _ = nnls(factor.T, target, maxiter=20 * len(cost))
    if raw.sum() <= 0:
        raise ArithmeticError('degenerate nonnegative fit')
    w = raw / raw.sum()
    gradient = 2 * (cost @ w)
    gap = max(0., float(gradient @ w - gradient.min()))
    if not (gap < 1e-9 and abs(w.sum() - 1.) < 1e-10 and w.min() >= 0.):
        raise ArithmeticError('uncertified probability weights')
    return w, gap


def normalize(grams, reference):
    """Give each site and each marker weight relative to its empirical reference."""
    if (grams.ndim != 4 or grams.shape[1] != 6 or grams.shape[2] != grams.shape[3]
            or not np.isfinite(grams).all()):
        raise ValueError('expected finite cohort-by-marker product matrices')
    scale = np.maximum(grams[:, :, reference, reference], 1e-6)
    return grams / scale[:, :, None, None]


def weight_bank(mean, b, penalty):
    shared = mean.mean(0)
    cost = (1-b) * shared + penalty * np.eye(len(shared))
    if b == 0:
        w, gap = simplex(cost)
        return np.tile(w, (6, 1)), gap
    fits = [simplex(cost + b*individual) for individual in mean]
    return np.stack([w for w, _ in fits]), max(gap for _, gap in fits)


def choose(scores):
    low = min(scores.values())
    tied = [key for key, value in scores.items() if value <= low + 1e-12]
    return min(tied, key=lambda pair: (pair[0], -pair[1]))


def select(grams, held, allowed, reference, blends=BLEND, penalties=PENALTY):
    """Exclude the receiving cohort before all scaling and inner model choices."""
    training = grams if held is None else np.delete(grams, held, axis=0)
    if len(training) < 2 or len(set(allowed)) != len(allowed):
        raise ValueError('require multiple training sites and distinct forecast indices')
    bank = normalize(training, reference)[:, :, allowed, :][:, :, :, allowed]
    inner = []
    means = [np.delete(bank, i, axis=0).mean(0) for i in range(len(bank))]
    scores = {}
    max_gap = 0.
    for b, penalty in product(blends, penalties):
        losses = []
        for mean, validation in zip(means, bank, strict=True):
            w, gap = weight_bank(mean, b, penalty)
            max_gap = max(max_gap, gap)
            losses.append(np.einsum('mi,mij,mj->m', w, validation, w))
        scores[b, penalty] = float(np.mean(losses))
        inner.append(dict(blend=b, penalty=penalty, mean=scores[b, penalty],
                          marker_losses=np.asarray(losses).tolist()))
    b, penalty = choose(scores)
    weights, gap = weight_bank(bank.mean(0), b, penalty)
    full = np.zeros((6, grams.shape[-1]))
    full[:, allowed] = weights
    return full, dict(blend=b, penalty=penalty, max_gap=max(max_gap, gap), inner=inner)


def combine(cdf, weights):
    """Combine count distributions for one marker without moving probability mass."""
    if (weights.ndim != 2 or cdf.ndim != 3 or weights.shape[1] != len(cdf)
            or np.min(weights) < 0 or np.max(abs(weights.sum(1) - 1)) >= 1e-10
            or not np.isfinite(weights).all()):
        raise ValueError('mixtures require nonnegative weights summing to one')
    return np.tensordot(weights, cdf, axes=(1, 0))


def expand_products(gram, weights):
    """Append the errors of fixed mixtures to a single-marker error matrix."""
    cross = weights @ gram
    corner = cross @ weights.T
    return np.block([[gram, cross.T], [cross, (corner + corner.T) * .5]])
