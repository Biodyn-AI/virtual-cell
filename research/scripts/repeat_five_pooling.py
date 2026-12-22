"""Estimate how much to borrow from peers by hiding measured reference cells."""
import numpy as np
from scipy.special import softmax

from scripts.repeat_five_cdf import integral
from scripts.repeat_five_shift import levels
from scripts.repeat_surface_score import GRID, WIDTHS

METHODS = ('pool_equal', 'pool_steep', 'pool_rotated', 'pool_common',
           'pool_external', 'pool_half', 'pool_uniform', 'pool_joint')
LOG_GRID = np.log1p(GRID)
PRIOR = (LOG_GRID[1:] + LOG_GRID[:-1]) / (2 * LOG_GRID[-1])


def profile(x, q):
    v = np.vstack((x, q)).astype(float)
    if x.shape != (128, 5) or v.shape[1] != 5 or not np.isfinite(v).all() or v.min() < 0:
        raise ValueError('Require reference and query counts on five markers')
    return np.r_[np.log1p(v).mean(0), (v > 0).mean(0)]


def peer_weights(visible, slope=1.):
    if len(visible) < 2 or visible.shape[1:] != (10,) or not np.isfinite(visible).all():
        raise ValueError('At least two ten-component profiles required')
    z = (visible - visible.mean(0)) / np.maximum(.05, visible.std(0))
    log_weights = -slope * np.mean((z[:, None] - z[None, :])**2, axis=-1)
    np.fill_diagonal(log_weights, -np.inf)
    return softmax(log_weights, axis=1)


def leave_out(y, w):
    """Omit the full weight of each measured cell while retaining the prior."""
    numerator = w[:, None, None] * (y[:, :, None] <= GRID[:-1])
    held = numerator.sum(0) + .25 * PRIOR - numerator
    return held / (.25 + w.sum() - w[:, None, None])


def optimum(curvature, benefit):
    fraction = np.zeros_like(benefit, dtype=float)
    np.divide(benefit, curvature, out=fraction, where=curvature > 0)
    fraction = fraction.clip(0, 1)
    grad = curvature * fraction - benefit
    gap = np.maximum(grad * fraction, grad * (fraction - 1.)).max()
    return fraction, float(gap)


def fit(y, weights, peers):
    own = np.stack([levels(v, w) for v, w in zip(y, weights, strict=True)])
    target = np.einsum('ij,jmk->imk', peers, own)
    curvature, benefit = np.zeros((2, 6))
    direct = np.zeros((3, 6))
    gap = 0.
    for values, w, peer in zip(y, weights, target, strict=True):
        reduced = leave_out(values, w)
        indicator = values[:, :, None] <= GRID[:-1]
        # Check both endpoints of the row order without subtraction.
        for i in [0, len(w)-1]:
            keep = np.arange(len(w)) != i
            explicit = (np.einsum('ijk,i->jk', indicator[keep], w[keep]) + .25 * PRIOR)
            expected = explicit / (.25 + w[keep].sum())
            gap = max(gap, abs(reduced[i] - expected).max())
        delta = peer - reduced
        residual = indicator - reduced
        curvature += ((delta**2) @ WIDTHS).mean(0)
        benefit += ((residual * delta) @ WIDTHS).mean(0)
        for j, a in enumerate((0., .5, 1.)):
            error = (1 - a) * reduced + a * peer - indicator
            direct[j] += (error**2 @ WIDTHS).mean(0)
    # A second calculation from the three losses checks the full quadratic.
    c = 2 * (direct[0] + direct[2] - 2 * direct[1])
    d = .5 * (direct[0] + c - direct[2])
    a, certificate = optimum(curvature, benefit)
    shared, shared_gap = optimum(curvature.sum(keepdims=True), benefit.sum(keepdims=True))
    gap = max(gap, certificate, shared_gap, abs(c - curvature).max(), abs(d - benefit).max())
    if not gap < 1e-10:
        raise ArithmeticError('Deletion or objective discrepancy')
    return own, target, a, shared, float(gap)


def pooling(y, w, visible):
    if y.shape != (len(visible), 128, 6) or w.shape != y.shape[:2]:
        raise ValueError('Unaligned cohort')
    stats, panels = {}, {}

    def add(key, own, target, a, err):
        fraction = np.broadcast_to(a, (6,))
        panels[key] = own * (1.-fraction[:, None]) + target * fraction[:, None]
        stats[key] = dict(fraction=fraction.tolist(), gap=err)

    for name, slope, z, weights in [
            ('pool_equal', 0., visible, w), ('pool_steep', 4., visible, w),
            ('pool_rotated', 1., np.roll(visible, 1, axis=0), w),
            ('pool_uniform', 1., visible, np.ones_like(w)), ('pool_joint', 1., visible, w)]:
        peers = peer_weights(z, slope)
        own, target, a, shared, err = fit(y, weights, peers)
        add(name, own, target, a, err)
        if name == 'pool_joint':
            add('pool_common', own, target, shared, err)
            add('pool_external', own, target, 1., err)
            add('pool_half', own, target, a / 2., err)
    return np.stack([panels[k] for k in METHODS], axis=1), stats


def apply(cuts, p):
    if (p.ndim != 3 or p.shape[1:] != (6, 16) or not len(p)
            or not np.isfinite(p).all() or p.min() < 0 or abs(p.mean(0) - 1/16).max() > 1e-10
            or abs(p.sum(2) - 1).max() > 1e-10 or cuts.shape != (len(METHODS), 6, 64)
            or not 0 <= cuts.min() <= cuts.max() <= 1.+1e-12 or np.diff(cuts, axis=-1).min() < -1e-12):
        raise ValueError('Invalid bin predictions or probability limits')
    predictions = np.empty((len(cuts), len(p), 6, 64))
    lo = np.arange(16)[:, None] / 16.
    gap = 0.
    for k, limits in enumerate(cuts):
        for j, target in enumerate(limits):
            values = integral(p[:, j], target)
            edges = np.r_[0., target, 1.]
            overlap = np.minimum(lo + 1/16., edges[1:]) - np.maximum(lo, edges[:-1])
            bins = p[:, j] @ (16 * overlap.clip(0.))
            gap = max(gap, abs(bins.sum(1) - 1.).max(), abs(values.mean(0) - target).max(),
                      abs(bins.cumsum(1)[:, :-1] - values).max())
            predictions[k, :, j] = values
    if not gap < 1e-9:
        raise ArithmeticError('Marginal or interval reconstruction error')
    return predictions.clip(0., 1.), float(gap)
