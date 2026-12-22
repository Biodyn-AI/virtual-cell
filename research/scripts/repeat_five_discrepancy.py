"""Estimate conditional count errors on nested, simultaneous person-level masks."""
import numpy as np

from scripts import repeat_five_matched as matched
from scripts.repeat_five_component import project
from scripts.repeat_surface_score import GRID, WIDTHS

SOURCES = ('grid_source', 'retrieval_source')
METHODS = ('discrepancy_average', 'discrepancy_shared', 'discrepancy_main',
           'discrepancy_shuffle', 'discrepancy_difference', 'discrepancy_linear',
           'discrepancy_half', 'discrepancy_scaled', 'discrepancy_joint')
SHUFFLE = np.random.default_rng(540).permutation(32)


def reduced(x, y, order, i, j):
    """Remove two complete blocks at once. The same fit predicts both blocks."""
    n = len(y)
    if (not 0 <= i < j < 4 or x.shape != (n, 128, 30) or y.shape != (n, 128, 6)
            or order.shape != (4, n, 32) or order.dtype.kind not in 'ui'
            or not np.all(np.sort(order.transpose(1, 0, 2).reshape(n, 128)) == np.arange(128))):
        raise ValueError('Require two distinct ordered blocks in a partition of 128 rows')
    held = np.arange(n)[:, None], np.column_stack((order[i], order[j]))
    keep = np.ones((n, 128), bool)
    keep[held] = False
    return x[keep].reshape(n, 64, 30), x[held], y[keep].reshape(n, 64, 6)


def inner(train, query, y, *, trees=48, updates=256):
    """Refit both study 537 predictors on 64 labels including all response summaries."""
    n = len(y)
    if (train.shape != (n, 64, 30) or query.shape != train.shape or y.shape != (n, 64, 6)
            or y.dtype.kind not in 'ui' or y.min() < 0
            or not np.isfinite(train).all() or not np.isfinite(query).all()):
        raise ValueError('Require 64 measured rows and 64 visible held rows')
    logged = np.log1p(y.astype(float))
    summary = np.column_stack((logged.mean(1), logged.std(1)))
    extra = np.broadcast_to(summary[:, None], (n, 64, 12))

    def inputs(x):
        return np.concatenate([x, extra], axis=2).reshape(-1, 42)

    args = inputs(train), inputs(query), y.reshape(-1, 6)
    forecasts = np.stack((matched.forest(*args, True, trees), matched.neural(*args, updates)), axis=1)
    return forecasts.reshape(n, 2, 32, 2, 6, 64).transpose(0, 1, 3, 2, 4, 5)


def columns(tree, net, shuffle=False):
    """One block of 32 cells. Disagreement across all six markers is visible at inference."""
    if tree.shape != (32, 6, 64) or tree.shape != net.shape:
        raise ValueError('Require two aligned predictions for one block')
    a = .5*(tree+net)
    r = a-a.mean(0)
    d = .5*(tree-net)
    s = a*(1-a)*(2*a-1)
    rms = np.sqrt(((tree-net)**2 @ WIDTHS).mean(1)/WIDTHS.sum())
    u = ((rms-rms.mean())/max(1e-6, rms.std())).clip(-2., 2.)
    if shuffle:
        u = u[SHUFFLE]
    z = np.stack((r, d, s, r*u[:, None, None], d*u[:, None, None]), axis=-1)
    return z-z.mean(0)


def solve(gram, rhs, shared):
    """Minimize the average marker loss with penalties measured in prediction units."""
    k, d = rhs.shape
    moments = gram.diagonal(axis1=1, axis2=2)
    pool = gram.sum(0)+.1*k*np.diag(moments.mean(0).clip(1e-6))
    if shared:
        b = np.linalg.solve(pool, rhs.sum(0))
        out = np.broadcast_to(b, (k, d))
        gap = abs(pool @ b-rhs.sum(0)).max()
    else:
        local = gram + np.eye(d)*moments.clip(1e-6)[:, :, None]
        adjusted = np.linalg.solve(local, gram)
        eliminated = (gram @ adjusted).sum(0)
        reduced = rhs.sum(0)-np.einsum('kji,kj->i', adjusted, rhs)
        common = np.linalg.solve(pool-eliminated, reduced)
        dev = np.linalg.solve(local, (rhs-gram @ common)[..., None])[..., 0]
        out = common+dev

        # Independently solve the unreduced equations, including all six deviations.
        joint = np.zeros(((k+1)*d, (k+1)*d))
        joint[:d, :d] = pool
        for marker in range(k):
            sl = slice((marker+1)*d, (marker+2)*d)
            joint[sl, sl] = local[marker]
            joint[:d, sl] = joint[sl, :d] = gram[marker]
        full = np.linalg.solve(joint, np.r_[rhs.sum(0), rhs.ravel()]).reshape(k+1, d)
        gap = max(abs(full[0]-common).max(), abs(full[1:]-dev).max())
    if not gap < 1e-9:
        raise ArithmeticError('Unverified marker calibration')
    return out, float(gap)


def fit(pair, y):
    """For one outer holdout fit only from three non-overlapping inner test blocks."""
    n = len(y)
    if (y.shape != (n, 3, 32, 6) or pair.shape != (n, 3, 2, 32, 6, 64)
            or y.dtype.kind not in 'ui' or y.min() < 0 or not np.isfinite(pair).all()
            or pair.min() < 0. or pair.max() > 1. or np.diff(pair,axis=-1).min() < -1e-12):
        raise ValueError('Expected three inner blocks of valid counts and forecasts')
    gram = np.zeros((2, 6, 5, 5))
    rhs = np.zeros((2, 6, 5))
    weights = np.tile(WIDTHS/WIDTHS.sum(), 32)/(n*96)
    for i, j in np.ndindex(n, 3):
        tree, net = pair[i, j]
        residual = (y[i, j, :, :, None] <= GRID[:-1])-.5*(tree+net)
        target = residual.transpose(1, 0, 2).reshape(6, -1, 1)
        for shuffled in (0, 1):
            z = columns(tree, net, shuffled).transpose(1, 0, 2, 3).reshape(6, -1, 5)
            left = z.transpose(0, 2, 1)*weights
            gram[shuffled] += left @ z
            rhs[shuffled] += (left @ target)[:, :, 0]
    all_cols = list(range(5))
    specs = (all_cols, [0, 1, 2], all_cols, [1], [0, 1, 3, 4], all_cols)
    coefficients = np.zeros((6, 6, 5))
    gap = 0.
    for index, cols in enumerate(specs):
        group = int(index == 2)
        chosen, local = solve(gram[group][:, cols][:, :, cols], rhs[group][:, cols], index == 0)
        coefficients[index][:, cols] = chosen
        gap = max(gap, local)
    return coefficients, gap


def predict(pair, coefficients, anchor):
    """Preserve the mean forecast before projection. Only the scaled control rebalances."""
    n = len(pair)
    if (pair.shape != (n, 2, 32, 6, 64) or coefficients.shape != (6, 6, 5)
            or anchor.shape != (n, 6, 64)):
        raise ValueError('Misaligned outer predictions, coefficients or marginal')
    estimates = np.empty((n, 9, 32, 6, 64))
    zero = projection = 0.
    for i, (tree, net) in enumerate(pair):
        z = columns(tree, net)
        corrections = np.einsum('cmtd,kmd->kcmt', z, coefficients)
        shuffled = columns(tree, net, True)
        corrections[2] = np.einsum('cmtd,md->cmt', shuffled, coefficients[2])
        zero = max(zero, float(abs(corrections.mean(1)).max()))
        average = .5*(tree+net)
        raw = average + np.stack([*corrections[:5], .5*corrections[-1], corrections[-1]])
        valid, gap = project(raw.reshape(-1, 64))
        projection = max(projection, gap)
        estimates[i, 0] = average
        estimates[i, [1, 2, 3, 4, 5, 6, 8]] = valid.reshape(raw.shape)
    mass = .99*matched._mass(estimates[:, -1]) + .01*matched._mass(anchor)[:, None]
    estimates[:, -2] = matched._cdf(np.maximum(mass, 1e-100), anchor)
    balance = float(abs(estimates[:, -2].mean(1)-anchor).max())
    if (not zero < 1e-10 or not balance < 1e-10 or not np.isfinite(estimates).all()
            or estimates.min() < 0. or estimates.max() > 1. or np.diff(estimates, axis=-1).min() < -1e-12):
        raise ArithmeticError('Invalid calibrated probabilities')
    return estimates, dict(zero=zero, projection=projection, balance=balance)
