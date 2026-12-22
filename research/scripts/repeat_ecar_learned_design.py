"""Learn the effect of measuring a pair from a separate laboratory's reference assignments."""
import numpy as np


def pair_losses(n, order, loss):
    """Mean absolute error before and after controlling for the particular remaining wells."""
    if (n < 4 or loss.shape != (n*(n-1)*(n-2),) or order.shape != (len(loss), 3)
            or not np.isfinite(loss).all() or loss.min() < 0 or order.dtype.kind not in 'ui'
            or order.min() < 0 or order.max() >= n
            or np.any(np.diff(np.sort(order, axis=1), axis=1) == 0)
            or len(np.unique(np.ravel_multi_index(order.T, (n, n, n)))) != len(order)):
        raise ValueError('Require every ordered triplet once with a nonnegative error')
    left, right, q = order.T
    i, j = np.triu_indices(n, 1)
    lookup = np.zeros((n, n), dtype=int)
    lookup[i, j] = lookup[j, i] = np.arange(len(i))
    pair = lookup[left, right]
    expected = np.bincount(q, weights=loss)/np.bincount(q)
    matched = np.bincount(pair, weights=loss-expected[q])/np.bincount(pair)
    return matched, np.bincount(pair, weights=loss)/np.bincount(pair)


def features(x):
    """Symmetric, centered pair features from the visible traces only."""
    if x.ndim != 2 or x.shape[1] != 8 or len(x) < 4 or not np.isfinite(x).all():
        raise ValueError('Require the eight acquired well covariates')
    i, j = np.triu_indices(len(x), 1)
    z = x[:, :6]/np.array([3., 8., 6., 1., 2., 4.])
    dev = (z-np.median(z, axis=0)).clip(-6, 6)
    unstable = abs(z[:, 3:6]).clip(0, 6)
    negative = (z[:, 1:3].min(1) < 0).astype(float)
    raw = np.column_stack((abs(dev[i]-dev[j])/2, abs(dev[i]+dev[j])/2,
                           (abs(dev[i])+abs(dev[j]))/2, (unstable[i]+unstable[j])/2,
                           negative[i]+negative[j], abs(negative[i]-negative[j])))
    raw -= raw.mean(0)
    # A given span carries different information in a heterogeneous culture.
    spread = np.median(abs(dev), axis=0)
    modifiers = (np.mean(spread[:3]), np.mean(spread[3:]))
    return np.column_stack((i, j)), np.column_stack((raw, *(raw*v for v in modifiers)))


def ridge(x, y, weights):
    """The penalty is defined for unit total training mass."""
    if (x.ndim != 2 or y.shape != (len(x),) or weights.shape != y.shape
            or not np.isclose(weights.sum(), 1.) or weights.min() <= 0
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError('Require finite samples and normalized positive weights')
    left = x.T*weights
    return np.linalg.solve(left @ x+.1*np.eye(x.shape[1]), left @ y)
