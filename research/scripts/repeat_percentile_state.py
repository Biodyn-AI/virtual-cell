"""Paired marker probabilities in order neither, CD4, CD8, both."""
import numpy as np


def paired(weights, high):
    """Integrate each of 16 component pairs across the two reference cutoffs."""
    n = len(weights)
    if (weights.shape != (n, 4, 4) or high.shape != (n, 2, 4) or not n
            or weights.min() < 0 or not np.allclose(weights.sum((1, 2)), 1., atol=1e-6, rtol=0.)
            or not (high.min() >= 0 and high.max() <= 1)):
        raise ValueError('Require paired mixture weights and two sets of four probabilities')
    first = np.stack((1.-high[:, 0], high[:, 0]), axis=-1)
    second = np.stack((1.-high[:, 1], high[:, 1]), axis=-1)
    return np.einsum('nij,nia,njb->nba', weights, first, second).reshape(n, 4)


def margins(p):
    """Probabilities that CD4 and CD8 individually exceed their cutoffs."""
    if (p.ndim != 2 or p.shape[1] != 4 or not len(p) or p.min() < 0
            or not np.allclose(p.sum(1), 1., atol=1.e-10, rtol=0.)):
        raise ValueError('Require normalized four-state probabilities')
    return np.minimum(p[:, 1:3]+p[:, 3:4], 1.)


def independence(p):
    first, second = margins(p).T
    return np.column_stack(((1.-first)*(1.-second), first*(1.-second),
                            (1.-first)*second, first*second))


def odds(groups, labels):
    """Estimate one smoothed odds ratio in each of two visible-marker groups."""
    if (labels.ndim != 1 or groups.shape != labels.shape or labels.dtype.kind not in 'ui'
            or not np.isin(groups, [0, 1]).all() or not np.isin(labels, np.arange(4)).all()):
        raise ValueError('Require binary groups and four possible outcome labels')
    counts = np.bincount(4*groups.astype(int)+labels.astype(int), minlength=8).reshape(2, 4)+4.
    return counts[:, 0]*counts[:, 3]/(counts[:, 1]*counts[:, 2])


def correct(p, ratio):
    """Solve for the both-high mass with fixed margins on its feasible interval."""
    first, second = margins(p).T
    if ratio.shape != (len(p),) or not np.isfinite(ratio).all() or ratio.min() <= 0.:
        raise ValueError('Require a finite, positive odds ratio per cell')
    low = np.maximum(0., first+second-1.)
    high = np.minimum(first, second)
    for _ in range(52):
        both = .5*(low+high)
        smaller = both*(1.-first-second+both) < ratio*(first-both)*(second-both)
        low = np.where(smaller, both, low)
        high = np.where(smaller, high, both)
    return np.maximum(0., np.column_stack((1.-first-second+both, first-both, second-both, both)))


def normalize(p):
    """Use the same small uniform component for every probability forecast."""
    if (p.ndim != 2 or p.shape[1] != 4 or not len(p) or not np.isfinite(p).all()
            or p.min() < 0 or p.sum(1).min() <= 0):
        raise ValueError('Require nonnegative mass on four states')
    return (1.-1.e-6)*(p/p.sum(1, keepdims=True))+2.5e-7
