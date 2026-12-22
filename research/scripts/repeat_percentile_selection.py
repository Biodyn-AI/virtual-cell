"""Select 16 of 128 reference candidates using only six visible channels."""
import numpy as np
from scipy.spatial.distance import cdist


def _kernel(distance):
    return sum(np.exp(-distance/d) for d in (3, 12, 48))/3


def _representatives(kernel, target):
    """Match the kernel mean greedily, then take improving one-cell exchanges."""
    chosen = np.zeros(len(kernel), dtype=bool)
    for count in range(1, 17):
        # The self-similarity of every added point is one.
        delta = kernel[chosen].sum(0) - count*target
        delta[chosen] = np.inf
        chosen[delta.argmin()] = True
    initial = np.flatnonzero(chosen)
    while True:
        inside, outside = np.flatnonzero(chosen), np.flatnonzero(~chosen)
        residual = kernel[inside].sum(0) - 16*target
        change = 2*(residual[outside] - residual[inside, None] + 1 - kernel[np.ix_(inside, outside)])
        i, j = np.unravel_index(change.argmin(), change.shape)
        if change[i, j] >= -1e-12:
            return initial, inside
        chosen[inside[i]] = False
        chosen[outside[j]] = True


def select(candidates, query):
    """Return original row indices in sorted order for every selection policy."""
    if (candidates.shape != (128, 6) or query.ndim != 2 or query.shape[1] != 6
            or len(query) < 2 or any(x.dtype.kind not in 'ui' or x.min() < 0
                                     for x in (candidates, query))):
        raise ValueError('Require 128 candidates and at least two queries with six raw counts each')
    log = np.log1p(query.astype(float))
    scale = log.std(0).clip(.15)
    x = np.log1p(candidates.astype(float))/scale
    q = log/scale
    distances = cdist(x, x, 'sqeuclidean')
    kernel = _kernel(distances)
    target = _kernel(cdist(x, q, 'sqeuclidean')).mean(1)
    greedy, matched = _representatives(kernel, target)
    _, pool = _representatives(kernel, kernel.mean(1))

    order = candidates.sum(1, dtype=float).argsort(kind='stable')
    depth = np.sort(order[4::8])
    # Begin with the point nearest the target mean, then cover the largest gaps.
    index = np.argmin(((x-q.mean(0))**2).sum(1))
    covered = np.zeros(len(x), dtype=bool)
    closest = np.full(len(x), np.inf)
    for _ in range(16):
        covered[index] = True
        closest = np.minimum(closest, distances[index])
        closest[covered] = -np.inf
        index = closest.argmax()
    return dict(depth=depth, coverage=np.flatnonzero(covered), greedy=greedy, pool=pool, matched=matched)
