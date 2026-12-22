"""Choose two fully measured wells and separate reference choice from query composition."""
import numpy as np


def criteria(x):
    """Sum predictive standard deviations with a free intercept and two slopes."""
    if x.ndim != 2 or x.shape[1] != 8 or len(x) < 4 or not np.isfinite(x).all():
        raise ValueError('Require at least four wells with all eight visible features')
    z = np.column_stack((x[:, 0]/3, (x[:, 1]-x[:, 2])/5))
    i, j = np.triu_indices(len(z), 1)
    span = z[j]-z[i]
    delta = z[None]-.5*(z[i]+z[j])[:, None]
    projection = (delta*span[:, None]).sum(2)
    variance = 1.5+((delta**2).sum(2)-projection**2/(8+(span**2).sum(1, keepdims=True)))/4
    rows = np.arange(len(i))
    variance[rows, i] = 0.
    variance[rows, j] = 0.
    return np.column_stack((i, j)), np.sqrt(variance).sum(1)


def choose(x):
    """Resolve ties in the original well order without observing any post-injection ECAR."""
    pairs, score = criteria(x)
    return pairs[score.argmin()]


def composition(error, query, measured):
    """Mean over retained query wells, averaging reference choices within each well."""
    counts = np.bincount(query)
    if np.any(counts == 0) or len(measured) != 2 or len(set(measured)) != 2:
        raise ValueError('Require complete query coverage and two distinct measured wells')
    conditional = np.bincount(query, weights=error)/counts
    return np.delete(conditional, measured).mean()


def undominated(errors):
    """Prune only columns dominated in every block by a retained leader."""
    keep = np.ones(errors.shape[1], dtype=bool)
    # A short list of potential dominators suffices. Missed pruning affects only run time.
    for i in np.argsort(errors.mean(0), kind='stable')[:128]:
        if keep[i]:
            worse = np.all(errors >= errors[:, [i]], axis=0)
            worse[i] = False
            keep[worse] = False
    return np.flatnonzero(keep)
