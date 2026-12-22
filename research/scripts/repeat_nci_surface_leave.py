"""Leave one cluster out while retaining equal weight for each surviving drug pair."""
import numpy as np
from scipy.sparse import csr_matrix


def omissions(values, pairs, grouping):
    """Return each omitted group's minimum rival margin over the final candidate."""
    if (values.ndim != 2 or values.shape[1] < 2 or len(values) != len(pairs)
            or len(values) != len(grouping) or not np.isfinite(values).all()):
        raise ValueError('Require a complete grid-by-method matrix and matching cluster labels')
    keys, group = np.unique(grouping, return_inverse=True)
    _, pair, count = np.unique(pairs, return_inverse=True, return_counts=True)
    if len(keys) < 2:
        raise ValueError('Nothing remains after removing a single group')
    rows = np.arange(len(pair))
    membership = csr_matrix((np.ones(len(rows)),(pair,rows)))
    sums = membership @ values
    means = sums / count[:,None]
    total = means.sum(0)
    gains = {}
    for i, key in enumerate(keys):
        # Only the pairs touched by this group need their denominators updated.
        selected = np.flatnonzero(group == i)
        affected, drops = np.unique(pair[selected],return_counts=True)
        removed = membership[affected][:,selected] @ values[selected]
        remaining = count[affected] - drops
        keep = remaining > 0
        revised = (sums[affected[keep]] - removed[keep])/remaining[keep,None]
        current = total - means[affected].sum(0) + revised.sum(0)
        gains[str(key)] = float((current[:-1].min()-current[-1])/(len(count)-np.sum(~keep)))
    return gains
