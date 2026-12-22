"""Separate predictive gains within and between exact visible count totals."""

import numpy as np
from scipy.spatial.distance import cdist

if __package__:
    from .repeat_percentile_score import _counts, _prediction
else:
    from repeat_percentile_score import _counts, _prediction


def conditional(x, y, pred, rng, permutations=1000):
    """Return squared midpercentile errors and gains, equally weighting all cells."""
    x = _counts(x)
    y = _prediction(y, x.shape)
    pred = _prediction(pred, x.shape)
    if not isinstance(permutations, (int, np.integer)) or permutations <= 0:
        raise ValueError("Require a positive integer number of permutations")

    # Python integers preserve exact grouping even when six counts overflow uint64.
    totals = x.sum(axis=1, dtype=object)
    order = np.argsort(totals, kind="stable")
    _, sizes = np.unique(totals, return_counts=True)
    y_mean, p_mean = y.copy(), pred.copy()
    errors = (y-pred)**2
    shuffled = np.zeros(permutations)
    for cells in np.split(order, sizes.cumsum()[:-1]):
        if len(cells) == 1:
            shuffled += errors[cells].sum()
            continue
        y_mean[cells] = y[cells].mean(0)
        p_mean[cells] = pred[cells].mean(0)
        # Each cost pairs two whole profiles. Permute predictions in ascending
        # total order while keeping the original cell order within each group.
        cost = cdist(y[cells], pred[cells], metric="sqeuclidean")
        index = np.arange(len(cells))
        draws = rng.permuted(np.broadcast_to(index, (permutations, len(cells))), axis=1)
        shuffled += cost[index, draws].sum(1)

    # Averaging over all assignments cancels the forecast deviation cross term.
    u, v = y-y_mean, pred-p_mean
    return dict(eligible=int(sizes[sizes > 1].sum()), groups=len(sizes),
                observed=errors.mean(0), expected=((y-p_mean)**2 + v**2).mean(0),
                shuffled=shuffled/y.size, within_gain=(u**2 - (u-v)**2).mean(0),
                between_gain=((y_mean-.5)**2 - (y_mean-p_mean)**2).mean(0))
