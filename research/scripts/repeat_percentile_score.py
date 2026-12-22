"""Within-participant midpercentile prediction without paired reference cells."""
from itertools import combinations

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import rankdata


def _counts(y):
    y = np.asarray(y)
    if y.ndim != 2 or y.shape[1] != 6 or not len(y) or y.dtype.kind not in 'ui' or y.min() < 0:
        raise ValueError('Require a nonempty matrix of six nonnegative integer counts per cell')
    return y


def _prediction(pred, shape):
    p = np.asarray(pred)
    if p.shape != shape or p.dtype.kind not in 'iuf' or not (p.min() >= 0 and p.max() <= 1):
        raise ValueError('Require matching finite percentile predictions in [0, 1]')
    return p.astype(float, copy=False)


def _field(forecasts, shape):
    if len(forecasts) < 2 or any(not isinstance(k, str) or not k.strip() or '+' in k
                                or k.startswith(('25:', '75:')) for k in forecasts):
        raise ValueError('Require unambiguous method names and at least one rival')
    return np.stack([_prediction(v, shape) for v in forecasts.values()])


def percentile(counts):
    """Midpoint of each tied range in the empirical distribution of that marker."""
    y = _counts(counts)
    return (rankdata(y, method='average', axis=0) - .5) / len(y)


def losses(forecasts, y, rng):
    """Score all rival pairs and the final nominee in the supplied method order."""
    target = percentile(y)
    p = _field(forecasts, target.shape)
    names = list(forecasts)
    labels = names[:-1]
    left, right = np.triu_indices(len(labels), 1)
    residual = (p-target).transpose(2, 0, 1)
    gram = residual @ residual.transpose(0, 2, 1) / len(target)
    single = gram.diagonal(axis1=1, axis2=2)
    blocks = [single[:, :-1]]
    for tag, w in (('', .5), ('25:', .25), ('75:', .75)):
        labels.extend(tag + names[i] + '+' + names[j] for i, j in zip(left, right))
        pair = w*w*single[:, left] + (1-w)**2*single[:, right] + 2*w*(1-w)*gram[:, left, right]
        blocks.append(np.maximum(0., pair))
    labels.append(names[-1])
    matrix = np.column_stack([*blocks, single[:, -1]])

    # One permutation moves all six predictions together. Each forecast row i
    # is assigned to the destination cell orders[draw, i].
    orders = rng.permuted(np.broadcast_to(np.arange(len(target)), (1000, len(target))), axis=1)
    shuffles = np.zeros(1000)
    for j in range(6):
        shuffles += np.square(p[-1, :, j] - target[orders, j]).mean(1) / 6
    return labels, matrix, shuffles


def audit(forecasts, y, matrix, shuffles, rng):
    """Reconstruct all scores from tie frequencies, pair distances and a fresh generator."""
    y = _counts(y)
    p = _field(forecasts, y.shape)
    pairs = list(combinations(range(len(p)-1), 2))
    expected = []
    target = np.empty(y.shape, dtype=float)
    for j, column in enumerate(y.T):
        _, index, n = np.unique(column, return_inverse=True, return_counts=True)
        target[:, j] = (n.cumsum() - .5*n)[index] / len(y)
        single = np.square(p[:, :, j]-target[:, j]).mean(1)
        distance = pdist(p[:-1, :, j], metric='sqeuclidean') / len(y)
        row = single[:-1].tolist()
        for w in (.5, .25, .75):
            row.extend(w*single[a] + (1-w)*single[b] - w*(1-w)*d
                       for (a, b), d in zip(pairs, distance, strict=True))
        expected.append([*row, single[-1]])
    # Compare against an independent reconstruction of whole-cell assignment.
    constant = np.mean(p[-1]**2 + target**2)
    permutations = [constant - 2*np.mean(p[-1]*rng.permutation(target)) for _ in range(1000)]
    for key, actual, stored in [('losses', expected, matrix), ('permutations', permutations, shuffles)]:
        if np.shape(actual) != np.shape(stored) or not np.allclose(actual, stored, atol=2e-12, rtol=0.):
            raise ValueError('Different participant ' + key)


def retrieval(pred, y):
    """Mean observed percentile of the top 10% predicted mass per marker."""
    target = percentile(y)
    p = _prediction(pred, target.shape)
    mass = len(p) / 10
    boundary = 9*len(p)//10
    cutoff = np.partition(p, boundary, axis=0)[boundary]
    above, tied = p > cutoff, p == cutoff
    # Assign equal fractional weight to all cells tied at the decile boundary.
    share = (mass - above.sum(0)) / tied.sum(0)
    return ((above + tied*share) * target).sum(0) / mass
