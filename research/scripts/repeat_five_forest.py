"""Direct empirical distributions for the five-visible-marker comparison."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from sklearn.tree import ExtraTreeRegressor
from scripts.repeat_surface_network import GRID


def panel(x, y, query, pooled):
    """Use one donor's own measured cells for midranks and reference moments."""
    for block, width in ((x, 5), (query, 5), (y, 6)):
        if (block.ndim != 2 or not len(block) or block.shape[1] != width
                or block.dtype.kind not in 'iu' or np.min(block) < 0):
            raise ValueError('invalid count matrix')
    if len(x) != len(y):
        raise ValueError('unpaired counts')
    visible = np.vstack((x, query))
    features = np.log1p(visible)
    if pooled:
        ranks = []
        for ref, col in zip(x.T, visible.T, strict=True):
            ordered = np.sort(ref)
            ranks.append((ordered.searchsorted(col) + ordered.searchsorted(col, 'right')) / (2 * len(ref)))
        logged = np.log1p(y)
        summary = np.r_[logged.mean(0), logged.std(0)]
        features = np.column_stack((features, *ranks, np.tile(summary, (len(visible), 1))))
    return features[:len(x)], features[len(x):]


def split_values(y, distribution):
    if not distribution:
        return np.log1p(y)
    scale = np.sqrt(np.diff(np.log1p(GRID)))
    return ((y[:, :, None] <= GRID[:-1]) * scale).reshape(len(y), -1)


def partitions(train, y, test, distribution, trees=64):
    """Retain aligned training and query leaf IDs, sufficient for exact replay."""
    features = np.vstack((train, test)).astype(np.float32)
    objective = split_values(y, distribution)
    leaves = np.empty((trees, len(features)), dtype=np.int32)
    for i in range(trees):
        tree = ExtraTreeRegressor(random_state=50900 + i, min_samples_leaf=6 if distribution else 4,
                                  max_features=1.0, splitter='random', criterion='squared_error')
        tree.fit(features[:len(train)], objective)
        leaves[i] = tree.apply(features)
    return leaves


def leaf_reference(y, ref, query):
    """Literal within-leaf averages for verification."""
    return np.stack([(y[ref == node, :, None] <= GRID[:-1]).mean(0) for node in query])


def reference_forest(y, splits):
    return np.mean([leaf_reference(y, row[:len(y)], row[len(y):]) for row in splits], axis=0)


def nearest_reference(x, y, query, k):
    """Use equal weights for all members of a boundary tie."""
    answers = []
    for row in query:
        squared = (np.sqrt(x + .375) - np.sqrt(row + .375))**2
        distance = sum(squared.T)
        boundary = sorted(distance)[k - 1]
        inside, tied = distance < boundary, distance == boundary
        weight = inside + tied * ((k - inside.sum()) / tied.sum())
        answers.append((weight[:, None, None] * (y[:, :, None] <= GRID[:-1])).sum(0) / k)
    return np.array(answers)


def validate(cdf, n):
    if (cdf.shape != (n, 6, len(GRID) - 1) or not np.isfinite(cdf).all()
            or cdf.min() < -1e-12 or cdf.max() > 1 + 1e-12
            or np.min(np.diff(cdf, axis=2)) < -1e-12):
        raise ValueError('invalid cumulative probabilities')


def leaf_average(y, ref, query):
    """Count observed bins once per leaf. The last bin is the unscored tail."""
    size = np.bincount(ref)
    if np.min(query) < 0 or np.max(query) >= len(size) or not size[query].all():
        raise ValueError('missing training leaf')
    bins = np.searchsorted(GRID[:-1], y)
    offsets = (ref[:, None] * 6 + np.arange(6)) * len(GRID)
    hist = np.bincount((bins + offsets).ravel(), minlength=len(size) * 6 * len(GRID))
    sums = hist.reshape(len(size), 6, -1)[:, :, :-1].cumsum(axis=2)
    # Interior tree nodes are unused and have zero counts.
    return (sums / np.maximum(size, 1)[:, None, None])[query]


def nearest(x, y, query, sizes):
    """Share the distance calculation, including all ties at each kth distance."""
    if any(k < 1 or k > len(x) for k in sizes):
        raise ValueError('invalid neighborhood size')
    distances = cdist(np.sqrt(query + .375), np.sqrt(x + .375), 'sqeuclidean')
    indices = np.asarray(sizes) - 1
    cuts = np.partition(distances, indices, axis=1)[:, indices]
    observed = (y[:, :, None] <= GRID[:-1]).reshape(len(y), -1).astype(float)
    estimates = []
    for k, cut in zip(sizes, cuts.T, strict=True):
        closer = distances < cut[:, None]
        tied = distances == cut[:, None]
        residual = (k - closer.sum(1)) / tied.sum(1)
        weights = csr_matrix(closer + tied * residual[:, None])
        estimates.append((weights @ observed / k).reshape(len(query), 6, -1))
    return estimates


def forest_cdf(y, splits):
    """Accumulate the leaf distributions without retaining per-tree forecasts."""
    forecast = np.zeros((splits.shape[1] - len(y), 6, len(GRID) - 1))
    for row in splits:
        forecast += leaf_average(y, row[:len(y)], row[len(y):])
    return forecast / len(splits)
