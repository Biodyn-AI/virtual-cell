"""Aligned single-drug readings and shape diagnostics for growth forecasts."""
import numpy as np

from scripts.repeat_nci_surface_boost import POSITIONS


def decreasing(curves):
    """Least-squares projection onto nonincreasing triples by pooling adjacent violations."""
    left, middle, right = np.moveaxis(curves, -1, 0)
    # Pool a violating pair. If it crosses the remaining point, pool all three.
    pool_left = left < middle
    pool_right = ~pool_left & (middle < right)
    first = np.where(pool_left, (left + middle)/2., left)
    last = np.where(pool_right, (middle + right)/2., right)
    center = np.where(pool_left, first, np.where(pool_right, last, middle))
    merge = (first < center) | (center < last)
    projected = np.stack((first, center, last), axis=-1)
    return np.where(merge[..., None], curves.mean(-1, keepdims=True), projected)


def coordinates(curves):
    """Match both axes to the eight positions. Order agents without using their file order."""
    curves = np.asarray(curves, dtype=float)
    if curves.ndim != 3 or curves.shape[1:] != (2, 3) or not len(curves) or not np.isfinite(curves).all():
        raise ValueError('Require two complete single-agent triples per grid')
    doses = np.array(divmod(np.array(POSITIONS), 3))
    selected = np.take_along_axis(curves, doses[None], axis=-1)
    low, middle, high = (np.broadcast_to(x[..., None], selected.shape)
                         for x in np.moveaxis(curves, -1, 0))
    order = np.lexsort((np.broadcast_to(doses, selected.shape), high, middle, low, selected), axis=1)
    first, second = np.take_along_axis(selected, order, axis=1).transpose(1, 0, 2)
    levels = np.stack((first, second, first*second/100., first+second-100.), axis=-1)
    early, late = low-middle, middle-high
    deviation = selected - np.take_along_axis(decreasing(curves), doses[None], axis=-1)
    shape = np.stack((early, late, early-late, np.maximum(0., -np.minimum(early, late)), deviation), axis=-1)
    aligned = np.take_along_axis(shape, order[..., None], axis=1)
    return levels, aligned.transpose(0, 2, 1, 3).reshape(len(curves), 8, 10)


def permute(features, pairs):
    """Exchange entire sets of shape measurements only within each pair."""
    if features.shape != (len(pairs), 8, 10) or not len(pairs) or not np.isfinite(features).all():
        raise ValueError('Require aligned pairs and complete feature grids')
    rng = np.random.default_rng(304)
    source = np.arange(len(pairs))
    for pair in np.unique(pairs):
        indices = np.flatnonzero(pairs == pair)
        source[indices] = rng.permutation(indices)
    return features[source]
