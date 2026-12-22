"""Learn how viability departs from a common product at similar single-drug readings."""
import numpy as np
from scipy.spatial.distance import cdist

from scripts.repeat_nci_surface_shape import decreasing


def _check(x):
    if x.ndim != 3 or x.shape[1:] != (2, 3) or not len(x) or not np.isfinite(x).all():
        raise ValueError('Require two complete ordered triples per grid')


def project(x, values):
    """Apply the reporting rule after prediction, including after any averaging."""
    _check(x)
    if values.shape != (len(x), 3, 3) or not np.isfinite(values).all():
        raise ValueError('Require one complete forecast per grid')
    limit = np.where(x.max((1, 2)) == 100., 100., np.inf)
    return np.clip(values, 0., limit[:, None, None])


def _coordinates(x, mode):
    smooth = decreasing(x).clip(0., 100.)

    def product(curves):
        return curves[:, 0, :, None] * curves[:, 1, None, :]/100.

    base = product(smooth)
    if mode != 'plain':
        base += (2./3.) * (product(x) - product(x.clip(0., 100.)))
    levels = x if mode == 'raw' else smooth
    features = np.stack(np.broadcast_arrays(levels[:, 0, :, None], levels[:, 1, None, :]), axis=-1)
    return base, np.sort(features.reshape(-1, 2), axis=1)


def predict(x, y, pairs, query, mode='pooled'):
    """Estimate the residual median from the other site. Return unbounded estimates."""
    _check(x)
    _check(query)
    if (y.shape != (len(x), 3, 3) or not np.isfinite(y).all() or np.shape(pairs) != (len(x),)
            or mode not in ('pooled', 'position', 'raw', 'plain', 'uncorrected')):
        raise ValueError('Require complete source grids, pair keys and a recognized control')
    estimate, receiving = _coordinates(query, mode)
    if mode == 'uncorrected':
        return estimate
    base, source = _coordinates(x, mode)
    _, index, counts = np.unique(pairs, return_inverse=True, return_counts=True)
    # The residual ordering is independent of the query. Sort once for all medians.
    residual = (y-base).ravel()
    order = np.argsort(residual)
    mass = np.repeat(1./counts[index], 9)[order]
    source = source[order]
    row, col = np.indices((3, 3))
    group = (3*np.minimum(row, col) + np.maximum(row, col)).ravel()
    positions = group[order % 9]
    for start in range(0, len(receiving), 128):
        stop = min(start+128, len(receiving))
        distances = cdist(receiving[start:stop], source, 'sqeuclidean')
        if mode == 'position':
            distances[positions != group[np.arange(start, stop) % 9, None]] = np.inf
        # Subtracting the nearest distance keeps positive mass even for extreme readings.
        weights = np.exp((distances.min(1, keepdims=True)-distances)/128.) * mass
        cumulative = np.cumsum(weights, axis=1)
        # Resolve numerical equality in favor of the lower median.
        at = (cumulative >= weights.sum(1, keepdims=True) * (.5-1.e-14)).argmax(1)
        estimate.reshape(-1)[start:stop] += residual[order[at]]
    return estimate
