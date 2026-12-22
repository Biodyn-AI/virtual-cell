"""Use the observed direction of each single-drug curve to smooth the combination grid."""
import numpy as np


def _decreasing(lines):
    """Three-point isotonic fit. Pool the first violating pair, then all if necessary."""
    a, b, c = np.moveaxis(lines, -1, 0)
    left = (a + b) / 2
    right = (b + c) / 2
    mean = (a + b + c) / 3
    pool_left = a < b
    pool_right = ~pool_left & (b < c)
    all_three = (pool_left & (left < c)) | (pool_right & (a < right))
    fit = np.stack((np.where(pool_left, left, a),
                    np.where(pool_left, left, np.where(pool_right, right, b)),
                    np.where(pool_right, right, c)), axis=-1)
    return np.where(all_three[..., None], mean[..., None], fit)


def smooth(mono, values, mode='adaptive'):
    """Average the two axis orders so exchanging drugs only transposes the surface."""
    if (mode not in ('adaptive', 'full', 'reverse') or not len(mono)
            or mono.shape != (len(mono), 2, 3) or values.shape != (len(mono), 3, 3)
            or not np.isfinite(mono).all() or not np.isfinite(values).all()):
        raise ValueError('Require a known rule and aligned finite triples and grids')
    curves = np.asarray(mono, dtype=float)
    variation = np.abs(np.diff(curves, axis=2)).sum(axis=2)
    weight = np.maximum(0., curves[:, :, 0]-curves[:, :, 2]) / (10. + variation)
    if mode == 'full':
        weight.fill(1.)
    elif mode == 'reverse':
        weight = 1. - weight

    def along(grid, axis):
        lines = np.moveaxis(grid, axis+1, -1)
        updated = lines + weight[:, axis, None, None] * (_decreasing(lines)-lines)
        return np.moveaxis(updated, -1, axis+1)

    base = np.asarray(values, dtype=float)
    return (along(along(base, 0), 1) + along(along(base, 1), 0)) / 2
