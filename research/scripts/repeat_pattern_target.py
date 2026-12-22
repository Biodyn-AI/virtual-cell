"""One 64-category outcome from six simultaneous counts and six reference cutoffs."""
import numpy as np

from scripts.repeat_surface_network import GRID


BITS = ((np.arange(64)[:, None] >> np.arange(6)) & 1).astype(float)


def thresholds(y):
    """Snap the 64th ordered count to its nearest forecast bin, ties go down."""
    if y.shape != (128, 6) or y.dtype.kind not in 'ui' or y.min() < 0:
        raise ValueError('Require 128 paired measurements on six targets')
    median = np.partition(y, 63, axis=0)[63].astype(float)
    return GRID[:-1][np.abs(GRID[:-1, None] - median).argmin(0)]


def codes(y, cut):
    if (y.ndim != 2 or y.shape[1] != 6 or cut.shape != (6,) or not np.isfinite(y).all()
            or y.min() < 0 or not np.isfinite(cut).all()):
        raise ValueError('Expected six finite counts and six fixed thresholds')
    return (y > cut) @ (1 << np.arange(6))


def normalize(p):
    p = np.asarray(p, dtype=float)
    if (p.ndim != 2 or p.shape[1] != 64 or not np.isfinite(p).all()
            or p.min() < 0 or p.sum(1).min() <= 0):
        raise ValueError('Invalid joint probability mass')
    return p / p.sum(1, keepdims=True)


def product(p):
    """Multiply six marginal probabilities under conditional independence."""
    if p.ndim != 2 or p.shape[1] != 6 or not (0 <= p.min() <= p.max() <= 1):
        raise ValueError('Require probabilities of exceeding six thresholds')
    output = np.ones((len(p), 64))
    for j in range(6):
        output *= np.where(BITS[:, j], p[:, j, None], 1 - p[:, j, None])
    return normalize(output)


def from_cdf(cdf, cut):
    if (cdf.ndim != 3 or cdf.shape[1:] != (6, 64) or cut.shape != (6,)
            or not np.isin(cut, GRID[:-1]).all()):
        raise ValueError('Different grid or targets')
    return product(1. - cdf[:, np.arange(6), np.searchsorted(GRID, cut)].astype(float))
