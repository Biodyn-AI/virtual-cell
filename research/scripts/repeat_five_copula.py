"""Evaluate indirect count distributions from frozen individual midrank estimates."""
import hashlib
import numpy as np
from scipy.special import erfc, erfinv, ndtr, ndtri
from scripts.repeat_five_cdf import base_cdf


def probabilities(reference):
    if (reference.shape != (128, 6) or reference.dtype.kind not in 'iu'
            or np.min(reference) < 0):
        raise ValueError('require the 128 paired six-marker counts')
    return base_cdf(reference).T


def literal(ranks, levels, indices=None):
    """Independent error-function calculation for a subset of cells."""
    n = ranks.shape[1]
    normal = np.sqrt(2.) * erfinv(2. * levels - 1.)
    predictions = []
    for row in ranks:
        scores = np.sqrt(2.) * erfinv(np.clip(2. * row - 1., -1. + 1/n, 1. - 1/n))
        centered = scores - scores.sum() / n
        variance = centered.dot(centered) / n
        if variance > .9:
            centered = centered / np.sqrt(variance / .9)
            variance = .9
        if indices is not None:
            centered = centered[indices]
        difference = centered[:, None] - normal * np.sqrt((1 + variance) / 2)
        predictions.append(.5 * erfc(difference / np.sqrt(1 - variance)))
    return np.stack(predictions)


def latent(ranks):
    ranks = np.ascontiguousarray(ranks, dtype=float)
    if (ranks.ndim != 2 or not len(ranks) or ranks.shape[1] < 2
            or not (ranks.min() >= 0 and ranks.max() <= 1)):
        raise ValueError('invalid predicted ranks')
    limit = .5 / ranks.shape[1]
    z = ndtri(np.clip(ranks, limit, 1. - limit))
    z -= z.mean(1, keepdims=True)
    variance = np.mean(z**2, axis=1, keepdims=True)
    z *= np.sqrt(.9 / np.maximum(.9, variance))
    variance = np.minimum(.9, variance)
    return z * np.sqrt(2 / (1 + variance)), np.sqrt((1 - variance) / (1 + variance))


def distribution(ranks, levels):
    if (levels.shape != (64,) or not (0 < levels.min() and levels.max() < 1)
            or not (np.diff(levels) > 0).all()):
        raise ValueError('invalid smoothed probabilities')
    mean, std = latent(ranks)
    values = ndtri(levels) - mean[:, :, None]
    values /= std[:, :, None]
    return ndtr(values, out=values)


def check(ranks, levels, values):
    """Check all distributions and independently evaluate three cells per method."""
    n = ranks.shape[1]
    if values.shape != ranks.shape + (64,) or not (values.min() >= 0 and values.max() <= 1):
        raise ValueError('incorrect shape or support')
    ordered = values[np.arange(len(ranks))[:, None], np.argsort(ranks, axis=1)]
    # The normal CDF can move by one roundoff step for nearly identical ranks.
    # Check every threshold strictly and record the cross-cell inversion bound.
    inversion = max(0., float(np.max(ordered[:, 1:] - ordered[:, :-1])))
    if np.any(values[:, :, 1:] < values[:, :, :-1]) or inversion > 8 * np.finfo(float).eps:
        raise ValueError('invalid or out-of-order probability')
    mean, std = latent(ranks)
    selected = [0, n // 2, n - 1]
    sample = literal(ranks, levels, selected)
    z = ndtri(np.clip(ranks, .5 / n, 1 - .5 / n))
    z -= z.mean(1, keepdims=True)
    z /= np.maximum(1., z.std(1, keepdims=True) / np.sqrt(.9))
    gap = max(inversion, abs(mean.mean(1)).max(),
              abs(mean.var(1, keepdims=True) + std**2 - 1).max(),
              abs(ndtr(mean / np.sqrt(1 + std**2)) - ndtr(z)).max(),
              abs(values[:, selected] - sample).max())
    flat = np.ptp(ranks, axis=1) == 0
    if flat.any():
        gap = max(gap, abs(values[flat] - levels).max())
    if not gap < 1e-10:
        raise ValueError('independent conversion check failed')
    return float(gap)


def signature(values):
    return [hashlib.sha256(np.ascontiguousarray(v, dtype='<f8')).hexdigest() for v in values]
