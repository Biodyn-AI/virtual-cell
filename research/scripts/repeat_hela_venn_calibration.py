"""Venn–Abers calibration for a fixed scalar RNA readout score."""
import numpy as np
from sklearn.isotonic import isotonic_regression


def venn_pairs(scores, labels, queries):
    """Return test-point fits after adding a hypothetical 0 and 1 without a real test label."""
    scores, labels, queries = (np.asarray(v, float) for v in (scores, labels, queries))
    if (scores.ndim != 1 or labels.shape != scores.shape or queries.ndim != 1
            or not len(scores) or not np.isfinite(scores).all() or not np.isfinite(queries).all()
            or not np.isin(labels, [0., 1.]).all()):
        raise ValueError("Expected finite scalar scores, queries and binary calibration labels")
    knots, inv, weight = np.unique(scores, return_inverse=True, return_counts=True)
    positives = np.bincount(inv, weights=labels)
    # Isotonic fits depend only on score order and ties. All queries strictly between
    # the same two calibration scores share an augmented fit.
    cache = {}
    pairs = np.empty((len(queries), 2))
    for row, (position, value) in enumerate(zip(np.searchsorted(knots, queries), queries)):
        tied = position < len(knots) and knots[position] == value
        key = (position, tied)
        if key not in cache:
            if tied:
                w, counts = weight.copy(), positives.copy()
                w[position] += 1
            else:
                w = np.insert(weight, position, 1)
                counts = np.insert(positives, position, 0.)
            lo = isotonic_regression(counts / w, sample_weight=w)[position]
            counts[position] += 1
            hi = isotonic_regression(counts / w, sample_weight=w)[position]
            cache[key] = (lo, hi)
        pairs[row] = cache[key]
    return pairs
