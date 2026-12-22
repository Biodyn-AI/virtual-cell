"""Bounds on the squared-error change when correcting within-query midranks."""
import numpy as np


def improvement_limits(x, projected):
    """Return one lower and upper improvement limit per column of a projected forecast."""
    if (x.ndim != 2 or not x.size or x.shape != projected.shape or
            not np.isfinite(x).all() or not np.isfinite(projected).all()):
        raise ValueError('Require matching finite arrays with one row per query')
    residual = x - projected
    lower = np.mean(residual**2, axis=0)
    # Opposite orders minimize the inner product with an unknown rank permutation.
    descending = 1. - (np.arange(len(x))+.5)/len(x)
    minimum = np.mean(np.sort(residual, axis=0) * descending[:, None], axis=0)
    upper = np.mean(residual * (x + projected), axis=0) - 2*minimum
    return lower, upper
