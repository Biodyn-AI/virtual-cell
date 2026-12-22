"""Paired, equal-row diagnostics. Production study weights live in the archived analyses."""

import numpy as np


def _pair(prediction, observed):
    p, y = (np.asarray(x, dtype=float) for x in (prediction, observed))
    if p.ndim != 2 or p.shape != y.shape or not p.size or not np.isfinite([p, y]).all():
        raise ValueError("Provide two finite, equally sized row-by-feature matrices")
    return p, y


def assignment(prediction, observed):
    """MSE with correct matches, one common prediction or a uniform permutation.

    Call separately within each exchangeable group. Random assignment allows
    fixed points. Averaging over permutations adds the prediction variance
    to the loss of the group mean.
    """
    p, y = _pair(prediction, observed)
    common = np.mean((p.mean(axis=0) - y) ** 2)
    return {
        "correct": float(np.mean((p - y) ** 2)),
        "shared_mean": float(common),
        "random": float(common + p.var(axis=0).mean()),
    }


def composition(prediction, observed):
    """Measure total variation before and after revealing mass outside channel 0."""
    p, y = _pair(prediction, observed)
    for matrix in (p, y):
        if matrix.min() < 0 or not np.allclose(
            matrix.sum(axis=1), 1, rtol=0, atol=1e-10
        ):
            raise ValueError("Rows must be probability vectors")
    predicted_mass = p[:, 1:].sum(axis=1, keepdims=True)
    if np.any(predicted_mass <= 0):
        raise ValueError("Positive-channel proportions are undefined")
    proportions = p[:, 1:] / predicted_mass
    rescaled = np.column_stack((y[:, 0], proportions * (1 - y[:, :1])))
    return {
        "original_tv": float(np.abs(p - y).sum(axis=1).mean() / 2),
        "total_floor": float(np.abs(p[:, 0] - y[:, 0]).mean()),
        "rescaled_tv": float(np.abs(rescaled - y).sum(axis=1).mean() / 2),
    }
