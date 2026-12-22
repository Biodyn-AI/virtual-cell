"""Transfer historical errors to predictive quantiles for a measured RNA fraction."""

import numpy as np


def fraction_scale(center, depth, mode):
    """Estimate how measurement error changes with fraction and early read depth."""
    center, depth = np.asarray(center, dtype=float), np.asarray(depth, dtype=float)
    if (center.shape != depth.shape or np.any((center < 0) | (center > 1))
            or np.any(depth < 0) or not np.isfinite(center).all() or not np.isfinite(depth).all()):
        raise ValueError("Provide aligned fractions and nonnegative read depths")
    depth = np.maximum(depth, 1)
    fraction = (depth * center + .5) / (depth + 1)
    binomial_sd = np.sqrt(fraction * (1 - fraction))
    if mode == "constant":
        return np.ones_like(center)
    if mode == "fraction":
        return binomial_sd
    if mode == "counting":
        return binomial_sd / np.sqrt(depth)
    if mode == "capped":
        return binomial_sd * np.sqrt(1 / depth + 1 / 100)
    raise ValueError(f"Unknown scale {mode}")


def empirical_quantiles(center, observed, scale, query_center, query_scale, levels, *, signed=False):
    """Return bounded quantiles using errors on independent calibration genes.

    The symmetric version preserves the nominated point forecast at the median.
    The signed version allows historical bias and asymmetry to transfer.
    """
    center, observed, scale, query_center, query_scale, levels = [
        np.asarray(values, dtype=float) for values in
        (center, observed, scale, query_center, query_scale, levels)
    ]
    if (not center.size or any(v.ndim != 1 or not np.isfinite(v).all()
                               for v in (center, observed, scale, query_center, query_scale, levels))
            or center.shape != observed.shape or center.shape != scale.shape
            or query_center.shape != query_scale.shape):
        raise ValueError("Provide finite, aligned one-dimensional calibration and query arrays")
    if np.any(scale <= 0) or np.any(query_scale <= 0):
        raise ValueError("Predictive scales must be positive")
    if any(np.any((v < 0) | (v > 1)) for v in (center, observed, query_center, levels)):
        raise ValueError("Fractions and quantile levels must be between zero and one")
    errors = (observed - center) / scale
    if signed:
        offsets = np.quantile(errors, levels)
    else:
        offsets = np.sign(levels - .5) * np.quantile(np.abs(errors), np.abs(2 * levels - 1))
    return np.clip(query_center[:, None] + query_scale[:, None] * offsets, 0, 1)
