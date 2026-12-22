"""Feasibility of a future independent-cell Brier comparison with asymmetric binary gains."""

import math
import numpy as np


def endpoint_null_witness(lower, upper):
    """Construct an independent heterogeneous null that puts maximal mass on all upper endpoints."""
    low, high = map(lambda value: np.asarray(value, float), (lower, upper))
    if (low.ndim != 1 or low.shape != high.shape or not len(low)
            or not np.isfinite([low, high]).all() or np.any(low > high)):
        raise ValueError("Invalid cell-specific endpoints")
    if low.sum() > 0:
        raise ValueError("Every possible observation already has a positive mean")
    width = high - low
    active = width > 0
    probabilities = np.ones(len(low))
    if high.sum() > 0:
        # Lagrange multipliers give p_i=min(1,c/width_i) under sum(p_i*width_i)<=-sum(low_i).
        left, right = 0., float(width.max())
        for _ in range(100):
            c = (left + right) / 2
            if np.minimum(width, c).sum() <= -low.sum():
                left = c
            else:
                right = c
        probabilities[active] = np.minimum(1., left / width[active])
    return {
        "probability_all_high": float(np.prod(probabilities)),
        "expected_mean": float(np.mean(low + width * probabilities)),
        "high_probabilities": probabilities.tolist(),
    }


def matched_design_requirement(lower, upper, alpha):
    """Ideal minimum cell count if the new site's mean upper gain and RMS width match exactly."""
    low, high = map(lambda value: np.asarray(value, float), (lower, upper))
    if (low.ndim != 1 or low.shape != high.shape or not len(low) or not 0 < alpha < 1
            or not np.isfinite([low, high]).all() or np.any(low > high)):
        raise ValueError("Invalid projection inputs")
    best = high.mean()
    if best <= 0:
        return None
    required = math.log(1/alpha) * np.mean((high-low)**2) / (2 * best**2)
    return math.floor(required) + 1
