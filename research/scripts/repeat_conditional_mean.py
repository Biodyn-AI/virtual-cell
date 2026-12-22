"""Finite-sample lower bounds for the mean of independent, nonidentically distributed bounded gains."""

import math
import numpy as np


def bounds(widths, gains, alpha):
    widths = np.asarray(widths, dtype=float)
    gains = np.asarray(gains, dtype=float)
    if (
        widths.ndim != 1
        or not len(widths)
        or widths.shape != gains.shape
        or not np.isfinite(widths).all()
        or not np.isfinite(gains).all()
        or np.any(widths < 0)
        or not 0 < alpha < 1
    ):
        raise ValueError(
            "Expected finite nonnegative physical separations, aligned gains and a valid family allocation"
        )
    tolerance = 3e-13 * np.maximum(1.0, widths)
    if np.any(np.abs(gains) > widths + tolerance):
        raise ValueError(
            "Measured mean absolute-error gain exceeds the paired forecast separation"
        )
    maximum = float(widths.max())
    if maximum == 0:
        return dict(lower=0.0, e_zero=1.0, fixed_lambda=None)
    # Clipping covers only verified rounding discrepancies in the unstandardized native loss.
    fractional = np.clip(gains, -widths, widths) / maximum
    if np.any(fractional == -1):
        return dict(lower=-float(widths.mean()), e_zero=0.0, fixed_lambda=1 / maximum)
    log_e = math.fsum(math.log1p(v) for v in fractional)
    lower = maximum * math.expm1((log_e + math.log(alpha)) / len(widths))
    return dict(
        lower=max(-float(widths.mean()), lower),
        e_zero=math.exp(log_e),
        fixed_lambda=1 / maximum,
    )


def extreme_null(widths):
    widths = np.asarray(widths, dtype=float)
    if widths.ndim != 1 or not np.isfinite(widths).all() or np.any(widths < 0):
        raise ValueError("Invalid physical separation")
    positive = widths[widths > 0]
    if not len(positive):
        return 1.0, np.array([])
    # Allocate the composite null mean across cells. Small-width cells can receive probability one.
    ordered = np.sort(positive)
    budget = float(ordered.sum()) / 2
    for i, size in enumerate(ordered):
        threshold = budget / (len(ordered) - i)
        if threshold <= size:
            break
        budget -= size
    probabilities = np.minimum(1.0, threshold / positive)
    if abs(float(positive @ (2 * probabilities - 1))) > 1e-12 * positive.sum():
        raise ValueError("Composite null witness has nonzero overall mean")
    return math.prod(probabilities), probabilities
