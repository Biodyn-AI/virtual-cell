"""Fit one robustly shrunk mixing weight from independent, equal-weight receiving units."""

import numpy as np

GRID = np.linspace(0.0, 1.0, 101)


def mix_forecasts(nominated, fallback, weight):
    """Combine two forecasts of the same quantity in its native measurement scale."""
    if not 0 <= weight <= 1:
        raise ValueError("Weight must be within [0,1]")
    nominated, fallback = np.asarray(nominated), np.asarray(fallback)
    if nominated.shape != fallback.shape:
        raise ValueError("Forecast shapes differ")
    return weight * nominated + (1.0 - weight) * fallback


def loss_curve(nominated, fallback, observed, units, scale=1.0):
    """Return one absolute-loss curve per sorted unique reference unit; missing outputs are omitted."""
    nominated, fallback, observed = map(np.asarray, (nominated, fallback, observed))
    units = np.asarray(units)
    scale = np.asarray(scale)
    if (
        observed.ndim != 2
        or len(units) != len(observed)
        or observed.shape != nominated.shape
        or observed.shape != fallback.shape
    ):
        raise ValueError(
            "Expected equally shaped sample-by-output arrays and one unit per sample"
        )
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("Positive finite output scales required")
    if np.any(~np.isfinite(nominated[np.isfinite(observed)])) or np.any(
        ~np.isfinite(fallback[np.isfinite(observed)])
    ):
        raise ValueError("Component failed to forecast a measured output")
    unique, inverse = np.unique(units, return_inverse=True)
    mask = np.isfinite(observed)
    n = mask.sum(1)
    valid = n > 0
    counts = np.bincount(inverse[valid], minlength=len(unique))
    if (counts == 0).any():
        raise ValueError("A receiving unit has no measured outputs")
    curve = np.empty((len(unique), len(GRID)))
    for i, w in enumerate(GRID):
        residual = abs(mix_forecasts(nominated, fallback, w) - observed) / scale
        row = np.nansum(np.where(mask, residual, 0.0), axis=1)[valid] / n[valid]
        curve[:, i] = (
            np.bincount(inverse[valid], weights=row, minlength=len(unique)) / counts
        )
    return curve


def fit_weight(reference_loss, shrink=True):
    """Learn a weight, pulling it toward the equal mix with eight reference-unit equivalents."""
    reference_loss = np.asarray(reference_loss)
    if (
        reference_loss.ndim != 2
        or reference_loss.shape[1] != len(GRID)
        or len(reference_loss) == 0
        or not np.isfinite(reference_loss).all()
    ):
        raise ValueError(
            "Expected at least one complete unit-level grid of reference losses"
        )
    curve = reference_loss.mean(0)
    tied = np.flatnonzero(np.isclose(curve, curve.min(), rtol=1e-12, atol=1e-14))
    index = tied[np.argmin(abs(tied - 50))]
    if shrink:
        # The grid index is an integer percentage. Exact ties round to even,
        # independent of the platform's floating-point representation of 0.01.
        numerator = len(reference_loss) * int(index) + 8 * 50
        denominator = len(reference_loss) + 8
        whole, remainder = divmod(numerator, denominator)
        index = whole + int(
            2 * remainder > denominator
            or (2 * remainder == denominator and whole % 2 == 1)
        )
    return float(GRID[index])
