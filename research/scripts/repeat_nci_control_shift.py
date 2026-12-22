"""Describe changes in untreated assay signal for complete three-dose profiles."""

import numpy as np


def curve_control_shift(curves, doses, current_log_growth, historical_log_growth):
    """Return each curve's median absolute control shift in log2 units and its band."""
    curves = np.asarray(curves)
    doses = np.asarray(doses)
    current = np.asarray(current_log_growth, dtype=float)
    previous = np.asarray(historical_log_growth, dtype=float)
    if curves.ndim != 1 or curves.size == 0 or any(
        values.shape != curves.shape for values in (doses, current, previous)
    ):
        raise ValueError("Expected aligned, nonempty dose rows")
    if not np.isfinite(current).all() or not np.isfinite(previous).all():
        raise ValueError("Control growth must be finite")

    order = np.lexsort((doses, curves))
    _, inverse, counts = np.unique(curves, return_inverse=True, return_counts=True)
    if np.any(counts != 3) or np.any(doses[order].reshape(-1, 3) != [0, 1, 2]):
        raise ValueError("Each curve must contain dose indices 0, 1 and 2 exactly once")

    change = np.abs(current[order] - previous[order]) / np.log(2)
    shift = np.median(change.reshape(-1, 3), axis=1)[inverse]
    return shift, np.searchsorted([0.25, 1.0], shift, side="right")
