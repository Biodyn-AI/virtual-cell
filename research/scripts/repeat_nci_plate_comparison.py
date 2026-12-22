"""Compare serial cell-growth predictions to disjoint same-date assay plates."""

from itertools import combinations

import numpy as np


def paired_plate_errors(plate_growth, forecasts):
    """Return dose-level absolute errors for each model and an alternate physical plate."""
    growth = np.asarray(plate_growth, dtype=float)
    forecast = np.asarray(forecasts, dtype=float)
    if growth.ndim != 2 or growth.shape[0] < 2 or growth.shape[1] != 3:
        raise ValueError("A repeat comparison requires at least two complete three-dose plates")
    if forecast.ndim != 2 or forecast.shape[0] != 3 or forecast.shape[1] == 0:
        raise ValueError("Expected three concentrations for each model")
    if not np.isfinite(growth).all() or not np.isfinite(forecast).all():
        raise ValueError("Plate measurements and issued model values must be finite")

    # Each plate is the outcome equally often in all ordered, disjoint pairs.
    # Absolute error is symmetric, so the unordered pairs suffice for plate agreement.
    model_error = np.abs(growth[:, :, None] - forecast).mean(axis=0)
    plate_error = np.mean([np.abs(a - b) for a, b in combinations(growth, 2)], axis=0)
    return np.column_stack((model_error, plate_error))
