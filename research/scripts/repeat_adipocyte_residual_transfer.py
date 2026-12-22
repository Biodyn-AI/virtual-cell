"""Transfer a historical gene-specific residual in log2 relative protein abundance."""
import numpy as np


WEIGHTS = (0., .25, .5, .75, 1.)


def apply_residual(kinetic, historical_residual, weight):
    """Keep weight zero as the uncorrected mechanistic forecast."""
    kinetic, residual = np.asarray(kinetic, float), np.asarray(historical_residual, float)
    if (kinetic.ndim != 1 or residual.shape != kinetic.shape or not len(kinetic)
            or not np.isfinite(kinetic).all() or not np.isfinite(residual).all()
            or not np.isfinite(weight) or not 0 <= weight <= 1):
        raise ValueError("Expected matched finite gene arrays and a weight between zero and one")
    return kinetic + weight * residual


def fit_weight(kinetic, historical_residual, measured):
    """Choose one coefficient on a distinct previously scored reference cohort."""
    measured = np.asarray(measured, float)
    if measured.shape != np.shape(kinetic) or not np.isfinite(measured).all():
        raise ValueError("Reference outcomes must match the aligned gene roster")
    return min(WEIGHTS, key=lambda w: np.mean(np.abs(measured - apply_residual(kinetic, historical_residual, w))))
