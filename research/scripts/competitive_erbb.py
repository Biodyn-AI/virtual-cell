"""Shared transforms for paired EGF and heregulin transfer challenges."""
import itertools

import numpy as np


def common_scale(curves):
    """Use a common response unit across ligands and preserve decreases."""
    curves = np.asarray(curves, dtype=float)
    if curves.ndim != 2 or curves.shape[0] != 2 or curves.shape[1] < 2 or not np.isfinite(curves).all():
        raise ValueError('Expected paired finite ligand trajectories including a baseline')
    delta = curves - curves[:, :1]
    peak = np.abs(delta).max()
    return delta / peak if peak else delta


def mixture_weights(forecasts, truth):
    """Fit convex MAE weights at quarter increments using only development folds."""
    forecasts, truth = np.asarray(forecasts, dtype=float), np.asarray(truth, dtype=float)
    if forecasts.shape[1:] != truth.shape or not np.isfinite(forecasts).all() or not np.isfinite(truth).all():
        raise ValueError('Forecasts and truth must be finite and aligned')
    best_error, best_weights = np.inf, None
    for ticks in itertools.product(range(4, -1, -1), repeat=len(forecasts) - 1):
        if sum(ticks) > 4:
            continue
        weights = np.asarray((*ticks, 4 - sum(ticks))) / 4
        error = np.abs(np.tensordot(weights, forecasts, axes=1) - truth).mean()
        if error < best_error - 1e-12:
            best_error, best_weights = error, weights
    return best_weights
