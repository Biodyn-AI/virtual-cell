"""Decompose a paired drug-order Brier score across and within prespecified tumor lineages."""

import numpy as np


def brier_components(truth, forecasts, lineages, counts):
    """Return one activity per draw, drug pair and rule with a whole donor as the sample unit."""
    truth = np.asarray(truth, dtype=float)
    forecasts = np.asarray(forecasts, dtype=float)
    counts = np.asarray(counts, dtype=float)
    lineages = np.asarray(lineages)
    if (forecasts.ndim != 3 or truth.shape != forecasts.shape[:2]
            or lineages.shape != (len(truth),) or counts.ndim != 2 or counts.shape[1] != len(truth)
            or np.any(counts < 0) or not np.isfinite(counts).all() or np.any(counts.sum(1) <= 0)
            or not np.isfinite(forecasts).all() or not np.isfinite(truth).all()):
        raise ValueError('Expected finite donor-pair outcomes, probability forecasts and nonnegative donor counts')
    if np.any((forecasts < 0) | (forecasts > 1)) or np.any((truth < 0) | (truth > 1)):
        raise ValueError('Brier inputs must be in [0, 1]')
    draws = len(counts)
    pairs, rules = forecasts.shape[1:]
    weights = counts / counts.sum(1, keepdims=True)

    def average(values):
        return (weights @ values.reshape(len(truth), -1)).reshape(draws, *values.shape[1:])

    mean_y = average(truth)[:, :, None]
    mean_p = average(forecasts)
    squared_mean_p = mean_p**2
    mean_p2 = average(forecasts**2)
    mean_py = average(forecasts * truth[:, :, None])
    mean_y2 = average(truth**2)[:, :, None]
    lineage_p2 = np.zeros_like(mean_p)
    lineage_py = np.zeros_like(mean_p)
    # Weight a lineage mean by its observed mass in this individual donor resample.
    for lineage in np.unique(lineages):
        which = lineages == lineage
        local = weights[:, which]
        mass = local.sum(1)[:, None, None]
        sum_p = (local @ forecasts[which].reshape(which.sum(), -1)).reshape(draws, pairs, rules)
        sum_y = (local @ truth[which])[:, :, None]
        inverse_mass = np.divide(1., mass, out=np.zeros_like(mass), where=mass > 0)
        lineage_p2 += sum_p**2 * inverse_mass
        lineage_py += sum_p * sum_y * inverse_mass

    covariance_within = mean_py - lineage_py
    return {
        'brier': mean_p2 - 2*mean_py + mean_y2,
        'response_variance': mean_y2 - mean_y**2,
        'squared_mean_bias': (mean_p - mean_y)**2,
        'between_lineage_skill': 2*(lineage_py - mean_p*mean_y) - (lineage_p2 - squared_mean_p),
        'within_lineage_skill': 2*covariance_within - (mean_p2 - lineage_p2),
        'permuted_within_lineage_cost': 2*covariance_within,
    }
