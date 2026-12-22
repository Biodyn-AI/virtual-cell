"""Estimate the reliability of each previous date and weight the native growth observations."""

import numpy as np
from repeat_drug_control_growth import growth_percent, historical_projections


def weighted_median(values, weights):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if np.all(weights == weights[0]):
        return float(np.median(values))
    order = np.argsort(values, kind="stable")
    w = weights[order]
    return float(np.interp(0.5, (np.cumsum(w) - 0.5 * w) / w.sum(), values[order]))


def precision_weights(centers, counts, variances):
    centers = np.asarray(centers)
    counts = np.asarray(counts)
    variances = np.asarray(variances)
    measured = (counts >= 2) & np.isfinite(variances)
    if not measured.any():
        return np.ones(len(centers))
    prior = float(np.median(variances[measured]))
    degrees = np.maximum(counts - 1, 0)
    shrunk = (np.where(measured, variances, 0.0) * degrees + 3 * prior) / (degrees + 3)
    uncertainty = shrunk * np.where(counts > 1, np.pi / (2 * counts), 1.0)
    drift = (1.4826 * np.median(np.abs(centers - np.median(centers)))) ** 2
    typical = np.median(uncertainty)
    variance = uncertainty + max(drift - typical, 0.1 * typical)
    if not np.any(variance > 0):
        return np.ones(len(centers))
    raw = 1 / np.maximum(
        variance, np.finfo(float).eps * max(float(variance.max()), 1.0)
    )
    middle = np.median(raw)
    raw = np.clip(raw, middle / 3.0, middle * 3.0)
    return raw / raw.mean()


def variance_projections(y, z, control, current, counts, growth_variance, log_variance):
    weights = precision_weights(y, counts, growth_variance)
    w = precision_weights(z, counts, log_variance)
    median = weighted_median(y, weights)
    if np.all(w == w[0]):
        physiological = float(
            historical_projections(y, z, control, current)["regularized_rate"]
        )
    else:
        dx = control - weighted_median(control, w)
        dy = z - weighted_median(z, w)
        ratio = weighted_median(z / control, w)
        slope = (np.sum(w * dx * dy) + 0.25 * ratio) / (np.sum(w * dx * dx) + 0.25)
        physiological = float(
            growth_percent(
                current * slope + weighted_median(z - slope * control, w), current
            )
        )
    replicated = counts >= 2
    return {
        "plate_weighted_median": median,
        "plate_weighted_mean": float(np.average(y, weights=weights)),
        "plate_weighted_rate": physiological,
        "plate_half_median_rate": 0.5 * (median + physiological),
        "plate_replicated_dates": float(np.mean(replicated)),
        "plate_prior_count_median": float(np.median(counts)),
        "plate_growth_sd_median": (
            float(np.sqrt(np.median(growth_variance[replicated])))
            if replicated.any()
            else 0.0
        ),
        "plate_log_sd_median": (
            float(np.sqrt(np.median(log_variance[replicated])))
            if replicated.any()
            else 0.0
        ),
        "plate_growth_n_effective": float(weights.sum() ** 2 / np.sum(weights**2)),
        "plate_log_n_effective": float(w.sum() ** 2 / np.sum(w**2)),
    }
