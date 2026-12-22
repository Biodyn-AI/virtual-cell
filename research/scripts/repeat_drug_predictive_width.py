"""Estimate uncertainty in a central-dose viability measurement from four neighboring wells."""

import numpy as np
from scipy.special import softmax


LEVELS = np.array([.05, .25, .50, .75, .95])


def hill_predictive_components(basis, neighbors, scales=(.025, .05, .10, .20, .40)):
    """Integrate over dose-response shapes, asymptotes and assay error scales.

    For each fixed Hill shape, high- and low-dose asymptotes have independent
    Gaussian priors. Four noisy measurements update both. The future variance
    includes the measurement error of the held well.
    """
    basis = np.asarray(basis, float)
    neighbors = np.asarray(neighbors, float)
    scales = np.asarray(scales, float)
    if (basis.ndim != 3 or basis.shape[2] != 5 or not basis.shape[1]
            or neighbors.shape != (len(basis), 4) or not np.isfinite(neighbors).all()
            or not np.isfinite(basis).all() or np.any((basis < 0) | (basis > 1))
            or scales.ndim != 1 or not len(scales) or not np.isfinite(scales).all() or np.any(scales <= 0)):
        raise ValueError("Expected finite Hill shapes, four observed wells and positive noise scales")

    high = basis[:, :, [0, 1, 3, 4]]  # Fraction of upper asymptote at each observed dose.
    low = 1 - high
    target_high = basis[:, :, 2]
    target_low = 1 - target_high
    y = neighbors[:, None, :]
    prior_low, prior_high = 1 / .65**2, 1 / .13**2
    log_weight, centers, variances, assay_variances = [], [], [], []
    for scale in scales:
        precision = 1 / scale**2
        a = prior_low + precision * (low**2).sum(axis=2)
        b = precision * (low * high).sum(axis=2)
        c = prior_high + precision * (high**2).sum(axis=2)
        rhs_low = precision * (low * y).sum(axis=2)
        rhs_high = prior_high + precision * (high * y).sum(axis=2)
        determinant = a * c - b**2
        post_low = (c * rhs_low - b * rhs_high) / determinant
        post_high = (a * rhs_high - b * rhs_low) / determinant
        centers.append(target_low * post_low + target_high * post_high)
        param_var = (c * target_low**2 - 2 * b * target_low * target_high + a * target_high**2) / determinant
        variances.append(scale**2 + param_var)
        assay_variances.append(np.full(determinant.shape, scale**2))
        # The determinant and scale normalization are essential when comparing
        # differently noisy laboratory curves. Common additive constants cancel.
        fit = precision * (y**2).sum(axis=2) + prior_high - rhs_low * post_low - rhs_high * post_high
        log_weight.append(-4 * np.log(scale) - .5 * (np.log(determinant) + fit))
    weights = softmax(np.concatenate(log_weight, axis=1), axis=1)
    centers = np.concatenate(centers, axis=1)
    return weights, centers, np.concatenate(variances, axis=1), np.concatenate(assay_variances, axis=1)


def hill_predictive_moments(basis, neighbors, scales=(.025, .05, .10, .20, .40)):
    """Summarize the mean, total predictive uncertainty and assay noise of the mixture."""
    weights, centers, conditional_variance, assay_variance = hill_predictive_components(basis, neighbors, scales)
    mean = (weights * centers).sum(axis=1)
    variance = (weights * (conditional_variance + (centers - mean[:, None])**2)).sum(axis=1)
    noise = (weights * assay_variance).sum(axis=1)
    return np.column_stack([mean, np.sqrt(variance), np.sqrt(noise)])


def interval_score(observed, quantiles):
    """Weighted interval score for central 50% and 90% intervals and the median."""
    observed = np.asarray(observed, float)
    quantiles = np.asarray(quantiles, float)
    if (observed.ndim != 1 or quantiles.shape != (len(observed), len(LEVELS))
            or not np.isfinite(observed).all() or not np.isfinite(quantiles).all()
            or (np.diff(quantiles, axis=1) < 0).any()):
        raise ValueError("Expected five ordered finite quantiles per observation")
    residual = observed[:, None] - quantiles
    return 2 * np.maximum(LEVELS * residual, (LEVELS - 1) * residual).mean(axis=1)
