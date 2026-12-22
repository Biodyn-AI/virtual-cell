"""Model uncertainty in an apparent log RNA turnover rate after a labeling pulse."""

import numpy as np


def log_counting_variance(log_rate, depth, hours):
    """Propagate ideal binomial fraction noise through the inverse labeling curve."""
    depth = np.asarray(depth)
    if hours <= 0 or np.any(depth <= 0):
        raise ValueError("Both duration and read counts must be positive")
    log_exposure = np.asarray(log_rate) + np.log(hours)
    exposure = np.exp(log_exposure)
    # log(expm1(x)) stays accurate on short pulses and avoids positive overflow
    # on long pulses when the labeled fraction is indistinguishable from one.
    log_odds = exposure + np.log(-np.expm1(-exposure))
    return log_odds - 2*log_exposure - np.log(depth)


def fit_variance_floor(train_log_variance, residuals, query_log_variance):
    """Profile a common scale and fit the relative contribution of counting noise."""
    center = np.median(train_log_variance)
    train = np.exp(np.clip(train_log_variance - center, -12., 12.))
    query = np.exp(np.clip(query_log_variance - center, -12., 12.))
    fractions = np.linspace(0., 1., 101)
    shapes = (1. - fractions) + train[:, None] * fractions
    scales = np.maximum(np.mean(np.asarray(residuals)[:, None]**2 / shapes, axis=0), 1e-12)
    # At the fitted scale, the mean standardized squared residual is one.
    best = np.argmin(np.log(scales) + np.mean(np.log(shapes), axis=0))
    weight = fractions[best]
    return np.sqrt(scales[best] * ((1. - weight) + query*weight)), float(weight)
