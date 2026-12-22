"""Predict measured RNA decay rates after relative recovery of new and old molecules."""

import numpy as np


def recovered_log_rate(log_rate, hours, log_multiplier):
    """Apply a recovery multiplier to the odds of labeled RNA and invert the pulse."""
    if hours <= 0 or not np.isfinite(hours):
        raise ValueError("The labeling pulse must have a finite positive duration")
    exposure = hours * np.exp(log_rate)
    # log(expm1(exposure)) remains finite when the labeled fraction rounds to 1.
    log_odds = exposure + np.log(-np.expm1(-exposure))
    return np.log(np.logaddexp(0., log_odds + log_multiplier)) - np.log(hours)


def calibrate_source(anchor_rate, observed, query_rate, hours):
    """Fit recovery on the anchors and give each anchor its own held-out forecast."""
    if len(anchor_rate) < 2 or np.shape(anchor_rate) != np.shape(observed):
        raise ValueError("Calibration requires at least two aligned anchor observations")
    grid = np.arange(-120, 121) / 40
    grid = grid[np.argsort(abs(grid), kind="stable")]
    possible = recovered_log_rate(anchor_rate[:, None], hours, grid)
    errors = abs(possible - observed[:, None])
    index = np.argmin(errors.mean(axis=0))
    # Direct summation of the remaining rows avoids roundoff from subtracting
    # a large excluded error from the total for a grid setting.
    order = np.arange(len(observed))
    excluded = [np.argmin(errors[order != row].mean(axis=0)) for row in order]
    return (recovered_log_rate(query_rate, hours, grid[index]),
            possible[order, excluded], float(grid[index]))
