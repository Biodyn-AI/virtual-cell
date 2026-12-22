"""Fit the shape of an apparent Weibull decline to three earlier RNA labeling measurements."""

import numpy as np
from scipy.optimize import least_squares

from repeat_rna_three_clock import check_inputs


def transformed_hours(first, second, target, power):
    """Keep the last observed hour fixed while varying how quickly apparent loss accelerates."""
    if not np.isfinite([first, second, target, power]).all() or not 0 < first < second < target or power <= 0:
        raise ValueError("Provide increasing positive hours and a positive shape exponent")
    return second * (np.array([first, second, target]) / second) ** power


def fit_power_clock(counts, rate, first, second):
    """Estimate a rate multiplier and shape from median log-fraction changes in reference genes."""
    check_inputs(counts, rate, first)
    if not np.isfinite(second) or second <= first:
        raise ValueError("The second collection must follow the first")
    fraction = (counts[:, :, 0] + .5) / (counts[:, :, 1] + 1.)
    observed = np.diff(np.log(fraction), axis=1)
    rates = np.asarray(rate)[:, None]

    def residual(parameters):
        scale, power = np.exp(parameters)
        first_exposure = second * (first / second) ** power
        interval = np.array([first_exposure, second - first_exposure])
        return np.median(observed + scale * rates * interval, axis=0)

    fit = least_squares(residual, np.zeros(2), bounds=(np.log([.125, .25]), np.log([8., 3.])),
                        ftol=1e-12, xtol=1e-12, gtol=1e-12)
    scale, power = np.exp(fit.x)
    return float(scale), float(power), fit.fun.tolist()
