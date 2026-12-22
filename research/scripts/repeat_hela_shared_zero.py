"""Fit effective depth per laboratory and one shared RNA readout dispersion."""
import numpy as np
from scipy.optimize import minimize


def occupancy_probability(log_exposure, groups, coefficients, family):
    """Return a zero-conversion probability for the specified positive count exposure."""
    exposure, site = np.asarray(log_exposure, float), np.asarray(groups)
    parameters = np.asarray(coefficients, float)
    if (exposure.ndim != 1 or site.shape != exposure.shape or parameters.ndim != 1
            or len(parameters) < 2 or not np.issubdtype(site.dtype, np.integer)
            or np.any((site < 0) | (site >= len(parameters) - 1))
            or not np.isfinite(exposure).all() or not np.isfinite(parameters).all()):
        raise ValueError("Expected finite log exposures and one scale for each laboratory")
    log_mean = exposure + parameters[site]
    shape = np.exp(parameters[-1])
    if family == "gamma":
        log_prob = -shape * np.logaddexp(0., log_mean - parameters[-1])
    elif family == "weibull":
        log_prob = -np.exp(np.clip(shape * log_mean, -70., 30.))
    elif family == "log_logistic":
        log_prob = -np.logaddexp(0., shape * log_mean)
    else:
        raise ValueError("Unknown zero-probability family")
    return np.exp(log_prob)


def fit_shared_occupancy(log_exposure, groups, zero, family):
    """Fit the binary likelihood without weighting genes by laboratory or by class."""
    groups, zero = np.asarray(groups), np.asarray(zero)
    labs = np.unique(groups)
    if (not len(labs) or not np.array_equal(labs, np.arange(len(labs)))
            or zero.dtype != bool or zero.shape != groups.shape):
        raise ValueError("Each observation requires a zero indicator and a laboratory")

    def nll(parameters):
        prob = occupancy_probability(log_exposure, groups, parameters, family)
        return -np.log(np.maximum(np.where(zero, prob, 1 - prob), 1e-15)).mean()

    fits = []
    for scale, shape in ((-2., -1.), (0., 0.), (1., 2.)):
        initial = [scale] * len(labs) + [shape]
        fit = minimize(nll, initial, method="L-BFGS-B",
                       bounds=[(-14., 14.)] * len(labs) + [(-5., 8.)],
                       options={"ftol": 1e-13, "maxiter": 300})
        if fit.success and np.isfinite(fit.fun):
            fits.append(fit)
    if not fits:
        raise RuntimeError("The shared zero-conversion likelihood failed to converge")
    return min(fits, key=lambda fit: fit.fun).x
