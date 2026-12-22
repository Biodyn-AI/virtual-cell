"""Use separate RNA cultures to estimate both average zero risk and concordance."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, gammaln, xlogy

from repeat_hela_shared_zero import occupancy_probability


def culture_count_probability(probability, observed, zeros, concentration):
    """Probability of exactly this many zero-conversion cultures among those measured."""
    probability, observed, zeros = np.broadcast_arrays(probability, observed, zeros)
    if (np.any(~np.isfinite(probability)) or np.any((probability < 0) | (probability > 1))
            or np.any((observed < 1) | (observed != np.floor(observed)))
            or np.any((zeros < 0) | (zeros > observed) | (zeros != np.floor(zeros)))
            or not concentration > 0):
        raise ValueError("Invalid probability, culture counts or beta concentration")
    nonzeros = observed - zeros
    log_choose = gammaln(observed + 1) - gammaln(zeros + 1) - gammaln(nonzeros + 1)
    if np.isposinf(concentration):
        return np.exp(log_choose + xlogy(zeros, probability) + xlogy(nonzeros, 1 - probability))
    # At zero or one the beta distribution degenerates. Handle these exactly.
    inner = (probability > 0) & (probability < 1)
    mass = np.asarray(((probability == 0) & (zeros == 0)) |
                      ((probability == 1) & (nonzeros == 0)), dtype=float)
    alpha = concentration * probability[inner]
    beta = concentration * (1 - probability[inner])
    mass[inner] = np.exp(log_choose[inner] + betaln(alpha + zeros[inner], beta + nonzeros[inner])
                         - betaln(alpha, beta))
    return mass


def measurable_count_weights(training_depth, observed, query_depth, cultures, neighbors=64):
    """Estimate the number of measurable cultures given depth and at least one measurement."""
    training_depth, query_depth, observed = map(np.asarray, (training_depth, query_depth, observed))
    if (training_depth.ndim != 1 or observed.shape != training_depth.shape or not len(observed)
            or query_depth.ndim != 1 or neighbors < 1 or not np.isfinite(training_depth).all()
            or not np.isfinite(query_depth).all() or np.any((observed < 1) | (observed > cultures))
            or not np.issubdtype(observed.dtype, np.integer)):
        raise ValueError("Expected finite depths and one measured culture count per calibration gene")
    # If two genes tie in depth, their order in the frozen source roster breaks the tie.
    weights = np.empty((len(query_depth), cultures))
    for row, depth in enumerate(query_depth):
        nearest = np.argsort(abs(training_depth - depth), kind="stable")[:neighbors]
        weights[row] = np.bincount(observed[nearest], minlength=cultures + 1)[1:] / len(nearest)
    return weights


def fit_culture_counts(exposure, groups, observed, zeros, *, independent=False):
    """Fit a shared count dispersion and within-gene concordance from calibration cultures."""
    groups = np.asarray(groups)
    labs = len(np.unique(groups))
    if not np.array_equal(np.unique(groups), np.arange(labs)):
        raise ValueError("Fit groups must start at zero")

    def loss(parameters):
        concentration = np.inf if independent else np.exp(parameters[-1])
        single = occupancy_probability(exposure, groups, parameters[:labs + 1], "gamma")
        prob = culture_count_probability(single, observed, zeros, concentration)
        return -np.log(np.maximum(prob, 1e-30)).mean()

    bounds = [(-12., 12.)] * labs + [(-5., 6.)] + ([] if independent else [(-7., 8.)])
    fits = []
    for scale, shape in ((-1., 0.), (0., -1.), (1., 1.)):
        start = [scale] * labs + [shape] + ([] if independent else [0.])
        fit = minimize(loss, start, bounds=bounds, method="L-BFGS-B", options={"maxiter": 300, "ftol": 1e-13})
        if fit.success and np.isfinite(fit.fun):
            fits.append(fit)
    if not fits:
        raise RuntimeError("The culture-count likelihood failed to converge")
    fit = min(fits, key=lambda fit: fit.fun)
    return fit.x[:labs + 1], np.inf if independent else np.exp(fit.x[-1])
