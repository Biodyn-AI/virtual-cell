"""Model the probability and measured fraction of zero RNA conversions."""
import numpy as np
from scipy.optimize import minimize


def gamma_poisson_zero(exposure, scale, shape):
    """Zero-count mass after gamma mixing of the expected conversion count."""
    exposure = np.asarray(exposure, float)
    if (not np.isfinite(exposure).all() or np.any(exposure < 0)
            or not np.isfinite(scale) or scale <= 0 or np.isnan(shape) or shape <= 0):
        raise ValueError("Expected nonnegative exposures and positive count parameters")
    mean = scale * exposure
    if np.isposinf(shape):
        return np.exp(-mean)
    return np.exp(-shape * np.log1p(mean / shape))


def fit_zero_mass(exposure, observed_zero, poisson=False):
    """Fit the binary likelihood of a measured zero, using only calibration genes."""
    exposure, zero = np.asarray(exposure, float), np.asarray(observed_zero)
    if zero.dtype != bool or exposure.ndim != 1 or zero.shape != exposure.shape or not len(zero):
        raise ValueError("Each exposure needs a measured zero indicator")

    def unpack(coefficients):
        return np.exp(coefficients[0]), np.inf if poisson else np.exp(coefficients[1])

    def nll(coefficients):
        probability = gamma_poisson_zero(exposure, *unpack(coefficients))
        observed_mass = np.where(zero, probability, 1 - probability)
        return -np.log(np.maximum(observed_mass, 1e-15)).mean()

    starts = [[0.]] if poisson else [[-2., -1.], [0., 1.], [2., 4.]]
    fits = [minimize(nll, start, bounds=[(-14., 14.)] * len(start),
                     method="L-BFGS-B", options={"ftol": 1e-13}) for start in starts]
    valid = [fit for fit in fits if fit.success and np.isfinite(fit.fun)]
    if not valid:
        raise RuntimeError("Zero-probability likelihood failed to converge")
    return unpack(min(valid, key=lambda fit: fit.fun).x)


def mixture_median(probability, positive_samples):
    """Take the lower empirical median after putting the specified mass at zero."""
    p, samples = np.asarray(probability, float), np.asarray(positive_samples, float)
    if (p.ndim != 1 or samples.ndim != 2 or samples.shape[0] != len(p)
            or samples.shape[1] == 0 or not np.isfinite(samples).all() or np.any(samples <= 0)
            or not np.isfinite(p).all() or np.any((p < 0) | (p > 1))):
        raise ValueError("Expected probabilities and strictly positive samples for each gene")
    positive_q = np.divide(.5 - p, 1 - p, out=np.zeros_like(p), where=p < .5)
    ranks = np.maximum(0, np.ceil(positive_q * samples.shape[1]).astype(int) - 1)
    values = np.sort(samples, axis=1)[np.arange(len(p)), ranks]
    return np.where(p >= .5, 0., values)
