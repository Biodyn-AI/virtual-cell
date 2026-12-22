"""Pool measured log RNA rates using their calibrated within-library uncertainties."""

import numpy as np
from scipy.optimize import minimize


def triplet_loss(parameters, rates, shapes, prior=True):
    """Mean joint Gaussian NLL and its gradient, or the two-difference likelihood."""
    mean = parameters[0]
    population, *components = np.exp(parameters[1:])
    floors, slopes = np.split(np.asarray(components), 2)
    variances = floors + shapes*slopes
    precision = 1/variances
    total = precision.sum(axis=1)
    errors = rates-mean if prior else rates
    if prior:
        conditional = 1/(1/population+total)
        logdet_adjustment = np.log1p(population*total)
        dimensions = 3
    else:
        # With no gene prior only the two independent library differences
        # identify noise. Their determinant is prod(variances) * sum(precisions).
        conditional = 1/total
        logdet_adjustment = np.log(total)
        dimensions = 2
    shift = conditional*np.sum(precision*errors, axis=1)
    alpha = precision*(errors-shift[:, None])
    logdet = np.log(variances).sum(axis=1) + logdet_adjustment
    value = .5*np.mean(dimensions*np.log(2*np.pi)+logdet+np.sum(errors*alpha, axis=1))
    # Diagonal of the inverse covariance follows the rank-one inverse formula.
    dv = .5*(precision-conditional[:, None]*precision**2-alpha**2)
    dp = .5*population*np.mean(total/(1+population*total)-alpha.sum(axis=1)**2) if prior else 0.
    gradient = np.r_[-alpha.sum(axis=1).mean() if prior else 0., dp,
                     dv.mean(axis=0)*floors, (dv*shapes).mean(axis=0)*slopes]
    return value, gradient


def conditional_rate(rates, variances, mean, population):
    """Forecast a third measurement with two independent, unequal-precision sources."""
    precision = 1/variances[:, :2]
    prior_precision = 1/population
    posterior = 1/(precision.sum(axis=1)+prior_precision)
    prediction = posterior*(np.sum(precision*rates, axis=1)+prior_precision*mean)
    return prediction, np.sqrt(posterior+variances[:, 2])


def fit_library_pool(train_rates, third, train_log_variance, query_rates, query_log_variance,
                     *, prior=True, differential=True, offsets=True):
    """Estimate library floors and scale factors on complete calibration triplets."""
    center = np.median(train_log_variance, axis=0)

    def relative_shape(log_variances):
        relative = np.exp(np.clip(log_variances-center, -12., 12.))
        return relative if differential else np.zeros_like(relative)

    shifts = np.median(third[:, None]-train_rates, axis=0) if offsets else np.zeros(2)
    complete = np.column_stack([train_rates+shifts, third])
    shapes = relative_shape(train_log_variance)
    bounds = [(None, None), (-14., 5.)] if prior else [(0., 0.), (0., 0.)]
    bounds += [(-14., 5.)]*3 + ([(-14., 5.)]*3 if differential else [(0., 0.)]*3)
    noise = max(.01, np.median(np.var(complete, axis=1)))
    fits = []
    for allocation in (.25, .75, .50):
        start = np.r_[np.mean(third), np.log(max(.01, np.var(third))),
                      np.full(3,np.log(noise*(1-allocation))), np.full(3,np.log(noise*allocation))]
        fit = minimize(triplet_loss, start, args=(complete, shapes, prior), method='L-BFGS-B',
                       jac=True, bounds=bounds, options={'maxiter':600, 'ftol':1e-12, 'gtol':1e-7})
        if fit.success and np.isfinite(fit.fun):
            fits.append(fit)
        if allocation==.75 and fits:
            break
    if not fits:
        raise RuntimeError("The calibrated library noise likelihood did not converge")
    best = min(fits, key=lambda fit: fit.fun)
    parameters = best.x
    query_variance = np.exp(parameters[2:5])+np.exp(parameters[5:])*relative_shape(query_log_variance)
    prediction, sd = conditional_rate(query_rates+shifts, query_variance, parameters[0],
                                      np.exp(parameters[1]) if prior else np.inf)
    return prediction, sd, dict(parameters=parameters.tolist(), shifts=shifts.tolist(),
                                calibration_medians=center.tolist(), loss=float(best.fun),
                                converged_starts=len(fits), iterations=int(best.nit))
