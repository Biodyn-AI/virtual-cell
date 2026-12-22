"""Estimate a receiving assay's decay-rate distribution from its two early measurements."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from repeat_rna_binomial_decay import RATES, RETENTION, conditional_grid

MODES = ("coverage", "common", "fixed_slope", "no_historical_slope")


def rate_terms(theta, centered, coverage, mode):
    if mode not in MODES:
        raise ValueError("Unknown rate-prior model")
    slope = {"fixed_slope": 0.5, "no_historical_slope": 0.0}.get(mode, theta[1])
    index = coverage if mode == "coverage" else np.zeros(len(coverage), dtype=int)
    width = np.exp(theta[2:][index])
    deviation = np.log(RATES)[None, :] - (theta[0] + slope * centered)[:, None]
    return deviation, width, index


def log_weights(theta, centered, coverage, mode):
    delta, width, _ = rate_terms(theta, centered, coverage, mode)
    kernel = -0.5 * (delta / width[:, None]) ** 2
    return kernel - logsumexp(kernel, axis=1, keepdims=True)


def estimate_prior(log_evidence, centered, coverage, mode):
    """Fit the normalized log-rate prior by marginal likelihood using early counts only."""
    if log_evidence.shape != (len(centered), len(RATES)) or np.any((coverage < 0) | (coverage > 2)):
        raise ValueError("Malformed gene, rate or source roster")
    evidence = log_evidence - log_evidence.max(axis=1, keepdims=True)
    number_widths = 3 if mode == "coverage" else 1
    bounds = [(np.log(RATES[0]), np.log(RATES[-1])), (0, 2)] + [(np.log(.1), np.log(2.5))] * number_widths
    if mode == "no_historical_slope":
        bounds[1] = (0, 0)
    if mode == "fixed_slope":
        bounds[1] = (.5, .5)

    def loss_and_gradient(theta):
        delta, width, index = rate_terms(theta, centered, coverage, mode)
        location_score = delta / width[:, None] ** 2
        scale_score = delta * location_score
        kernel = -0.5 * scale_score
        log_prior = kernel - logsumexp(kernel, axis=1, keepdims=True)
        posterior = evidence + log_prior
        loglike = logsumexp(posterior, axis=1)
        shift = np.exp(posterior - loglike[:, None]) - np.exp(log_prior)
        by_gene = (shift * location_score).sum(axis=1)
        by_scale = (shift * scale_score).sum(axis=1)
        gradients = [by_gene.mean(), (by_gene * centered).mean()]
        gradients.extend(np.bincount(index, weights=by_scale, minlength=number_widths) / len(centered))
        return -loglike.mean(), -np.asarray(gradients)

    initial = [-1.6, .5, *([np.log(.75)] * number_widths)]
    best = minimize(loss_and_gradient, initial, jac=True, bounds=bounds, method="L-BFGS-B",
                    options={"ftol": 1e-10, "maxiter": 100})
    if not best.success:
        raise RuntimeError(f"Early-count rate prior failed to converge: {best.message}")
    return best.x, float(best.fun)


def developmental_predictions(counts, rate, coverage, folds):
    evidence = np.stack([conditional_grid(*row, RETENTION)[0] for row in counts])
    priors = {k: np.empty_like(evidence) for k in MODES}
    fitted = {}
    for fold in sorted(set(folds)):
        fit, test = folds != fold, folds == fold
        for mode in MODES:
            params, loss = estimate_prior(evidence[fit], rate[fit], coverage[fit], mode)
            priors[mode][test] = log_weights(params, rate[test], coverage[test], mode)
            fitted[f"{fold}/{mode}"] = {"parameters": params.tolist(), "early_negative_log_likelihood_relative_to_gene_max": loss}
    out = {f"{m}/{k}": np.empty(len(counts)) for m in MODES for k in ("mean","median")}
    for i, row in enumerate(counts):
        marginal, q, weights = conditional_grid(*row, RETENTION)
        future = q * RETENTION[:, None]**2
        order = np.argsort(future, axis=None)
        ordered = future.ravel()[order]
        mean_given_rate = (future * weights).sum(axis=1)
        for mode in MODES:
            logmass = marginal + priors[mode][i]
            probability = np.exp(logmass - logsumexp(logmass))
            cumulative = np.cumsum((probability[:, None] * weights).ravel()[order])
            out[f"{mode}/mean"][i] = probability @ mean_given_rate
            out[f"{mode}/median"][i] = ordered[np.searchsorted(cumulative,.5)]
    return out, fitted
