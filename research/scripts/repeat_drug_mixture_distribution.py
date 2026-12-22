"""Evaluate and invert the full conditional Hill mixture at each curve's central concentration."""

import numpy as np
from scipy.special import ndtr, ndtri


def cdf_at(observation, weights, centers, variance):
    """Return one probability per curve, retaining all shape and noise hypotheses."""
    return np.sum(weights * ndtr((observation[:, None] - centers) / np.sqrt(variance)), axis=1)


def quantiles_at(probabilities, weights, centers, variance):
    """Invert requested mixture probabilities with a bracketed Newton iteration.

    Each component quantile bounds one side of the mixture quantile. The
    bisection fallback handles low-density gaps between plausible curve shapes.
    """
    probabilities = np.asarray(probabilities, float)
    if (probabilities.ndim != 2 or probabilities.shape[0] != len(weights)
            or not np.isfinite(probabilities).all() or np.any((probabilities <= 0) | (probabilities >= 1))):
        raise ValueError("Expected finite probabilities strictly between zero and one per curve")
    sd = np.sqrt(variance)
    means = (weights * centers).sum(axis=1)
    total_sd = np.sqrt((weights * (variance + (centers - means[:, None])**2)).sum(axis=1))
    output = np.empty_like(probabilities)
    for i, levels in enumerate(probabilities.T):
        z = ndtri(levels)
        component = centers + sd * z[:, None]
        lower, upper = component.min(1), component.max(1)
        value = np.clip(means + total_sd*z, lower, upper)
        for iteration in range(70):
            standardized = (value[:, None] - centers) / sd
            difference = (weights * ndtr(standardized)).sum(1) - levels
            done = (abs(difference) < 1e-13) | (upper - lower < 1e-12)
            if done.all():
                break
            lower = np.where(difference < 0, value, lower)
            upper = np.where(difference > 0, value, upper)
            density = (weights * np.exp(-.5 * standardized**2) / sd).sum(1) / np.sqrt(2*np.pi)
            trial = value - difference / np.maximum(density, 1e-300)
            in_bounds = np.isfinite(trial) & (trial > lower) & (trial < upper)
            # A Newton step can oscillate between two modes and only shrink
            # the bracket by roundoff. Bisection guarantees resolution there.
            step = np.where(in_bounds, trial, (lower + upper)/2) if iteration < 12 else (lower + upper)/2
            value = np.where(done, value, step)
        else:
            raise ArithmeticError("A central-dose mixture quantile did not converge")
        output[:, i] = value
    return output
