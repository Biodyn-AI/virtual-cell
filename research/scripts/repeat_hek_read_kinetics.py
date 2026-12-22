"""Estimate disappearance of conversion-positive reads above a library background."""
from itertools import product
import numpy as np


def clearance(recent, rate, scale, hours, parameters):
    """Advance the old-label fraction by h hours after subtracting the background."""
    multiplier, common_loss, background_fraction = parameters
    background = background_fraction * scale
    return background + (recent-background)*np.exp(-hours*(multiplier*rate + common_loss))


def fit_clearance(recent, rate, scale, hours, target, *, use_gene_rate=True, use_background=True):
    """Search the prespecified physical grid in order, giving each historical gene equal weight."""
    if (not len(target) or hours <= 0 or np.any(rate < 0)
            or not all(np.isfinite(v).all() for v in (recent, rate, scale, target))):
        raise ValueError("A positive horizon and finite historical controls are required")
    multipliers = (0., .25, .5, 1., 1.5, 2.) if use_gene_rate else (0.,)
    backgrounds = (0., .1, .25, .5, .75) if use_background else (0.,)
    candidates = product(multipliers, (0., .025, .05, .1, .2, .4), backgrounds)
    return min(candidates, key=lambda p: np.abs(clearance(recent, rate, scale, hours, p)-target).mean())


def select_weights(components, target):
    """Fit the three nonnegative mixture weights on historical out-of-fold predictions."""
    if (components.shape != (len(target), 3) or not len(target)
            or not np.isfinite(components).all() or not np.isfinite(target).all()):
        raise ValueError("Require three finite component forecasts for every measured row")
    weights = np.array([(i, j, 10-i-j) for i in range(11) for j in range(11-i)], dtype=float)/10
    errors = abs(components @ weights.T - target[:, None]).mean(axis=0)
    return weights[errors.argmin()]
