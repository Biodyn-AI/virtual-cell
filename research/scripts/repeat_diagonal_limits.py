"""Learn the upper plateau distribution and account for censoring of reported viability."""
import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc
from scripts.repeat_diagonal_response import templates, cdf4, SCALE, PRIOR, _summarize


def limits(x):
    """Infer likely reporting bounds from all visible readings in the screen."""
    if x.ndim != 2 or x.shape[1] != 4 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Require a finite four-column screen')
    return bool(x.min() == 0.), bool(x.max() == 100. and 100*np.count_nonzero(x == 100.) >= x.size)


def likelihood(row, curves, scale, bounds):
    lower, upper = bounds
    mass = np.ones(len(curves))
    for value, j in zip(row, (0,1,3,4), strict=True):
        z = (value-curves[:, j])/scale
        if lower and value == 0:
            mass *= cdf4(z)
        elif upper and value == 100:
            mass *= cdf4(-z)
        else:
            mass *= .375/scale * (1+z*z/4)**-2.5
    return mass


def bank(power, wide):
    old = templates(power)
    if not wide:
        return old
    coordinate = qmc.Sobol(8, scramble=True, seed=357).random_base2(power)[:, 0]
    top = (100 + 10*ndtri(coordinate)).clip(65., 145.)
    # Both plateaus scale linearly for a fixed low-to-high fraction.
    expanded = old*(top/old[2,:,0])[None,:,None]
    return expanded[:, np.argsort(coordinate)]


def _fit(evidence, prior, strength):
    proportions = prior.copy()
    for _ in range(12):
        posterior = evidence * proportions
        votes = posterior / posterior.sum(axis=1, keepdims=True)
        proportions = (votes.sum(0)+strength*prior)/(len(evidence)+strength)
    return proportions


def forecast(x, previous, power=13):
    lower, upper = limits(x)
    if previous.shape != (len(x),) or not np.isfinite(previous).all():
        raise ValueError('Require matched original predictions')
    def clip(v):
        return np.clip(v, 0. if lower else -np.inf, 100. if upper else np.inf)
    out = {'clip_only': clip(previous)}
    learned = {}
    for wide, apply_limits, settings in [
            (False, True, [('limits_only', 1, 24)]),
            (True, False, [('wide_only', 4, 24)]),
            (True, True, [('unstratified', 1, 24), ('strong_prior', 4, 96), ('diagonal_limits', 4, 24)])]:
        curves = np.repeat(bank(power, wide), len(SCALE), axis=0).reshape(-1, 5)
        scale = np.repeat(np.tile(SCALE, 3), 2**power)
        bounds = (lower, upper) if apply_limits else (False, False)
        evidence = np.stack([likelihood(row, curves, scale, bounds).reshape(48, -1).mean(1)
                             for row in x])
        for name, n, strength in settings:
            prior = np.repeat(PRIOR/n, n)
            grouped = evidence.reshape(len(x), len(prior), -1).mean(2)
            learned[name] = _fit(grouped, prior, strength)
            out[name] = np.empty(len(x))
        for i, row in enumerate(x):
            raw = likelihood(row, curves, scale, bounds)
            for name, n, strength in settings:
                mass = raw*np.repeat(learned[name], len(curves)//(12*n))
                median = _summarize(mass, curves[:, 2], scale)[1]
                out[name][i] = clip(median) if apply_limits else median
    return out, learned
