"""Combine historical within-culture gradients with a reference-based slope estimate."""
import numpy as np


SCALE = np.array([3., 5., 12., .75])


def design(x):
    """Basal ECAR, oxygen decrease, basal oxygen and change between basal ECAR readings."""
    if x.ndim != 2 or x.shape[1] != 8 or not np.isfinite(x).all():
        raise ValueError('Require eight well measurements and coordinates from study 251')
    return np.column_stack((x[:, 0], x[:, 1]-x[:, 2], x[:, 1], x[:, 3]))


def fit(cultures, mass):
    """Fit the compact slope using within-culture differences in historical wells."""
    if (mass.shape != (len(cultures),) or not len(cultures)
            or not np.isfinite(mass).all() or mass.min() <= 0):
        raise ValueError('Require positive mass for each culture')
    steps, responses, weights = [], [], []
    for (x, y), weight in zip(cultures, mass/mass.sum(), strict=True):
        if len(x) < 2 or y.shape != (len(x),) or not np.isfinite(y).all():
            raise ValueError('Require two or more historical outcomes per group')
        z = design(x)
        i, j = np.triu_indices(len(x), 1)
        steps.append((z[i]-z[j])/SCALE)
        responses.append(y[i]-y[j])
        weights.append(np.full(len(i), weight/len(i)))
    d = np.vstack(steps)
    target = np.concatenate(responses)
    weight = np.concatenate(weights)
    prior = np.array([3., 0., 0., 0.])
    slope = prior.copy()
    for _ in range(10):
        left = d.T*(weight/np.maximum(1., abs(target-d @ slope)/2))
        slope = np.linalg.solve(left @ d + .02*np.eye(4), left @ target + .02*prior)
    return slope/SCALE


def predict(source, cultures):
    """Two measured wells set the intercept and update a single within-culture slope."""
    predictions = []
    for x, y, query in cultures:
        if x.shape != (2, 8) or y.shape != (2,) or not np.isfinite(y).all():
            raise ValueError('Require exactly two measured reference wells')
        a, b = design(x)
        center = (a+b)/2
        span = b-a
        delta = design(query)-center
        level = y.mean()
        rate = np.clip((level-center[0])/(abs(center[1])+30), 0., .3)
        reference = np.array([1., rate, 0., 1.])
        local = span[:2]/SCALE[:2]
        projection = (delta[:, :2]/SCALE[:2]) @ local

        def estimate(slope, penalty):
            # Average the observed oxygen decrease with half the basal oxygen rate.
            beta = slope.copy()
            beta[2] += beta[1]/4
            beta[1] /= 2
            leverage = (projection/(penalty+local @ local)).clip(-.75, .75)
            return level + delta @ beta + leverage*(y[1]-y[0]-span @ beta)

        mixed = (source+reference)/2
        predictions.append(dict(compact_source=estimate(source, 8),
                                compact_reference=estimate(reference, 8),
                                compact_global=estimate(mixed, np.inf),
                                compact_16=estimate(mixed, 16),
                                compact_32=estimate(mixed, 32),
                                compact=estimate(mixed, 8)))
    return predictions
