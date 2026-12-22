"""Transfer within-culture gradients and partially pool two measured wells per culture."""
import numpy as np


def contrast(x, y, start):
    """Update a source slope from the paired reference differences on one plate."""
    return start + np.linalg.solve(x.T @ x + 16*np.eye(x.shape[1]), x.T @ (y-x @ start))


def fit(cultures, mass):
    """Robust source regression on all unordered pairs, with equal acquisition weight."""
    if (mass.shape != (len(cultures),) or not len(cultures)
            or not np.isfinite(mass).all() or mass.min() <= 0):
        raise ValueError('Require positive mass for each culture')
    steps, responses, weights = [], [], []
    for (x, y), weight in zip(cultures, mass/mass.sum(), strict=True):
        if (len(x) < 2 or x.shape != (len(x), 8) or y.shape != (len(x),)
                or not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise ValueError('Require measured wells and eight covariates')
        i, j = np.triu_indices(len(x), 1)
        steps.append(x[i]-x[j])
        responses.append(y[i]-y[j])
        weights.append(np.full(len(i), weight/len(i)))
    raw = np.vstack(steps)
    scale = np.maximum(.5, np.median(abs(raw), axis=0))
    design = raw/scale
    target = np.concatenate(responses)
    weight = np.concatenate(weights)
    # A unit change in basal ECAR is the fallback when the source has little variation.
    initial = np.zeros(8)
    initial[0] = scale[0]
    slope = initial.copy()
    for _ in range(8):
        influence = weight / np.maximum(1., abs(target-design @ slope)/3)
        left = design.T*influence
        slope = np.linalg.solve(left @ design + .02*np.eye(8), left @ target + .02*initial)
    return scale, slope


def predict(model, cultures):
    """Use only the two measured anchors and visible query covariates on one plate."""
    scale, slope = model
    for x, y, q in cultures:
        if (x.shape != (2, 8) or y.shape != (2,) or q.ndim != 2 or q.shape[1] != 8
                or not all(np.isfinite(v).all() for v in (x, y, q))):
            raise ValueError('Each plate group requires two anchors and eight visible covariates')
    span = np.stack([(x[1]-x[0])/scale for x, _, _ in cultures])
    observed = np.array([y[1]-y[0] for _, y, _ in cultures])
    shared = contrast(span, observed, slope)

    # Estimate how much the offset in a culture can be trusted. Equal independent
    # errors have four times the variance in a difference as in a two-well mean.
    level = np.array([y.mean() - x.mean(0)/scale @ shared for x, y, _ in cultures])
    offset = np.median(level)-level
    between = np.median(abs(offset))
    noise = np.median(abs(observed-span @ shared))
    shrink = min(.5, .25*noise**2/max(between**2, 1.e-12))
    predictions = []
    for i, (x, y, q) in enumerate(cultures):
        delta = (q-x.mean(0))/scale
        separate = contrast(span[[i]], observed[[i]], slope)
        baseline = y.mean()
        plate = baseline + delta @ shared
        predictions.append(dict(source_gradient=baseline + delta @ slope,
                                single_gradient=baseline + delta @ separate,
                                pooled_gradient=plate, half_pool=plate + .5*offset[i],
                                adaptive_pool=plate + shrink*offset[i]))
    return predictions
