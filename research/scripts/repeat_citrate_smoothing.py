"""Calibrate mixtures of measured and smoothed malate profiles for citrate."""
import numpy as np

from scripts.repeat_citrate_condensation import normalized, predict_citrate
from scripts.repeat_citrate_joint import _minimum
from scripts.repeat_citrate_share import endpoints


def templates(fit, x):
    """Return conditional label profiles in the original acetyl order at each smoothing level."""
    profiles = []
    for prior in (fit, dict(fit, median_labeled_malate=0.)):
        lactate = predict_citrate(prior, x, shape_prior=2., share_prior=.75)
        double, single = endpoints(prior, x).transpose(1, 0, 2)
        profiles.extend(normalized(p[:, 1:]) for p in (lactate, double, single))
    return np.stack(profiles, axis=1)


def forecast(x, y, profiles, mass, donors, held):
    """Fit up to six precursor contributions plus a mass-weighted ridge regression."""
    n = len(donors)
    if (x.shape != (n, 17) or y.shape != (n, 6) or donors.shape != (n,)
            or profiles.ndim != 3 or profiles.shape[::2] != (n, 6)
            or not 1 <= profiles.shape[1] <= 6 or mass.shape != (n,)
            or held.shape != (n,) or held.dtype != np.bool_ or held.all() or not held.any()
            or np.intersect1d(donors[held], donors[~held]).size
            or not np.isfinite(x).all() or x.min() < 0
            or not (mass.min() > 0 and mass.max() <= 1)):
        raise ValueError('Require valid spectra and disjoint donors')
    train = ~held
    if any(p.min() < 0 or not np.allclose(p.sum(-1), 1., atol=1e-10, rtol=0.)
           for p in (y[train], profiles)):
        raise ValueError('Require normalized nonnegative profiles')

    _, index, counts = np.unique(donors[train], return_inverse=True, return_counts=True)
    weight = 1./(counts[index]*len(counts))
    z = np.sqrt(x)
    z -= weight @ z[train]
    scale = np.sqrt(weight @ (z[train]**2))
    z = np.column_stack([np.ones(n), z/np.where(scale > 1e-12, scale, 1.)])
    weight *= mass[train]
    scale_rows = np.sqrt(weight[:, None]/weight.sum())

    # Residualize observations and templates against the same penalized design.
    # Include the 17 penalty rows in the quadratic form, excluding the intercept.
    count = profiles.shape[1]
    design = np.vstack([scale_rows*z[train], np.sqrt(2.)*np.eye(18)[1:]])
    columns = np.column_stack([y[train], profiles[train].reshape(len(weight), -1)])
    target = np.vstack([scale_rows*columns, np.zeros((17, columns.shape[1]))])
    slopes = np.linalg.lstsq(design, target, rcond=None)[0]
    residual = (target - design @ slopes).reshape(-1, count+1, 6)
    gram = np.einsum('nik,njk->ij', residual, residual)
    vertices = np.vstack([np.zeros(count), np.eye(count)])
    beta = _minimum(gram[1:, 1:], gram[1:, 0], vertices)

    fitted = (z[held] @ slopes).reshape(-1, count+1, 6)
    predicted = fitted[:, 0] + np.einsum('nmk,m->nk', profiles[held]-fitted[:, 1:], beta)
    return normalized(np.maximum(predicted, 0.)), beta
