"""Adapt historical and local forecasts using 16 paired cells and a visible query panel."""
import numpy as np
from scipy.optimize import minimize

from scripts.repeat_adaptive_panel import combine, objective
from scripts.repeat_surface_score import WIDTHS

EXPERTS = ('shape', 'reliability', 'starting_short', 'anchored', 'auxiliary',
           'spectrum_direct', 'ridge_cdf_100', 'forest_shared_2', 'stable_relative', 'contextual')
COLUMNS = {'fixed16': 1, 'marker16': 7, 'sparsity16': 8, 'adaptive16': 24}


def features(x, y, query, cdf):
    if (x.shape != (16, 7) or y.shape != (16, 6) or query.shape != (len(query), 7)
            or cdf.shape != (len(EXPERTS), len(query), 6, len(WIDTHS))):
        raise ValueError('Incorrect panel or expert forecast shape')
    if any(v.dtype.kind not in 'ui' or v.min() < 0 for v in (x, y, query)):
        raise ValueError('Require integer counts')
    if not (cdf.min() >= 0 and cdf.max() <= 1 and np.diff(cdf).min() >= -1.e-5):
        raise ValueError('Invalid expert probabilities')

    # Estimate assay sparsity from all visible counts, including the unlabeled queries.
    visible = np.vstack((x, query))
    ref, paired, obs = (np.log1p(v.astype(float)) for v in (x, y, query))
    relative = np.abs(obs - ref.mean(0)) / np.maximum(.25, ref.std(0))
    location = (1 - cdf) @ WIDTHS
    spread = (cdf * (1 - cdf)) @ WIDTHS
    # Compare local ridge and forest estimates with the two calibrated historical models.
    local = location[6:8].mean(0)
    prior = location[:2].mean(0)
    diff = prior - local
    cols = [
        1., *np.eye(6), ((visible == 0).mean() - .2) * 4,
        ((visible == 0).mean(0).max() - .5) * 2, (y == 0).mean(0) - .5,
        paired.std(0) - .75, obs.mean(1, keepdims=True) - ref.mean(),
        relative.max(1, keepdims=True) - 2, relative[:, 2:4].max(1, keepdims=True) - 1,
        diff, np.abs(diff), prior - paired.mean(0), spread[0] - spread[7],
        spread[0] - .4, spread[7] - .4, ((cdf[0] - cdf[7]) ** 2) @ WIDTHS,
        location.std(0), location[4] - location[3], np.abs(location[6] - location[7])
    ]
    return np.clip(np.stack(np.broadcast_arrays(*cols), axis=-1), -3, 3)


def fit(z, gram, weight, variant):
    """Minimize the exact integrated squared CDF loss with the family 217 penalty."""
    width, count = COLUMNS[variant], len(EXPERTS)
    if (z.shape != (len(z), COLUMNS['adaptive16']) or gram.shape != (len(z), count, count)
            or weight.shape != (len(z),) or weight.min() <= 0 or not np.isclose(weight.sum(), 1)):
        raise ValueError('Invalid training array or row weights')
    design = np.ascontiguousarray(z[:, :width])
    if variant != 'adaptive16':
        # Aggregate identical rows exactly before repeatedly evaluating the loss.
        design, index = np.unique(design, axis=0, return_inverse=True)
        mass = np.bincount(index, weights=weight)
        grouped = np.zeros((len(mass), count, count))
        np.add.at(grouped, index, weight[:, None, None] * gram)
        gram, weight = grouped / mass[:, None, None], mass
    opt = minimize(objective, np.zeros(width * count), args=(design, gram, weight),
                   method='L-BFGS-B', jac=True, options={'ftol': 1e-10, 'gtol': 1e-7, 'maxiter': 250})
    if not opt.success:
        raise ArithmeticError(opt.message)
    return opt.x.reshape(width, count).tolist()


def predict(x, y, query, bank, fit_record):
    fits = fit_record['fits']
    if fit_record['experts'] != list(EXPERTS) or set(fits) != set(COLUMNS):
        raise ValueError('Wrong trained models')
    cdf = np.stack([bank[key] for key in EXPERTS])
    z = features(x, y, query, cdf)
    output = {}
    for key, width in COLUMNS.items():
        coef = np.asarray(fits[key])
        if coef.shape != (width, len(EXPERTS)) or not np.isfinite(coef).all():
            raise ValueError('Incorrect fitted coefficients')
        output[key] = combine(z, cdf, coef)
    return output
