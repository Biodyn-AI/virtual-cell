"""Learn to trust a local predictor when it agrees with cross-fitted reference errors."""
import numpy as np
from scipy.spatial.distance import cdist

from scripts import repeat_adaptive_panel as adaptive
from scripts.repeat_adaptive_fit import balance
from scripts.repeat_sparse_calibration import crossfit
from scripts.repeat_sparse_evaluate import arrays
from scripts.repeat_surface_score import GRID, WIDTHS

ARMS = ('fixed', 'common', 'sparsity', 'adaptive', 'evidence', 'risk')


def diagnostics(x, query, forecast, errors, bank):
    """Eight summaries per query and marker using paired cells as the only labels."""
    n = len(query)
    if (x.shape != (128, 7) or query.shape != (n, 7) or forecast.shape != (128, 6, 64)
            or errors.shape != forecast.shape or bank.shape != (5, n, 6, 64)):
        raise ValueError('Require 128 paired cells and five aligned forecasts')
    # The reference predictions each use the 112 cells in the other seven folds.
    truth = forecast + errors
    marginal = ((truth - truth.mean(0))**2 @ WIDTHS).mean(0)
    loss = (errors**2 @ WIDTHS).mean(0)
    skill = (marginal - loss) / (marginal + .03)
    centered = forecast - forecast.mean(0)
    energy = (centered**2 @ WIDTHS).mean(0)
    slope = ((centered * errors) @ WIDTHS).mean(0) / (energy + .02)

    # Estimate a smooth local error in probability units. Center it within each
    # participant to avoid interpreting a specimen-wide offset as cell identity.
    logged = np.log1p(x.astype(float))
    scale = logged.std(0).clip(.3)
    train = (logged - logged.mean(0)) / scale
    test = (np.log1p(query.astype(float)) - logged.mean(0)) / scale
    kernel = np.exp(-cdist(train, train, 'sqeuclidean') / 10)
    coefficients = np.linalg.solve(kernel + 2 * np.eye(len(x)),
                                   (errors - errors.mean(0)).reshape(len(x), -1))
    correction = (np.exp(-cdist(test, train, 'sqeuclidean') / 10) @ coefficients).reshape(n, 6, 64)
    size = correction**2 @ WIDTHS
    features = [4 * skill, 2 * slope, 6 * skill.mean(), 3 * slope.mean(), 8 * np.sqrt(size)]
    # Does moving toward each of Kumo, TabDPT and the forest correct the
    # projected error of the historical model for this cell and target?
    for local in bank[2:]:
        move = np.subtract(local, bank[0], dtype=float)
        features.append(2 * ((correction * move) @ WIDTHS) / np.sqrt((size + .005) * (move**2 @ WIDTHS + .005)))
    return np.stack(np.broadcast_arrays(*features), axis=-1).clip(-3, 3)


def inputs(sample, experts, students):
    ref, _ = arrays(sample)
    forecast, errors = crossfit(students, ref)
    bank = np.stack([experts[key] for key in adaptive.EXPERTS])
    x, query = sample['x'], sample['query']
    old = adaptive.features(x, sample['y'], query, bank)
    added = diagnostics(x, query, forecast, errors, bank)
    return np.concatenate([old, added], axis=-1), bank


def columns(arm, z):
    if arm not in ARMS or z.shape[-1] != 29:
        raise ValueError('Changed feature ordering or unknown predictor')
    if arm == 'evidence':
        return list(range(7)) + list(range(21, 29))
    sizes = dict(fixed=1, common=7, sparsity=8, adaptive=21, risk=29)
    return list(range(sizes[arm]))


def train(z, gram, sites, omit=None):
    """Use one quarter of the mass per study, or one third when omitting one."""
    weights = balance(sites, sites, None if omit is None else (omit, None))
    use = weights > 0
    count = z.shape[1] * z.shape[2]
    design = z[use].reshape(-1, z.shape[-1])
    errors = gram[use].reshape(-1, 5, 5)
    mass = np.repeat(weights[use] / count, count)
    return {arm: adaptive.fit(design[:, columns(arm, z)], errors, mass,
                              arm if arm in adaptive.COLUMNS else 'adaptive') for arm in ARMS}


def predict(sample, experts, students, fit):
    z, bank = inputs(sample, experts, students)
    return {arm: adaptive.combine(z[..., columns(arm, z)], bank, fit[arm]) for arm in ARMS}
