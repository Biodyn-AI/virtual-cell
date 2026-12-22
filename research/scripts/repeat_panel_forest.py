"""Pool distribution corrections using out-of-participant reference predictions."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from scripts.repeat_panel_odds import weights
from scripts.repeat_panel_pooled_pit import _leaf_cdf, interpolate, probability_coordinates
from scripts.repeat_surface_fusion import project
from scripts.repeat_surface_score import GRID, WIDTHS

METHODS = ('forest_fine', 'forest_medium', 'forest_coarse', 'forest_separate', 'forest_residual',
           'forest_empirical', 'forest_average', 'forest_common', 'forest_independent',
           'forest_penalized', 'forest_no_empirical', 'forest_no_pit', 'panel_forest')


def components(residual):
    """The Euclidean projection in scaled coordinates preserves the scoring norm."""
    scaled = residual.transpose(1, 0, 2)*np.sqrt(WIDTHS)
    _, vectors = np.linalg.eigh(scaled.transpose(0, 2, 1) @ scaled)
    return vectors[:, :, -8:]


def fit(x, p, y, *, trees=128):
    """Learn all partitions and projection directions on the supplied participants."""
    def forest(target, leaf):
        reg = ExtraTreesRegressor(n_estimators=trees, min_samples_leaf=leaf,
                                  max_features=.5, random_state=361, n_jobs=1)
        return reg.fit(x, target.reshape(len(x), -1))

    curves = probability_coordinates(p, y)[:, :, 1:-1]
    joint = [forest(curves, leaf) for leaf in (12, 32, 96)]
    separate = [forest(curves[:, j], 24) for j in range(7)]
    observed = y[:, :, None] <= GRID[:-1]
    residual = observed-p
    basis = components(residual)
    coordinates = np.einsum('ijk,jkl->ijl', residual*np.sqrt(WIDTHS), basis)
    residual_forest = forest(coordinates, 24)
    direct = forest(np.log1p(y.astype(float)), 12)
    leaves = [_leaf_cdf(tree, x, observed) for tree in direct.estimators_]
    return joint, separate, basis, residual_forest, direct, leaves


def predict(bank, q, initial):
    """The six reference forecasts are all bona fide cumulative distributions."""
    joint, separate, basis, residual_forest, direct, leaves = bank
    maps = [reg.predict(q).reshape(len(q), 7, 15) for reg in joint]
    maps.append(np.stack([reg.predict(q) for reg in separate], axis=1))
    curves = np.zeros((len(q), 7, 17))
    curves[:, :, -1] = 1.
    forecasts = []
    for interior in maps:
        curves[:, :, 1:-1] = interior
        forecasts.append(interpolate(initial, curves))
    coordinates = residual_forest.predict(q).reshape(len(q), 7, 8)
    correction = np.einsum('ijl,jkl->ijk', coordinates, basis)/np.sqrt(WIDTHS)
    forecasts.append(project(initial+correction))
    empirical = np.zeros_like(initial, dtype=float)
    for tree, (ids, cdf) in zip(direct.estimators_, leaves, strict=True):
        empirical += cdf[np.searchsorted(ids, tree.apply(q))]
    forecasts.append(empirical/len(leaves))
    return np.stack(forecasts)


def validate(x, p, y, *, trees=128):
    """Estimate the loss of each linear combination excluding whole participants."""
    n = len(x)
    if (n < 512 or n % 128 or x.shape != (n, 74) or p.shape != (n, 7, len(WIDTHS))
            or y.shape != (n, 7) or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1
            or np.any(np.diff(p, axis=-1) < 0)):
        raise ValueError('Require complete reference participants and cumulative estimates')
    p = p.astype(float)
    grams = np.zeros((7, 6, 6))
    rhs = np.zeros((7, 6))
    error = np.zeros(7)
    for fold in range(4):
        held = np.arange(n)//128 % 4 == fold
        bank = fit(x[~held], p[~held], y[~held], trees=trees)
        change = predict(bank, x[held], p[held])-p[held]
        residual = (y[held, :, None] <= GRID[:-1])-p[held]
        for j in range(7):
            flat = change[:, :, j].reshape(6, -1)
            weighted = (change[:, :, j]*WIDTHS).reshape(6, -1)
            grams[j] += weighted @ flat.T
            rhs[j] += weighted @ residual[:, j].ravel()
        error += (residual**2 @ WIDTHS).sum(axis=0)
        del bank, change
    return grams/n, rhs/n, error/n


def coefficients(grams, rhs, error):
    """Pool loss statistics before fitting the constrained weights per marker."""
    scale = np.maximum(error, 1e-6)
    grams = grams/scale[:, None, None]
    rhs = rhs/scale[:, None]
    out = np.zeros((len(METHODS), 7, 6))
    out[:6] = np.eye(6)[:, None, :]
    out[6, :, :4] = .25
    settings = [(1., .02, slice(None)), (0., .02, slice(None)), (.25, .20, slice(None)),
                (.25, .02, slice(5)), (.25, .02, slice(4, 6)), (.25, .02, slice(None))]
    for i, (pool, penalty, active) in enumerate(settings, 7):
        gram = (1-pool)*grams + pool*grams.mean(axis=0)
        direction = (1-pool)*rhs + pool*rhs.mean(axis=0)
        for j in range(7):
            out[i, j, active] = weights(gram[j, active, active], direction[j, active], penalty)
    return out


def apply(bank, mix, q, baseline):
    p = baseline.astype(float)
    delta = predict(bank, q, p)-p
    estimates = p + np.einsum('mjk,kijl->mijl', mix, delta)
    if (not np.isfinite(estimates).all() or np.diff(estimates, axis=-1).min() < -1e-12
            or estimates.min() < -1e-12 or estimates.max() > 1+1e-12):
        raise ArithmeticError('Invalid mixture of distributions')
    np.clip(estimates, 0., 1., out=estimates)
    np.maximum.accumulate(estimates, axis=-1, out=estimates)
    return dict(zip(METHODS, estimates, strict=True))
