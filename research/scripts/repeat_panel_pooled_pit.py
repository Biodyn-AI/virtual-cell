"""Estimate a probability calibration curve from a laboratory's reference cells."""
import numpy as np
import torch

from scripts.repeat_population import local_errors
from scripts.repeat_surface_predict import inputs
from scripts.repeat_surface_score import GRID, WIDTHS


@torch.inference_mode()
def forecasts(nets, sample):
    """Match the two study 211 predictors and omit 16 reference cells at a time."""
    reference, query = inputs(sample)
    errors = local_errors(nets, reference)
    observed = sample['y'][..., None] <= GRID[:-1]
    held = observed - errors
    full = torch.stack([net(reference, query) for net in nets]).mean(0)[0].numpy()
    return held, full


def probability_coordinates(cdf, observed):
    """Integrate out the uniform randomization within the observed count bin."""
    if (cdf.shape != (*observed.shape, len(WIDTHS)) or cdf.min() < 0 or cdf.max() > 1
            or not np.isfinite(cdf).all() or np.any(np.diff(cdf, axis=-1) < 0)):
        raise ValueError('Require a monotone forecast per observed count')
    idx = np.searchsorted(GRID[:-1], observed, side='left')[..., None]
    padded = np.pad(cdf, [(0, 0), (0, 0), (1, 1)], constant_values=(0., 1.))
    lo = np.take_along_axis(padded, idx, axis=-1)
    hi = np.take_along_axis(padded, idx+1, axis=-1)
    u = np.linspace(0, 1, 17)
    out = (u >= hi).astype(float)
    np.divide(u-lo, hi-lo, where=hi > lo, out=out)
    out[..., 0], out[..., -1] = 0., 1.
    return out.clip(0., 1.)


METHODS = ('pit_raw', 'pit_visible', 'pit_small', 'pit_large', 'pit_lab', 'pit_local',
           'extra_full', 'extra_visible', 'rf_full', 'rf_visible', 'pooled_knn32', 'pooled_knn128',
           'pooled_pit')


def features(x, query, held, full):
    """Use only the 20 visible counts to estimate within-person measurement scales."""
    measured = np.log1p(np.vstack((x, query)).astype(float))
    delta = measured - measured.mean(0)
    scale = measured.std(0).clip(.30)
    relative = delta - np.median(delta, axis=1, keepdims=True)
    cdf = np.concatenate((held, full), axis=0)
    design = np.column_stack((measured, delta / scale, relative / scale,
                              (1-cdf) @ WIDTHS, (cdf*(1-cdf)) @ WIDTHS))
    return design[:len(x)], design[len(x):]


def interpolate(p, curves):
    """Evaluate cell- and marker-specific piecewise linear maps of probabilities."""
    scaled = 16*p
    left = np.minimum(scaled.astype(int), 15)
    y0 = np.take_along_axis(curves, left, axis=-1)
    y1 = np.take_along_axis(curves, left+1, axis=-1)
    return y0 + (scaled-left)*(y1-y0)


def _leaf_cdf(tree, x, thresholds):
    """Average training labels within each terminal node of the fitted partition."""
    leaves = tree.apply(x)
    order = np.argsort(leaves)
    ids, starts, sizes = np.unique(leaves[order], return_index=True, return_counts=True)
    sums = np.add.reduceat(thresholds[order], starts, axis=0, dtype=np.int64)
    return ids, sums/sizes[:, None, None]


def train(x, y, curves, *, trees=96):
    """Learn a calibration map and pooled alternatives from one laboratory."""
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
    from sklearn.neighbors import NearestNeighbors

    if x.shape != (len(y), 74) or y.shape[1:] != (7,) or curves.shape != (len(y), 7, 17):
        raise ValueError('Require matched reference measurements and calibration curves')
    config = dict(n_estimators=trees, random_state=353, max_features=.5, n_jobs=1)
    calibrators = {}
    targets = curves[:, :, 1:-1].reshape(len(y), -1)
    for name, leaf, width in [('pit_raw', 64, 74), ('pit_visible', 64, 60),
                              ('pit_small', 24, 74), ('pit_large', 160, 74)]:
        reg = ExtraTreesRegressor(min_samples_leaf=leaf, **config)
        calibrators[name] = reg.fit(x[:, :width], targets)
    direct = {}
    thresholds = y[..., None] <= GRID[:-1]
    for name, estimator in [('extra', ExtraTreesRegressor), ('rf', RandomForestRegressor)]:
        for mode, design in [('full', x), ('visible', x[:, :60])]:
            forest = estimator(min_samples_leaf=16, **config).fit(design, np.log1p(y.astype(float)))
            leaves = [_leaf_cdf(t, design, thresholds) for t in forest.estimators_]
            direct[name+'_'+mode] = forest, leaves
    scale = x.std(0).clip(1e-8)
    neighbors = NearestNeighbors(n_neighbors=128, algorithm='brute', n_jobs=1).fit(x/scale)
    return dict(calibrators=calibrators, direct=direct, neighbors=neighbors, scale=scale,
                thresholds=thresholds, fraction=len(x)/(len(x)+12000.), lab=curves.mean(0))


def apply(bank, q, baseline, local):
    """Emit the complete pooled bank for one person's visible query cells."""
    initial = np.asarray(baseline, dtype=float)
    fraction = bank['fraction']
    def shrink(adjusted):
        return ((1.-fraction)*initial + fraction*adjusted).clip(0, 1)
    out = {}
    for name, estimator in bank['calibrators'].items():
        curves = np.zeros((len(q), 7, 17))
        curves[:, :, 1:-1] = estimator.predict(q[:, :estimator.n_features_in_]).reshape(len(q), 7, 15)
        curves[:, :, -1] = 1.
        adjusted = interpolate(initial, curves)
        out[name] = adjusted if name == 'pit_raw' else shrink(adjusted)
    for name, curves in [('pit_lab', bank['lab']), ('pit_local', local)]:
        out[name] = shrink(interpolate(initial, curves[None]))
    for name, (forest, tables) in bank['direct'].items():
        estimates = np.zeros_like(initial)
        for t, (ids, values) in zip(forest.estimators_, tables, strict=True):
            leaves = t.apply(q[:, :forest.n_features_in_])
            estimates += values[np.searchsorted(ids, leaves)]
        out[name] = estimates / len(tables)
    idx = bank['neighbors'].kneighbors(q/bank['scale'], return_distance=False)
    for k in (32, 128):
        out['pooled_knn'+str(k)] = bank['thresholds'][idx[:, :k]].mean(1)
    out['pooled_pit'] = shrink(out['pit_raw'])
    if tuple(out) != METHODS:
        raise ValueError('Calibration bank out of order')
    return out
