"""Transfer six within-person marker ranks using only a new person's visible counts."""
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


NAMES = ('constant', 'ridge', 'rbf_ridge', 'extra_trees', 'random_forest',
         'xgb_regularized', 'xgb_flexible')


def _ranks(counts):
    """Return the midpoint and width of each tied block in its empirical CDF."""
    ranks, ties = np.empty(counts.shape), np.empty(counts.shape)
    for j, column in enumerate(counts.T):
        _, index, sizes = np.unique(column, return_inverse=True, return_counts=True)
        ranks[:, j] = (np.cumsum(sizes) - .5*sizes)[index] / len(column)
        ties[:, j] = sizes[index] / len(column)
    return ranks, ties


def _features(counts):
    """Compute every normalization separately within this specimen."""
    ranks, ties = _ranks(counts)
    logged = np.log1p(counts.astype(float))
    mean, std = logged.mean(0), logged.std(0)
    centered = logged - mean
    detected = counts > 0
    profile = np.r_[mean, std, detected.mean(0)]
    depth = np.median(centered, axis=1, keepdims=True)
    total = np.log1p(counts.sum(1, dtype=float, keepdims=True))
    return np.column_stack((logged, centered/std.clip(.15), ranks, ties, detected,
                            centered-depth, logged-total, depth, total, detected.mean(1),
                            np.broadcast_to(profile, (len(counts), len(profile))))).astype(np.float32)


def fit(x, y, weight, *, small=False):
    """Fit weighted multivariate regressors on historical 256-cell specimens."""
    x, y, weight = np.asarray(x), np.asarray(y), np.asarray(weight, dtype=float)
    if (x.ndim != 3 or x.shape[1:] != (256, 6) or y.shape != x.shape or not len(x)
            or any(t.dtype.kind not in 'ui' or t.min() < 0 for t in (x, y))
            or weight.shape != (len(x),) or weight.min() < 0
            or not np.isclose(weight.sum(), 1., atol=1e-7, rtol=0.)):
        raise ValueError('Require raw 256-cell panels and normalized person weights')
    keep = weight > 0
    features = np.vstack([_features(person) for person in x[keep]])
    targets = np.vstack([_ranks(person)[0] for person in y[keep]]).astype(np.float32)
    # Keep regularization on the scale of a row of average importance.
    weights = np.repeat(weight[keep] / weight[keep].mean(), x.shape[1])
    models = {'constant': DummyRegressor(strategy='constant', constant=np.full(6, .5))}
    models['constant'].fit(features, targets)
    for key in ('ridge', 'rbf_ridge'):
        steps = [('scale', StandardScaler())]
        if key == 'rbf_ridge':
            steps.append(('rbf', RBFSampler(gamma=.5/features.shape[1], random_state=42,
                                            n_components=48 if small else 256)))
        steps.append(('ridge', Ridge(alpha=64. if key == 'ridge' else 2.,
                                     solver='cholesky', copy_X=False)))
        models[key] = Pipeline(steps).fit(features, targets, scale__sample_weight=weights,
                                          ridge__sample_weight=weights)

    tree = dict(min_samples_leaf=16, max_depth=20, random_state=42, n_jobs=1)
    models['extra_trees'] = ExtraTreesRegressor(n_estimators=5 if small else 64,
                                               max_features=.6, **tree)
    models['random_forest'] = RandomForestRegressor(n_estimators=5 if small else 40,
                                                   max_samples=.7, max_features=.5, **tree)
    for key, depth, rounds, minimum, penalty in [
            ('xgb_regularized', 4, 200, 32, 8.), ('xgb_flexible', 7, 160, 12, 3.)]:
        models[key] = XGBRegressor(objective='reg:squarederror', tree_method='hist', device='cpu',
                                   n_jobs=1, random_state=42, n_estimators=5 if small else rounds,
                                   max_depth=depth, min_child_weight=minimum, reg_lambda=penalty,
                                   max_bin=128, learning_rate=.075, subsample=.85, colsample_bytree=.85)
    for name in NAMES[3:]:
        models[name].fit(features, targets, sample_weight=weights)
    return models


def predict(models, x):
    """Center each marker across the complete query specimen before clipping."""
    x = np.asarray(x)
    if (set(models) != set(NAMES) or x.ndim != 2 or x.shape[1] != 6 or not len(x)
            or x.dtype.kind not in 'ui' or x.min() < 0):
        raise ValueError('Expected the complete model set and one six-input count panel')
    features = _features(x)
    predictions = {}
    for name in NAMES:
        estimates = np.asarray(models[name].predict(features), dtype=np.float64)
        if estimates.shape != x.shape or not np.isfinite(estimates).all():
            raise ValueError(f'Invalid percentile estimates from {name}')
        predictions[name] = (estimates - estimates.mean(0) + .5).clip(0, 1)
    return predictions
