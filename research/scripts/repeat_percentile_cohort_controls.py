"""Conventional six-marker controls with a laboratory-wide reference bank."""
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor


def _check(counts, *, reference=True):
    if (counts.ndim != 2 or counts.shape[1] != 6 or not len(counts)
            or (reference and len(counts) != 128) or counts.dtype.kind not in 'ui'
            or counts.min() < 0):
        raise ValueError('Require six nonnegative integer counts per cell and 128 reference cells')


def _midranks(counts):
    return (rankdata(counts, axis=0)-.5)/len(counts)


def features(x, query):
    """Keep the original cell order, with this person's 128 references first."""
    _check(x)
    _check(query, reference=False)
    counts = np.vstack((x, query))
    log = np.log1p(counts.astype(float))
    z = (log-log[:128].mean(0))/log[:128].std(0).clip(.15)
    return np.column_stack((z, (_midranks(counts)-.5)*np.sqrt(12), log/2))


def _center(prediction):
    return np.clip(prediction-prediction.mean(0)+.5, 0., 1.)


def _kernel(a, b):
    distance = cdist(a, b, 'sqeuclidean')
    distance /= -24.
    return np.exp(distance, out=distance)


def _inverse(train):
    """Top-left block of the inverse kernel ridge system with a free intercept."""
    # Pass a Fortran-contiguous transpose and allow both dense arrays to be reused.
    gram = _kernel(train, train).T
    gram.flat[::len(train)+1] += 1.
    inverse = solve(gram, np.eye(len(train), order='F'), assume_a='pos',
                    overwrite_a=True, overwrite_b=True)
    row_sum = inverse.sum(1)
    inverse -= np.outer(row_sum, row_sum/row_sum.sum())
    return inverse


def _kernels(train, target, tests):
    inverse = _inverse(train)
    full = inverse @ target
    pooled, others, local = [], [], []
    for i, test in enumerate(tests):
        block = slice(128*i, 128*(i+1))
        # A block Schur complement deletes this person's reference rows exactly.
        # Each fitted intercept cancels when centering that person's predictions.
        adjustment = solve(inverse[block, block], full[block], assume_a='pos')
        removed = full - inverse[:, block] @ adjustment
        removed[block] = 0.
        own = _inverse(train[block]) @ target[block]
        predictions = []
        for start in range(0, len(test), 1024):
            cross = _kernel(test[start:start+1024], train)
            predictions.append(np.column_stack((cross @ full, cross @ removed, cross[:, block] @ own)))
        a, b, c = np.split(_center(np.vstack(predictions)), 3, axis=1)
        pooled.append(a)
        others.append(b)
        local.append(c)
    return dict(cohort_kernel=pooled, cohort_kernel_others=others, cohort_kernel_local=local)


def predict(x, y, query, *, seed=270):
    """Fit on all paired rows and return one ordered query matrix per person and method."""
    if len(x) < 2 or len(x) != len(y) or len(x) != len(query):
        raise ValueError('Require matching lists of at least two people')
    for labels in y:
        _check(labels)
    blocks = [features(a, b) for a, b in zip(x, query)]
    train = np.vstack([v[:128] for v in blocks])
    target = np.vstack([_midranks(t) for t in y])
    tests = [v[128:] for v in blocks]
    visible = np.vstack(tests)
    splits = np.cumsum([len(v) for v in tests])[:-1]

    def centered_predictions(model, inputs, labels):
        raw = model.fit(inputs, labels).predict(visible).astype(float, copy=False)
        return [_center(v) for v in np.split(raw, splits)]

    # Stabilize finite bootstrap samples across participant permutations. Only
    # paired target ranks break ties in the 18 visible training features.
    order = np.lexsort(np.column_stack((train, target)).T[::-1])
    estimates = {}
    for name, cls in [('extra', ExtraTreesRegressor), ('forest', RandomForestRegressor)]:
        for leaf in (2, 8):
            forest = cls(n_estimators=256, min_samples_leaf=leaf, n_jobs=1, random_state=seed)
            estimates[f'cohort_{name}_{leaf}'] = centered_predictions(forest, train[order], target[order])
    estimates['cohort_ridge'] = centered_predictions(Ridge(alpha=16.), train, target)
    estimates.update(_kernels(train, target, tests))
    for depth in (3, 6):
        model = XGBRegressor(n_estimators=240, max_depth=depth, learning_rate=.05,
                             min_child_weight=5, reg_lambda=4., subsample=.85,
                             colsample_bytree=.85, n_jobs=1, random_state=seed, tree_method='hist')
        estimates[f'cohort_boost_{depth}'] = centered_predictions(model, train[order], target[order])
    return estimates
