"""Appearance and movement percentiles among tracked cells observed in the same image."""
import numpy as np
from scipy.stats import rankdata
from xgboost import XGBClassifier


def image_ranks(x, field):
    """Return true and cyclically shifted ranks, respecting recording and issue time."""
    if (x.ndim != 2 or x.shape[1] not in (30, 40) or not len(x)
            or field.shape != (len(x),) or not np.isfinite(x).all()):
        raise ValueError('Require a full causal tracking matrix and one field per cell')
    cols = np.r_[1, 11:x.shape[1]]
    rank = np.empty((len(x), len(cols)), dtype=np.float32)
    rolled = np.empty(len(x), dtype=int)
    # Stable sorting preserves the archive order used by the within-image control.
    order = np.lexsort((x[:, 0], field))
    boundaries = (np.diff(field[order]) != 0) | (np.diff(x[order, 0]) != 0)
    for indices in np.split(order, 1+np.flatnonzero(boundaries)):
        rank[indices] = (rankdata(x[indices][:, cols], axis=0)-.5)/len(indices)
        rolled[indices] = np.roll(indices, 1)
    return rank, rank[rolled]


def shrink(new, prior, positives):
    """Pull estimates toward the earlier predictor for sparse pilot windows."""
    if (new.shape != prior.shape or positives < 0 or not np.isfinite(positives)
            or any(not (0 <= x.min() and x.max() <= 1) for x in (new, prior))):
        raise ValueError('Require corresponding probabilities and a nonnegative pilot count')
    return prior + (positives/(positives+650))*(new-prior)


def train(x, y, query):
    """Match the depth-seven classifier used on the earlier absolute features."""
    model = XGBClassifier(max_depth=7, learning_rate=.075, n_estimators=110,
                          min_child_weight=5, reg_lambda=4., subsample=.85,
                          colsample_bytree=.85, n_jobs=1, random_state=17, tree_method='hist')
    return model.fit(x, y).predict_proba(query)[:, 1].astype(float)
