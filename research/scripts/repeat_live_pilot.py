"""Forward validation bank for image means and within-image division risks."""
import numpy as np
from xgboost import XGBClassifier

from scripts.repeat_live_division_predict import combine_risks, evidence_factor


NAMES = ['pilot', 'recent_rate', 'boost', 'deep_boost', 'depth9', 'deep_conditional',
         'local_deep']


def blocks(hours, end):
    """Use only completed split horizons and keep every cell in an image together."""
    if end not in (48, 72) or hours.ndim != 1 or hours.max() != end-2:
        raise ValueError('Unexpected pilot end')
    for start in range(24, end, 12):
        train = hours <= start-2
        test = np.isin(hours, np.arange(start, start+12, 2))
        if not train.any() or np.unique(hours[test]).size != 6:
            raise ValueError('Incomplete training or validation block')
        yield train, test


def bank(x, lag, query, frames):
    """Reproduce the original boosting settings on one CPU thread."""
    y = lag > 0
    early = y & (lag <= frames//2)

    def estimate(features, target, depth):
        if not len(target):
            raise ValueError('No eligible observations')
        if target.min() == target.max():
            return np.full(len(query), float(target[0]))
        model = XGBClassifier(max_depth=depth, learning_rate=.075, n_estimators=110,
                              min_child_weight=5, reg_lambda=4., subsample=.85,
                              colsample_bytree=.85, n_jobs=1, random_state=17, tree_method='hist')
        return model.fit(features, target).predict_proba(query)[:, 1].astype(float)

    prior = float(y.mean())
    rate = evidence_factor(query[:, 10], np.exp(query[:, 9]), prior)
    short = estimate(x, early, 7)
    later = estimate(x[~early], y[~early], 7)
    deep = estimate(x, y, 7)
    return np.column_stack((np.full(len(query), prior), np.minimum(.99, prior*rate),
                            estimate(x, y, 4), deep, estimate(x, y, 9),
                            combine_risks(short, later), np.clip(deep*np.sqrt(rate), 0., 1.)))
