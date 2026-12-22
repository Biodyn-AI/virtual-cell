"""Estimate six unmeasured midpercentiles directly with public regression baselines."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

from scripts.repeat_percentile_score import percentile


def _inputs(x, y, query):
    if (x.shape != (128, 6) or y.shape != x.shape or query.ndim != 2 or query.shape[1] != 6
            or len(query) < 2 or any(a.dtype.kind not in 'ui' or a.min() < 0 for a in (x, y, query))):
        raise ValueError('Require 128 complete references and visible counts for each query')
    return np.log1p(x.astype(float)), percentile(y), np.log1p(query.astype(float))


def regress(x, y, query, forecast):
    """Use a separate scalar regression per marker and bypass degenerate responses."""
    train, target, visible = _inputs(x, y, query)
    pred = np.full((len(query), 6), .5)
    for j, ranks in enumerate(target.T):
        if np.ptp(ranks) > 0:
            values = np.asarray(forecast(train, ranks, visible))
            if values.shape != (len(query),) or not np.isfinite(values).all():
                raise ValueError('Invalid regression output')
            pred[:, j] = values
    return dict(tabicl_rank=pred.clip(0, 1),
                tabicl_centered=(pred-pred.mean(0)+.5).clip(0, 1))


def trees(x, y, query):
    """Fit multi-output forests with two leaf sizes on exactly the same observations."""
    train, target, visible = _inputs(x, y, query)
    predictions = {}
    for family, regressor in [('extra', ExtraTreesRegressor), ('forest', RandomForestRegressor)]:
        for size in (2, 8):
            model = regressor(n_estimators=256, min_samples_leaf=size, n_jobs=1, random_state=253)
            p = model.fit(train, target).predict(visible)
            predictions[f'{family}_rank_{size}'] = (p-p.mean(0)+.5).clip(0, 1)
    return predictions
