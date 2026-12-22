"""Fit independent baseline residuals at the eight surrounding dose positions."""
import numpy as np
from threadpoolctl import threadpool_limits


ENGINES = ('light', 'xgb', 'cat', 'ridge')
POSITIONS = (0, 1, 2, 3, 5, 6, 7, 8)


def estimator(engine, *, small=False):
    """Use the plate comparison settings, shortening only the synthetic smoke tests."""
    if engine == 'light':
        from lightgbm import LGBMRegressor
        return LGBMRegressor(objective='mae', n_estimators=4 if small else 380, learning_rate=.067,
                             n_jobs=1, random_state=42, verbosity=-1)
    if engine == 'xgb':
        from xgboost import XGBRegressor
        return XGBRegressor(objective='reg:absoluteerror', n_estimators=4 if small else 320,
                            learning_rate=.075, max_depth=7, tree_method='hist', random_state=42, n_jobs=1)
    if engine == 'cat':
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=4 if small else 450, learning_rate=.08, depth=7,
                                 loss_function='MAE', verbose=False, random_seed=42, thread_count=1,
                                 allow_writing_files=False)
    if engine == 'ridge':
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), Ridge(alpha=50.))
    raise ValueError('Unknown surface estimator')


def _surrounding(values, rows):
    values = np.asarray(values)
    if values.shape != (rows, 3, 3):
        raise ValueError('Expected one 3 by 3 response surface per feature row')
    # Select before validating or performing arithmetic. The center may be withheld.
    selected = values.reshape(rows, 9)[:, POSITIONS].astype(np.float64, copy=False)
    if not np.isfinite(selected).all():
        raise ValueError('Nonfinite surrounding dose response')
    return selected


def predict(x, y, q, baseline, query_baseline, engine, *, small=False):
    """Return surrounding responses in row-major order with the central position omitted."""
    x, q = np.asarray(x), np.asarray(q)
    if (engine not in ENGINES or x.ndim != 2 or q.ndim != 2 or not x.size or not q.size
            or x.shape[1] != q.shape[1] or not np.isfinite(x).all() or not np.isfinite(q).all()):
        raise ValueError('Expected a registered estimator and aligned finite feature matrices')
    residuals = _surrounding(y, len(x)) - _surrounding(baseline, len(x))
    forecasts = _surrounding(query_baseline, len(q))
    for column, target in enumerate(residuals.T):
        if np.all(target == target[0]):
            # A constant residual has an exact intercept fit. CatBoost rejects constant targets.
            forecasts[:, column] += target[0]
            continue
        model = estimator(engine, small=small)
        with threadpool_limits(limits=1):
            forecasts[:, column] += model.fit(x, target).predict(q)
    if not np.isfinite(forecasts).all():
        raise ValueError('Nonfinite surface prediction')
    return forecasts
