"""Fit zero-reference regressors to fractional top-tenth membership."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from scripts.repeat_percentile_baselines import _features
from scripts.repeat_percentile_decile import membership


NAMES = ("screen_ridge", "screen_xgb", "screen_logit", "screen_light")


def fit(x, y, weight, *, small=False):
    """Keep tie handling and feature normalization within each 256-cell block."""
    x, y, weight = np.asarray(x), np.asarray(y), np.asarray(weight, dtype=float)
    if (x.ndim != 3 or x.shape[1:] != (256, 6) or y.shape != x.shape or not len(x)
            or any(t.dtype.kind not in "ui" or t.min() < 0 for t in (x, y))
            or weight.shape != (len(x),) or weight.min() <= 0
            or not np.isclose(weight.sum(), 1., atol=1e-7, rtol=0.)):
        raise ValueError("Expected paired 256-cell count blocks and positive normalized weights")
    from lightgbm import LGBMRegressor

    features = np.vstack([_features(block) for block in x])
    target = membership(y.transpose(0, 2, 1)).transpose(0, 2, 1).reshape(-1, 6)
    # Keep regularization on the same per-cell scale as the percentile baselines.
    weights = np.repeat(weight / weight.mean(), 256)
    ridge = Pipeline([("scale", StandardScaler()),
                      ("ridge", Ridge(alpha=64., solver="cholesky", copy_X=False))])
    models = {"screen_ridge": ridge.fit(features, target, scale__sample_weight=weights,
                                         ridge__sample_weight=weights)}
    settings = dict(n_estimators=5 if small else 160, max_depth=6, n_jobs=1, random_state=247)
    for key, objective in [("screen_xgb", "reg:squarederror"), ("screen_logit", "reg:logistic")]:
        estimator = XGBRegressor(objective=objective, base_score=.1, tree_method="hist",
                                 device="cpu", **settings)
        models[key] = estimator.fit(features, target, sample_weight=weights)
    light = LGBMRegressor(objective="regression", verbosity=-1, **settings)
    models["screen_light"] = MultiOutputRegressor(light, n_jobs=1).fit(
        features, target, sample_weight=weights)
    return models


def predict(models, x):
    """Return membership scores in query order, without recentering."""
    x = np.asarray(x)
    if (set(models) != set(NAMES) or x.ndim != 2 or x.shape[1] != 6 or not len(x)
            or x.dtype.kind not in "ui" or x.min() < 0):
        raise ValueError("Expected all four models and one six-input count panel")
    features = _features(x)
    forecasts = {}
    for name in NAMES:
        scores = np.asarray(models[name].predict(features), dtype=np.float64)
        if scores.shape != x.shape or not np.isfinite(scores).all():
            raise ValueError(f"Invalid membership estimates from {name}")
        forecasts[name] = scores.clip(0., 1.)
    return forecasts
