"""Test whether ATP-sensitive oxygen demand gives a more transferable capacity model."""

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from repeat_fibroblast_respiration_model import design, well_weights
from repeat_respiratory_capacity_model import capacity_physics


def contrast_forecast(frame, features, measured, train, query):
    # A nonnegative coefficient on ATP-sensitive demand permits higher inhibited
    # respiration at fixed basal rate to predict lower capacity. The original form forbids this.
    linked = features.assign(
        center=features.center - features.leak_center,
        deviation=features.deviation - features.leak_deviation,
    )
    return capacity_physics(frame, linked, measured, train, query)["two_phase"]


def historical_scores(frame):
    if set(frame.role) != {"calibration"} or frame.well_id.duplicated().any():
        raise ValueError("Only unique historical calibration wells can enter the test")
    frame = frame.reset_index(drop=True).copy()
    for key in ("donor", "plate"):
        frame[key] = frame.lab + "/" + frame[key]
    target = frame.pop("response").to_numpy(float)
    if not np.isfinite(target).all():
        raise ValueError("Unmeasured historical target")
    original, _ = design(frame)
    inhibited = frame.copy()
    for i in range(3):
        inhibited[f"basal{i}"] = frame[f"leak{i}"]
    leak, _ = design(inhibited)
    ex = pd.concat([original, leak.add_prefix("leak_")], axis=1)
    x = ex.to_numpy(float)
    results = {}
    for i, site in enumerate(("Munich", "Columbia")):
        indices = np.flatnonzero(frame.lab.eq(site))
        external = np.flatnonzero(~frame.lab.eq(site))
        schedule = []
        for days in np.array_split(sorted(set(frame.date.iloc[indices])), 4):
            held = frame.date.iloc[indices].isin(days).to_numpy()
            schedule.append((indices[~held], indices[held]))
        for experiment, folds in (
            ("transfer", [(external, indices)]),
            ("within_lab", schedule),
        ):
            forecasts = {}
            for train, query in folds:
                # The held measurements only enter scoring after this fit.
                masked = np.full(len(frame), np.nan)
                masked[train] = target[train]
                models = capacity_physics(frame, ex, masked, train, query)
                models["ATP_sensitive"] = contrast_forecast(
                    frame, ex, masked, train, query
                )
                w = well_weights(frame.iloc[train]) * len(train)
                scale = StandardScaler().fit(x[train])
                x0, x1 = scale.transform(x[train]), scale.transform(x[query])
                for name, predictor in (
                    ("ridge", Ridge(16)),
                    (
                        "extra_trees",
                        ExtraTreesRegressor(
                            n_estimators=96,
                            min_samples_leaf=8,
                            n_jobs=1,
                            random_state=3101,
                        ),
                    ),
                    (
                        "hist_gradient_boost",
                        HistGradientBoostingRegressor(
                            max_iter=100,
                            max_leaf_nodes=15,
                            min_samples_leaf=15,
                            random_state=3101,
                            early_stopping=False,
                        ),
                    ),
                ):
                    models[name] = predictor.fit(
                        x0, masked[train], sample_weight=w
                    ).predict(x1)
                ix = train[ex.basal.iloc[train].to_numpy() > 0]
                models["basal_ratio"] = ex.basal.iloc[query].to_numpy() * np.median(
                    masked[ix] / ex.basal.iloc[ix]
                )
                for name, pred in models.items():
                    forecasts.setdefault(name, np.full(len(frame), np.nan))[
                        query
                    ] = pred
            errors = pd.DataFrame(
                {
                    name: abs(pred[indices] - target[indices])
                    for name, pred in forecasts.items()
                }
            )
            if not np.isfinite(errors).all().all():
                raise ValueError("Incomplete historical prediction")
            for key in ("date", "donor", "plate"):
                errors[key] = frame[key].iloc[indices].to_numpy()
            dates = (
                errors.groupby(["date", "donor", "plate"])
                .mean()
                .groupby(["date", "donor"])
                .mean()
                .groupby("date")
                .mean()
            )
            rng = np.random.default_rng(4130 + i)
            samples = rng.multinomial(
                len(dates), np.full(len(dates), 1 / len(dates)), size=10000
            )
            diffs = dates.subtract(dates.ATP_sensitive, axis=0)
            intervals = np.quantile(
                samples @ diffs.to_numpy() / len(dates), [0.025, 0.975], axis=0
            )
            results[site + "/" + experiment] = {
                "wells": len(indices),
                "dates": len(dates),
                "mae": dates.mean().to_dict(),
                "per_date": dates.to_dict(orient="index"),
                "advantage_interval": dict(
                    zip(dates.columns, intervals.T.tolist(), strict=True)
                ),
            }
    return results
