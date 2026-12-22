"""Test whether variation in respiring material explains held well capacity."""

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from repeat_fibroblast_respiration_model import design, well_weights

NOMINEE = "mechanistic_loading"


def loading_features(frame):
    keys = [frame[c] for c in ("date", "plate", "donor", "culture")]

    def center(values):
        return (
            pd.Series(values, index=frame.index)
            .groupby(keys)
            .transform("median")
            .to_numpy()
        )

    phases = {}
    for phase in ("basal", "leak"):
        rates = frame[[f"{phase}{i}" for i in range(3)]].to_numpy(float)
        level = np.median(rates, axis=1)
        reference = center(level)
        # A second difference cancels a linear trend. Independent noise with
        # variance v contributes 6v to the variance of this difference.
        curvature = rates[:, 0] - 2 * rates[:, 1] + rates[:, 2]
        variance = center(curvature**2 / 6) + (0.01 * reference) ** 2
        phases[phase] = (
            level,
            reference,
            np.maximum(variance, 1e-12),
            center(rates[:, 2] - rates[:, 0]),
        )
    basal, basal_center, _, _ = phases["basal"]
    _, inhibited_center, _, inhibited_change = phases["leak"]
    numerator = sum(level * ref / var for level, ref, var, _ in phases.values())
    denominator = sum(ref**2 / var for _, ref, var, _ in phases.values())
    # A culture with no measured baseline has no identifiable relative load.
    joint = np.divide(
        numerator, denominator, out=np.ones_like(basal), where=denominator > 0
    )
    basal_load = np.divide(
        basal, basal_center, out=np.ones_like(basal), where=basal_center != 0
    )
    return pd.DataFrame(
        {
            "culture_basal": basal_center,
            "culture_sensitive": basal_center - inhibited_center,
            "culture_settling": inhibited_change,
            "joint_load": joint,
            "basal_load": basal_load,
        },
        index=frame.index,
    )


def robust_forecast(train_x, train_y, original_weights, query_x):
    weights = original_weights.copy()
    for _ in range(6):
        root = np.sqrt(weights)
        coefficients = np.linalg.lstsq(
            train_x * root[:, None], train_y * root, rcond=None
        )[0]
        residual = train_y - train_x @ coefficients
        scale = max(1e-8, 1.4826 * np.median(np.abs(residual - np.median(residual))))
        weights = original_weights * np.minimum(
            1, 1.345 * scale / np.maximum(np.abs(residual), 1e-12)
        )
    return np.asarray(query_x) @ coefficients


def paired_scores(date_errors, seed):
    if not np.isfinite(date_errors.to_numpy()).all():
        raise ValueError("A registered comparison has a nonfinite date")
    rivals = date_errors.drop(columns=NOMINEE)
    differences = rivals.subtract(date_errors[NOMINEE], axis=0)
    n = len(date_errors)
    draw = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=10000)
    sample = draw @ differences.to_numpy() / n
    bounds = np.quantile(sample, [0.025, 0.975], axis=0)
    return {
        "mae": date_errors.mean().to_dict(),
        "per_date": date_errors.to_dict(orient="index"),
        "advantage_95": dict(zip(rivals.columns, bounds.T.tolist(), strict=True)),
        "strongest_gain_95": np.quantile(sample.min(axis=1), [0.025, 0.975]).tolist(),
        "strongest": str(rivals.mean().idxmin()),
        "advances": bool(differences.mean().min() > 0),
    }


def evaluate(frame, previous):
    if set(frame.role) != {"calibration"} or frame.well_id.duplicated().any():
        raise ValueError("Only unique calibration wells may enter development")
    f = frame.reset_index(drop=True).copy()
    target = f.pop("response").to_numpy(float)
    if not np.isfinite(target).all():
        raise ValueError("Every calibration outcome must be measured")
    for col in ("donor", "plate"):
        f[col] = f.lab + "/" + f[col]
    feature = loading_features(f)
    group = feature[
        ["culture_basal", "culture_sensitive", "culture_settling"]
    ].to_numpy()
    joint = group * feature.joint_load.to_numpy()[:, None]
    matrices = {
        NOMINEE: joint,
        "unit_loading": group,
        "basal_loading": group * feature.basal_load.to_numpy()[:, None],
        "without_settling": joint[:, :2],
        "loading_with_intercept": np.c_[np.ones(len(f)), joint],
    }
    basal, _ = design(f)
    inhibited, _ = design(f.assign(**{f"basal{i}": f[f"leak{i}"] for i in range(3)}))
    enriched = np.column_stack([basal, inhibited, feature, joint])
    panels = {}
    for i, site in enumerate(("Munich", "Columbia")):
        inside = np.flatnonzero(f.lab.eq(site))
        outside = np.flatnonzero(~f.lab.eq(site))
        within = []
        for days in np.array_split(sorted(set(f.date.iloc[inside])), 4):
            held = f.date.iloc[inside].isin(days).to_numpy()
            within.append((inside[~held], inside[held]))
        for schedule, folds in (
            ("transfer", [(outside, inside)]),
            ("within_lab", within),
        ):
            blocks = []
            for train, query in folds:
                if set(f.date.iloc[train]) & set(f.date.iloc[query]):
                    raise ValueError("Date overlap")
                weights = well_weights(f.iloc[train]) * len(train)
                forecasts = {
                    k: robust_forecast(x[train], target[train], weights, x[query])
                    for k, x in matrices.items()
                }
                standardized = StandardScaler().fit(enriched[train])
                x0, x1 = standardized.transform(
                    enriched[train]
                ), standardized.transform(enriched[query])
                for name, predictor in (
                    ("loading_ridge", Ridge(16)),
                    (
                        "loading_extra_trees",
                        ExtraTreesRegressor(
                            n_estimators=96,
                            min_samples_leaf=8,
                            n_jobs=1,
                            random_state=3101,
                        ),
                    ),
                ):
                    forecasts[name] = predictor.fit(
                        x0, target[train], sample_weight=weights
                    ).predict(x1)
                errors = pd.DataFrame(
                    {k: np.abs(v - target[query]) for k, v in forecasts.items()}
                )
                for col in ("date", "donor", "plate"):
                    errors[col] = f[col].iloc[query].to_numpy()
                blocks.append(errors)
            per_date = (
                pd.concat(blocks)
                .groupby(["date", "donor", "plate"])
                .mean()
                .groupby(["date", "donor"])
                .mean()
                .groupby("date")
                .mean()
            )
            label = site + "/" + schedule
            archived = previous["experiments"][label]
            old = pd.DataFrame.from_dict(archived["per_date"], orient="index")
            if set(old.index) != set(per_date.index) or archived["wells"] != len(
                inside
            ):
                raise ValueError("Physical coverage differs from archived competitors")
            panels[label] = {
                "wells": len(inside),
                "dates": len(per_date),
                **paired_scores(
                    old.join(per_date, how="inner", validate="one_to_one"), 4421 + i
                ),
            }
    return panels
