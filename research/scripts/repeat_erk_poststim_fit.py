"""Compare post-stimulus field adaptation against equally informed ERK forecasts."""
import io
import sys

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def adaptation(x):
    first, second = x[:, 2] - x[:, 1], x[:, 3] - x[:, 2]
    # A saturating exponential keeps the sign of successive increments.
    # Avoid extrapolating through a reversal or beyond one current field IQR.
    ratio = np.divide(second, first, out=np.zeros_like(second), where=first * second > 0)
    ratio = np.clip(ratio, 0, 0.9)
    drift = second * (ratio + ratio**2 + ratio**3)
    return np.clip(drift, -x[:, 4], x[:, 4])


def weighted_median(values, weight):
    order = np.argsort(values)
    index = np.searchsorted(np.cumsum(weight[order]), weight.sum() / 2)
    return float(values[order[index]])


def persistence_weight(deviation, future_deviation, weight):
    nonzero = deviation != 0
    if not nonzero.any():
        return 1.0
    # Weighted absolute regression through the origin is a weighted median of slopes.
    rho = weighted_median(future_deviation[nonzero] / deviation[nonzero],
                          weight[nonzero] * np.abs(deviation[nonzero]))
    return float(np.clip(rho, 0, 1))


def forecast(x, y, groups, q):
    _, group, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weight = 1.0 / counts[group]
    weight *= len(weight) / weight.sum()
    current, field = q[:, 0], q[:, 3]
    change = field - q[:, 2]
    adaptation_train, adaptation_query = adaptation(x), adaptation(q)
    rho = persistence_weight(x[:, 0] - x[:, 3], y - x[:, 3] - adaptation_train, weight)
    uncoupled = persistence_weight(x[:, 0] - x[:, 3], y - x[:, 3], weight)
    bank = {
        "field_adaptation": field + adaptation_query + rho * (current - field),
        "no_temporal_adaptation": field + uncoupled * (current - field),
        "full_cell_persistence_with_adaptation": current + adaptation_query,
        "persistence": current, "field_median": field,
        "half_shrink": (current + field) / 2,
        "revert_half": (current + q[:, 1]) / 2, "revert_full": q[:, 1],
        "last_field_trend": current + 3 * change,
        "bounded_last_trend": current + np.clip(3 * change, -q[:, 4], q[:, 4]),
        "donor_median_change": current + weighted_median(y - x[:, 0], weight),
    }
    def expanded(a):
        return np.column_stack((a, a[:, 0]-a[:, 3], a[:, 2]-a[:, 1], a[:, 3]-a[:, 2], adaptation(a)))
    features, receiving = expanded(x), expanded(q)
    scale = StandardScaler().fit(features, sample_weight=weight)
    residual = y - x[:, 0]
    for alpha in (0.01, 1, 10):
        reg = Ridge(alpha=alpha).fit(scale.transform(features), residual, sample_weight=weight)
        bank[f"ridge_{alpha}"] = current + reg.predict(scale.transform(receiving))
    for name, model in (
        ("extra_trees", ExtraTreesRegressor(n_estimators=64, min_samples_leaf=8, random_state=640090, n_jobs=1)),
        ("random_forest", RandomForestRegressor(n_estimators=64, min_samples_leaf=8, random_state=640090, n_jobs=1)),
        ("boost", HistGradientBoostingRegressor(max_iter=64, max_depth=2, early_stopping=False, random_state=640090)),
    ):
        model.fit(features, residual, sample_weight=weight)
        bank[name] = current + model.predict(receiving)
    bank["ensemble_median"] = np.median([bank[n] for n in ("ridge_1", "extra_trees", "random_forest")], axis=0)
    return bank, np.array([rho, uncoupled])


if __name__ == "__main__":
    with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as records:
        x, y, groups = records["x"], records["y"], records["groups"]
        if "query_x" in records:
            bank, coefficients = forecast(x, y, groups, records["query_x"])
            labels = records["ids"]
            names = sorted(bank)
            values = np.column_stack([bank[n] for n in names])
        else:
            coefficients = []
            labels = groups
            values = None
            for withheld in np.unique(groups):
                valid = groups == withheld
                bank, rho = forecast(x[~valid], y[~valid], groups[~valid], x[valid])
                names = sorted(bank)
                if values is None:
                    values = np.empty((len(x), len(names)))
                values[valid] = np.column_stack([bank[n] for n in names])
                coefficients.append(rho)
        out = io.BytesIO()
        np.savez_compressed(out, labels=labels, values=values, names=names, rho=coefficients)
        sys.stdout.buffer.write(out.getvalue())
