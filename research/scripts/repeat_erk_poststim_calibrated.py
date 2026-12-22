"""Fit raw and field-standardized, equal-input forecasts for cross-assay transfer."""
import io
import sys

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import QuantileRegressor
from sklearn.preprocessing import StandardScaler

from repeat_erk_poststim_fit import adaptation, forecast, weighted_median


def centered_features(x):
    z = x.copy()
    # Non-varying query fields are restored to persistence after inference.
    scale = np.where(x[:, 4] > 0, x[:, 4], 1)
    z[:, :4] = (x[:, :4] - x[:, 3, None]) / scale[:, None]
    z[:, 4] = 1.0
    return z


def fit_offset_and_persistence(deviation, future, weight):
    def intercept(slope):
        return weighted_median(future-slope*deviation, weight)
    def loss(slope):
        return np.average(np.abs(future - (intercept(slope)+slope*deviation)), weights=weight)
    interior = minimize_scalar(loss, method="bounded", bounds=(0, 1), options={"xatol": 1e-10})
    if not interior.success:
        raise ValueError("Bounded absolute regression failed")
    slope = min([0., float(interior.x), 1.], key=loss)
    return slope, intercept(slope)


def all_methods(x, y, groups, q):
    raw, _ = forecast(x, y, groups, q)
    valid = x[:, 4] > 0
    z, forecasts_z = centered_features(x[valid]), centered_features(q)
    native_target = (y[valid] - x[valid, 3]) / x[valid, 4]
    scaled, _ = forecast(z, native_target, groups[valid], forecasts_z)
    _, group, counts = np.unique(groups[valid], return_inverse=True, return_counts=True)
    weight = 1.0 / counts[group]
    weight *= len(weight) / weight.sum()
    for use_drift, name in ((True, "calibrated_field_adaptation"), (False, "calibrated_no_temporal_adaptation")):
        drift = adaptation(z) if use_drift else 0
        query_drift = adaptation(forecasts_z) if use_drift else 0
        slope, offset = fit_offset_and_persistence(z[:, 0], native_target-drift, weight)
        scaled[name] = offset + slope * forecasts_z[:, 0] + query_drift
    def generic_features(a):
        return np.column_stack((a, a[:, 2]-a[:, 1], a[:, 3]-a[:, 2], adaptation(a)))
    features = generic_features(z)
    scaler = StandardScaler().fit(features, sample_weight=weight)
    generic = QuantileRegressor(alpha=0.01, solver="highs").fit(
        scaler.transform(features), native_target - z[:, 0], sample_weight=weight)
    scaled["generic_median_regression"] = forecasts_z[:, 0] + generic.predict(scaler.transform(generic_features(forecasts_z)))
    bank = {"raw/"+k: v for k,v in raw.items()}
    for name, value in scaled.items():
        bank["standardized/"+name] = np.where(q[:, 4]>0, q[:, 3] + q[:, 4]*value, q[:, 0])
    return bank


if __name__ == "__main__":
    with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as records:
        x, y, groups = records["x"], records["y"], records["groups"]
        if "query_x" in records:
            bank = all_methods(x, y, groups, records["query_x"])
            labels = records["ids"]
            names = sorted(bank)
            values = np.column_stack([bank[n] for n in names])
        else:
            labels = groups
            values = None
            for withheld in np.unique(groups):
                valid = groups == withheld
                bank = all_methods(x[~valid], y[~valid], groups[~valid], x[valid])
                names = sorted(bank)
                if values is None:
                    values = np.empty((len(x), len(names)))
                values[valid] = np.column_stack([bank[n] for n in names])
        out = io.BytesIO()
        np.savez_compressed(out, labels=labels, values=values, names=names)
        sys.stdout.buffer.write(out.getvalue())
