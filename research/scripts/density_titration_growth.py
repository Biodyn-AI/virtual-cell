"""Forecast MCF10A nuclear counts when growth varies with abundance and time after plating."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from hms_vehicle_growth import euler_lotka
from hms_vehicle_growth_density import project
from lfct_growth_model import araujo_cycles


@lru_cache(maxsize=1)
def london_rate():
    return 24 * euler_lotka(araujo_cycles())


def next_count(count, rate, capacity):
    """One day's exact logistic flow; the rate is in natural-log units per day."""
    decay = np.exp(-rate)
    return count / (decay - np.expm1(-rate) * count / capacity)


def fit_capacity(counts, per_interval=False, external_rate=None):
    counts = np.asarray(counts, dtype=float)
    if counts.ndim != 2 or counts.shape[1] < 2 or not np.all(np.isfinite(counts) & (counts > 0)):
        raise ValueError("A fit requires positive daily donor counts across at least two days")
    before, after = counts[:, :-1], counts[:, 1:]
    scale = float(counts.max())
    intervals = before.shape[1] if per_interval else 1
    rate_count = intervals if external_rate is None else 0

    def decode(parameters):
        rates = np.exp(parameters[1:]) if external_rate is None else np.array([external_rate])
        return scale * np.exp(parameters[0]), rates

    def residual(parameters):
        capacity, rates = decode(parameters)
        return np.log(next_count(before, rates, capacity) / after).ravel()

    # All fits include an effectively unconstrained exponential limit.
    fit = least_squares(residual, [0.5] + [np.log(.8)] * rate_count,
                        bounds=([-3.] + [-8.] * rate_count, [17.] + [2.] * rate_count),
                        ftol=1e-10, xtol=1e-10, gtol=1e-10)
    if not fit.success:
        raise RuntimeError(fit.message)
    return decode(fit.x)


def interpolate_dose(seeds, values, query, extend):
    x, y, q = np.log(seeds), np.log(values), np.log(query)
    interpolated = np.interp(q, x, y)
    if extend and (q < x[0] or q > x[-1]):
        a, b = (0, 1) if q < x[0] else (-2, -1)
        interpolated = y[a] + (q - x[a]) * (y[b] - y[a]) / (x[b] - x[a])
    return float(np.exp(interpolated))


def forecast_density(seeds, counts, held, target, budget):
    if budget not in ("future", "concurrent") or not 2 <= target < counts.shape[1]:
        raise ValueError("Provide an eligible day and measurement budget")
    seeds = np.asarray(seeds, dtype=float)
    if not np.all(np.isfinite(seeds) & (seeds > 0)) or np.any(np.diff(seeds) <= 0):
        raise ValueError("Seeding levels must be positive and in ascending order")
    # A concurrent plate can supply target-day observations from every other
    # seeding condition. For prospective forecasts the entire target plate is hidden.
    cutoff = target - 1 if budget == "future" else target
    donors = np.arange(len(seeds)) != held
    training = counts[donors, :cutoff + 1]
    previous, anchor = counts[held, target - 2:target]
    local = project(0, previous, 24, anchor, 48, london_rate()/24)
    predictions = {name: local[name] for name in ("recent_exponential", "recent_linear",
                   "persistence", "published_unconstrained", "density_limited")}
    for name, variable, fixed in (("density_shared", False, None),
                                  ("density_interval", True, None),
                                  ("density_london_rate", False, london_rate())):
        capacity, rates = fit_capacity(training, variable, fixed)
        predictions[name] = float(next_count(anchor, rates[-1], capacity))
    folds = training[:, -1] / training[:, -2]
    predictions["median_fold"] = float(anchor * np.exp(np.median(np.log(folds))))
    for suffix, extend in (("nearest_endpoint", False), ("extend_slope", True)):
        predictions["interpolated_fold_" + suffix] = anchor * interpolate_dose(
            seeds[donors], folds, seeds[held], extend)
        if budget == "concurrent":
            predictions["interpolated_count_" + suffix] = interpolate_dose(
                seeds[donors], training[:, -1], seeds[held], extend)
    return {name: float(value) for name, value in predictions.items()}


def transport(count, capacity, rates):
    for rate in rates:
        count = next_count(count, rate, capacity)
    return count


def transfer_density(reference, receiving, start):
    receiving = np.asarray(receiving, dtype=float)
    source = reference[:, start:start+4]
    anchor = source[:, 0]
    scale = np.exp(np.median(np.log(receiving / anchor)))
    observed_folds = source[:, -1] / anchor
    output = {"same_density_reference": receiving * observed_folds,
              "median_reference": receiving * np.exp(np.median(np.log(observed_folds))),
              "persistence": receiving, "london_clock": receiving * np.exp(3*london_rate())}
    for name, varying in (("density_shared", False), ("density_interval", True)):
        capacity, fitted = fit_capacity(reference, per_interval=varying)
        rates = fitted[start:start+3] if varying else np.repeat(fitted, 3)
        output[name+"_absolute"] = transport(receiving, capacity, rates)
        output[name+"_scaled"] = transport(receiving, capacity*scale, rates)
        output[name+"_fold"] = receiving * transport(anchor, capacity, rates) / anchor
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--count", required=True, type=float, help="Count at forecast origin in reference-well units")
    parser.add_argument("--day", required=True, type=int, choices=range(1, 5), help="Target day of the reference assay")
    args = parser.parse_args()
    if not np.isfinite(args.count) or args.count <= 0:
        parser.error("A positive finite count is required")
    levels = json.loads(args.reference.read_text())
    capacity, rates = fit_capacity(np.array(levels["counts"]), per_interval=True)
    print(json.dumps({"expected_nuclei": float(next_count(args.count, rates[args.day-1], capacity)),
                      "target_day": args.day, "field_scale": "Niepel 384-well count"}, indent=2))
