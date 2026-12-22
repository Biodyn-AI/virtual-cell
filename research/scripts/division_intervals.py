"""Predict calibrated time-to-mitosis intervals from the observed FUCCI history."""

import argparse
import io
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial import cKDTree

from fucci_division_forecast import AGES, FRAMES_PER_HOUR, fingerprint, past_features
from lineage_clock import load, save

ROLES = {"fit": ("0503", "0603", "0608", "0610"), "calibration": ("0607", "0609", "0611"), "audit": ("0403",)}
SPEEDS = (0.75, 1.0, 1.3, 1.7, 2.2)
PRIORS = (0.08, 0.60, 0.16, 0.10, 0.06)
QUANTILES = (0.05, 0.1, 0.5, 0.9, 0.95)
ALPHAS = (0.1, 0.2)
ARCHIVES = {"control": "leger-test.zip", "drugged": "leger-test-drugged.zip", "donor": "leger-train.zip"}


def prefix(name):
    return Path(name).name.split(".")[0]


def donor_role(name):
    for role, groups in ROLES.items():
        if prefix(name) in groups:
            return role
    raise ValueError(f"Unknown donor prefix in {name}")


def traces(path):
    with ZipFile(path) as z:
        return {
            name: np.load(io.BytesIO(z.read(name)), allow_pickle=False)[:, :, 0]
            for name in sorted(z.namelist())
        }


def warped(trace, age, speed):
    # A simulated long cycle reads the donor at an earlier physiological age.
    # Interpolation may use at most the bracketing donor frame; the observed
    # receiving history is always evaluated at speed 1 without interpolation.
    if speed == 1.0:
        return past_features(trace, age)
    clock = np.arange(FRAMES_PER_HOUR * age + 1) / speed
    if clock[-1] > trace.shape[1] - 1:
        raise ValueError("Donor no longer at risk")
    series = np.array([np.interp(clock, np.arange(len(ch)), ch) for ch in trace])
    return past_features(series, age)


def extract(tracks, age, speed=1.0, outcomes=True):
    names, x, times = [], [], []
    for name, trace in tracks.items():
        frames = trace.shape[1] - 1
        if speed * frames <= FRAMES_PER_HOUR * age:
            continue
        names.append(name)
        x.append(warped(trace, age, speed))
        if outcomes:
            times.append(speed * frames / FRAMES_PER_HOUR - age)
    return names, np.array(x), np.array(times)


def weighted_quantiles(values, weights, quantiles):
    order = np.argsort(values, axis=1)
    sorted_y = np.take_along_axis(values, order, axis=1)
    cumulative = np.cumsum(np.take_along_axis(weights, order, axis=1), axis=1)
    idx = np.column_stack([(cumulative >= q * cumulative[:, -1:]).argmax(axis=1) for q in quantiles])
    return np.take_along_axis(sorted_y, idx, axis=1)


def neighbors(x, y, target, scale, k=49):
    ds, ix = cKDTree(x / scale).query(target / scale, k=min(k, len(x)))
    return ds, y[ix]


def boosted(x, y, target, weights=None):
    from sklearn.ensemble import HistGradientBoostingRegressor

    predictions = []
    for q in QUANTILES:
        fit = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            max_iter=100,
            max_leaf_nodes=15,
            early_stopping=False,
            random_state=87,
        )
        predictions.append(fit.fit(x, y, sample_weight=weights).predict(target))
    # Quantile regressors are fit separately. Rearranging them gives ordered bounds.
    return np.sort(np.maximum(0, np.column_stack(predictions)), axis=1)


def engines(libraries, target):
    x, y = libraries[1.0]
    scale = x.std(axis=0)
    scale[scale < 1.0e-7] = 1.0
    natural_quantiles = np.tile(np.quantile(y, QUANTILES), (len(target), 1))
    _, yy = neighbors(x, y, target, scale)
    outputs = {
        "age": natural_quantiles,
        "nearest": np.quantile(yy, QUANTILES, axis=1).T,
        "boost": boosted(x, y, target),
    }
    # The benchmark's symmetric comparator is centered on the same average of
    # physiologic turning-point nearest neighbors and a boosted conditional median.
    _, yy6 = neighbors(x[:, :6], y, target[:, :6], scale[:6])
    hybrid = 0.5 * (np.median(yy6, axis=1) + outputs["boost"][:, 2])
    outputs["hybrid_symmetric"] = np.tile(hybrid[:, None], (1, len(QUANTILES)))
    distances, remaining, priors = [], [], []
    all_x, all_y, boost_weight = [], [], []
    for speed, prior in zip(SPEEDS, PRIORS):
        xx, yy = libraries[speed]
        ds, ys = neighbors(xx, yy, target, scale)
        distances.append(ds)
        remaining.append(ys)
        priors.append(np.full_like(ds, prior))
        all_x.append(xx)
        all_y.append(yy)
        # Normalize the total library mass for each speed despite risk set size.
        boost_weight.append(np.full(len(yy), prior * len(y) / len(yy)))
    ds = np.column_stack(distances)
    # Use the distance to the 49th nearest donor across speed hypotheses to set
    # bandwidth separately for each recipient. Subtract the min for stable weights.
    band = np.maximum(np.partition(ds, 48, axis=1)[:, 48:49], 1.0e-6)
    logw = -0.5 * (ds / band) ** 2
    weights = np.exp(logw - logw.max(axis=1, keepdims=True)) * np.column_stack(priors)
    outputs["warped"] = weighted_quantiles(np.column_stack(remaining), weights, QUANTILES)
    outputs["augmented_boost"] = boosted(
        np.vstack(all_x), np.concatenate(all_y), target, np.concatenate(boost_weight)
    )
    return outputs


def calibration_delta(y, lower, upper, alpha):
    scores = np.sort(np.maximum(lower - y, y - upper))
    rank = int(np.ceil((1 - alpha) * (len(scores) + 1))) - 1
    if rank >= len(scores):
        raise ValueError("Calibration set too small for requested coverage")
    return float(scores[rank])


def adjust_bounds(lo, mid, hi, delta):
    return np.column_stack([np.maximum(0, np.minimum(mid, lo - delta)), mid, np.maximum(mid, hi + delta)])


def predict_age(fit, cal, target, age):
    libs = {speed: extract(fit, age, speed)[1:] for speed in SPEEDS}
    names, cx, cy = extract(cal, age)
    test_names, tx, _ = extract(target, age, outcomes=False)
    combined = engines(libs, np.vstack([cx, tx]))
    n = len(cy)
    test = {}
    corrections = {}
    cells = np.array([prefix(nm) for nm in names])
    for engine, matrix in combined.items():
        qa, qb = matrix[:n], matrix[n:]
        for alpha, pair in zip(ALPHAS, ((0, 4), (1, 3))):
            a, b = pair
            lo, hi, mid = qb[:, a], qb[:, b], qb[:, 2]
            pooled = calibration_delta(cy, qa[:, a], qa[:, b], alpha)
            each = {
                g: calibration_delta(cy[cells == g], qa[cells == g, a], qa[cells == g, b], alpha)
                for g in sorted(set(cells))
            }
            for mode, delta in (("raw", 0.0), ("pooled", pooled), ("worst_prefix", max(each.values()))):
                if engine == "hybrid_symmetric" and mode == "raw":
                    continue
                key = f"{engine}.{mode}.{int(round(100*(1-alpha)))}"
                test[key] = adjust_bounds(lo, mid, hi, delta).tolist()
            corrections[f"{engine}/{alpha}"] = {"pooled": pooled, "group": each}
    return {
        "ids": test_names,
        "intervals": test,
        "fit_at_risk": len(libs[1.0][1]),
        "calibration_at_risk": n,
        "calibration_corrections": corrections,
    }


def freeze(raw):
    files = {k: raw / v for k, v in ARCHIVES.items()}
    donor = traces(files["donor"])
    groups = {k: {n: t for n, t in donor.items() if donor_role(n) == k} for k in ROLES}
    target = dict(groups["audit"])
    target.update(traces(files["control"]))
    target.update(traces(files["drugged"]))
    values = {str(age): predict_age(groups["fit"], groups["calibration"], target, age) for age in AGES}
    return {
        "groups": ROLES,
        "file_sha256": {p.name: fingerprint(p) for p in files.values()},
        "landmarks": values,
    }


def interval_metrics(y, lower, upper, median, alpha):
    low, high = np.maximum(lower - y, 0.0), np.maximum(y - upper, 0.0)
    width = upper - lower
    return {
        "visits": len(y),
        "coverage": float(np.mean((low == 0) & (high == 0))),
        "lower_misses": int(sum(low > 0)),
        "upper_misses": int(sum(high > 0)),
        "mean_width_h": float(width.mean()),
        "mean_score_h": float(np.mean(width + 2 / alpha * (low + high))),
        "median_mae_h": float(np.mean(abs(median - y))),
    }


def score(raw, frozen):
    truth = {}
    for group, filename in ARCHIVES.items():
        path = raw / filename
        if fingerprint(path) != frozen["file_sha256"][filename]:
            raise ValueError("Receiving source changed")
        for name, tr in traces(path).items():
            if group != "donor" or donor_role(name) == "audit":
                truth[name] = (
                    name,
                    "audit" if group == "donor" else group,
                    (tr.shape[1] - 1) / FRAMES_PER_HOUR,
                )
    names, cohorts, ages, total, rows = [], [], [], [], defaultdict(list)
    for a, m in frozen["landmarks"].items():
        for n in m["ids"]:
            _, co, duration = truth[n]
            if duration <= int(a):
                raise ValueError("Invalid risk set")
            names.append(n)
            cohorts.append(co)
            ages.append(int(a))
            total.append(duration)
        for method, vals in m["intervals"].items():
            rows[method].extend(vals)
    names, cohorts, ages, total = map(np.array, (names, cohorts, ages, total))
    y = total - ages
    reports = {}
    boots = {}
    for group in sorted(set(cohorts)):
        grp = cohorts == group
        masks = {
            "all": grp,
            "long": grp & (total > 24),
            **{f"age_{a}": grp & (ages == a) for a in AGES},
            **{
                f"prefix_{p}": grp & np.array([prefix(n) == p for n in names])
                for p in set(prefix(n) for n in names[grp])
            },
        }
        reports[group] = {}
        for section, idx in masks.items():
            if not idx.any():
                continue
            loss = {}
            for method, values in rows.items():
                lo, mid, hi = np.asarray(values)[idx].T
                alpha = 1.0 - int(method.rsplit(".", 1)[1]) / 100
                loss[method] = interval_metrics(y[idx], lo, hi, mid, alpha)
            reports[group][section] = {"cells": len(set(names[idx])), "methods": loss}
        primary = "warped.pooled.90"
        fits = reports[group]["all"]["methods"]
        best = min(
            (k for k in fits if k != primary and k.endswith(".90")), key=lambda k: fits[k]["mean_score_h"]
        )
        fixed = "boost.pooled.90"
        cells, idx, count = np.unique(names[grp], return_inverse=True, return_counts=True)
        scores = {}
        for key in (primary, best, fixed):
            lo, _, hi = np.asarray(rows[key])[grp].T
            scores[key] = hi - lo + 20 * (np.maximum(0, lo - y[grp]) + np.maximum(0, y[grp] - hi))
        rng = np.random.default_rng(488)
        samples = rng.integers(len(cells), size=(2000, len(cells)))
        boots[group] = {}
        for comparator in (best, fixed):
            diff = np.bincount(idx, weights=scores[comparator] - scores[primary])
            boot = diff[samples].sum(axis=1) / count[samples].sum(axis=1)
            boots[group][comparator] = {
                "gain_h": float(diff.sum() / sum(count)),
                "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
            }
    return {"groups": reports, "paired_cell_score_gain_primary": boots}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "score"))
    p.add_argument("raw", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--frozen", type=Path)
    p.add_argument("--sha")
    a = p.parse_args()
    if a.mode == "freeze":
        result = freeze(a.raw)
    else:
        if fingerprint(a.frozen) != a.sha:
            p.error("Changed sealed intervals")
        result = {"frozen_sha256": a.sha, **score(a.raw, load(a.frozen))}
    save(a.output, result)
    print(fingerprint(a.output))
