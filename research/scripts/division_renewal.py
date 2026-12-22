"""Estimate time to the next observed cell division from age since birth."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from kinase_division import auc


def event_probability(ages, horizon, parameters):
    scale, shape, cycling = parameters
    a = np.asarray(ages, dtype=float)
    if min(scale, shape, horizon) <= 0 or not 0 < cycling <= 1 or np.any(a < 0):
        raise ValueError("Invalid time or renewal parameters")
    t = (a / scale) ** shape
    increment = ((a + horizon) / scale) ** shape - t
    # Conditional probability of still being in the cycling component.
    active = np.ones_like(a) if cycling == 1 else expit(np.log(cycling / (1 - cycling)) - t)
    return active * -np.expm1(-increment)


def fit_intervals(t, observed, with_resting):
    t = np.asarray(t)
    event = np.asarray(observed, dtype=bool)

    def loss(theta):
        scale, shape = np.exp(theta[:2])
        pi = expit(theta[2]) if with_resting else 1.
        log_time = np.log(t / scale)
        power = np.exp(shape * log_time)
        log_density = np.log(pi) + np.log(shape / scale) + (shape - 1) * log_time - power
        log_survival = np.logaddexp(np.log1p(-pi), np.log(pi) - power) if with_resting else -power
        return -np.sum(np.where(event, log_density, log_survival))

    start = [np.log(24), np.log(3)] + ([1.] if with_resting else [])
    bounds = [(np.log(1), np.log(240)), (np.log(.2), np.log(20))] + ([(-9., 9.)] if with_resting else [])
    result = minimize(loss, start, method="L-BFGS-B", bounds=bounds)
    if not result.success:
        raise RuntimeError(result.message)
    return [*np.exp(result.x[:2]).tolist(), float(expit(result.x[2])) if with_resting else 1.]


def km_table(t, observed):
    t, observed = np.asarray(t), np.asarray(observed, dtype=bool)
    times = np.unique(t[observed])
    survival = np.cumprod([1 - np.sum((t == a) & observed) / np.sum(t >= a) for a in times])
    return {"times": times.tolist(), "survival": survival.tolist()}


def km_risk(ages, horizon, table):
    ages = np.asarray(ages)
    survival = np.r_[1., table["survival"]]
    current = survival[np.searchsorted(table["times"], ages, side="right")]
    future = survival[np.searchsorted(table["times"], ages + horizon, side="right")]
    # The empirical curve has no information beyond its final drop.
    return np.divide(current - future, current, out=np.zeros_like(current), where=current > 0)


def daughter_records(path):
    families = defaultdict(dict)
    with path.open() as handle:
        for r in csv.DictReader(handle):
            family = families[(r["well"], r["field"], r["lineage"])]
            tid, parent, minute = int(r["TID"]), int(r["motherID"]), float(r["tmin"])
            if tid not in family:
                family[tid] = [parent, minute, minute]
            obs = family[tid]
            if parent != obs[0]:
                raise ValueError("Track has multiple mothers")
            obs[1], obs[2] = min(obs[1], minute), max(obs[2], minute)
    records = []
    for family_id, family in families.items():
        children = defaultdict(list)
        for mother, birth, end in family.values():
            if mother:
                children[mother].append(birth)
        for tid, (mother, birth, end) in family.items():
            if not mother:
                continue  # The founder's birth time precedes the recording.
            daughters = children[tid]
            if len(daughters) not in (0, 2) or (daughters and min(daughters) != max(daughters)):
                continue
            when = daughters[0] if daughters else end
            if when <= birth:
                continue
            records.append({"id": f"{path.stem}/{'/'.join(family_id)}/{tid}", "birth": birth / 60.,
                            "end": when / 60., "event": bool(daughters)})
    return records


def rpe_samples(events, horizon):
    t = events.shape[1] - 295 + 72
    history = events[:, :t + 1] == 1
    eligible = np.flatnonzero(history.any(axis=1))
    ages = np.argmax(history[eligible, ::-1], axis=1) / 6.
    future = (events[eligible, t + 1:t + 1 + int(horizon * 6)] == 1).any(axis=1)
    return ages, future.astype(int), eligible


def assess(age, y, identifiers, horizon, fitted):
    count = int(sum(y))
    if count == 0 or count == len(y):
        raise ValueError("No informative outcomes at landmark")
    due = 24 - age
    predictions = {"renewal": event_probability(age, horizon, fitted["renewal"]),
                   "weibull": event_probability(age, horizon, fitted["weibull"]),
                   "KM": km_risk(age, horizon, fitted["KM"]),
                   "constant": np.repeat(km_risk([0], horizon, fitted["KM"])[0], len(y)),
                   "clock_24h": ((due > 0) & (due <= horizon)).astype(float)}
    scores = {}
    for name, pred in predictions.items():
        rank = -np.abs(due - horizon / 2) if name == "clock_24h" else pred
        scores[name] = {"auc": auc(y, rank), "brier": float(np.mean((pred - y) ** 2))}
    return {"cells": len(y), "divisions": count, "scores": scores, "identifiers": list(map(str, identifiers)),
            "age_hours": age.tolist(), "labels": y.tolist(), "scores_per_cell": {k: v.tolist() for k, v in predictions.items()}}


def freeze(folder):
    paths = sorted(p for arm in ("PBS", "OSM", "EGF") for p in folder.glob(arm + "_*.csv"))
    if len(paths) != 11:
        raise ValueError("Expected 11 donor files")
    donors = [r for p in paths for r in daughter_records(p)]
    t = [r["end"] - r["birth"] for r in donors]
    e = [r["event"] for r in donors]
    return {"renewal": fit_intervals(t, e, True), "weibull": fit_intervals(t, e, False), "KM": km_table(t, e),
            "intervals": len(t), "observed_divisions": sum(e), "donors": donors,
            "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}


def score(folder, frozen_path, expected, rpe):
    raw = frozen_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Changed MCF10A donor fit")
    fitted = json.loads(gzip.decompress(raw))
    selected = sorted(folder.glob("HGF_*.csv"))
    if len(selected) != 5:
        raise ValueError("Expected five HGF fields")
    rows = [r for p in selected for r in daughter_records(p)]
    events = np.genfromtxt(rpe, delimiter=",", skip_header=1)
    reports = {}
    for horizon in (12, 24):
        risk = [r for r in rows if r["birth"] <= 24 < r["end"]]
        covered = [r for r in risk if r["event"] or r["end"] >= 24 + horizon]
        age = np.array([24. - r["birth"] for r in covered])
        y = np.array([int(r["event"] and r["end"] <= 24 + horizon) for r in covered])
        hgf = assess(age, y, [r["id"] for r in covered], horizon, fitted)
        rpe_age, rpe_y, ids = rpe_samples(events, horizon)
        reports[str(horizon)] = {"HGF": hgf, "HGF_censored_before_outcome": len(risk) - len(covered),
                                 "RPE": assess(rpe_age, rpe_y, ids, horizon, fitted),
                                 "RPE_total": len(events)}
    return {"outcomes": reports, "frozen_sha256": expected,
            "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [*selected, rpe]}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "score", "predict"))
    p.add_argument("--folder", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--frozen", type=Path)
    p.add_argument("--expected")
    p.add_argument("--rpe", type=Path)
    p.add_argument("--age-hours", type=float)
    p.add_argument("--horizon-hours", type=float)
    args = p.parse_args()
    if args.mode == "predict":
        if args.frozen is None or args.age_hours is None or args.horizon_hours is None:
            p.error("Prediction requires frozen weights, age and horizon")
        model = json.loads(gzip.decompress(args.frozen.read_bytes()))
        print(float(event_probability([args.age_hours], args.horizon_hours, model["renewal"])[0]))
    else:
        if not args.folder or not args.output or (args.mode == "score" and not (args.frozen and args.expected and args.rpe)):
            p.error("Missing required training or scoring inputs")
        report = freeze(args.folder) if args.mode == "freeze" else score(args.folder, args.frozen, args.expected, args.rpe)
        args.output.write_bytes(gzip.compress(json.dumps(report, sort_keys=True, allow_nan=False).encode(), mtime=0))
        print(hashlib.sha256(args.output.read_bytes()).hexdigest())
