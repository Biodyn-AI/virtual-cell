"""Forecast division at 84 hours using only the first 505 RPE frames."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from division_renewal import event_probability

ANCHORS = (144, 216, 288, 360, 432)
LANDMARK = 504
ROOT = Path(__file__).resolve().parents[1]


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_prefix(path):
    # Future columns never undergo numeric parsing and never reach the model.
    with path.open() as handle:
        rows = csv.reader(handle)
        header = next(rows)
        if header[:LANDMARK + 1] != list(map(str, range(LANDMARK + 1))):
            raise ValueError("Expected consecutive ten-minute frames from zero")
        prefix = np.array([row[:LANDMARK + 1] for row in rows], dtype=float)
    if prefix.ndim != 2 or prefix.shape[1] != LANDMARK + 1 or not np.isfinite(prefix).all():
        raise ValueError("Incomplete measured prefix")
    return prefix


def cohort(erk, events, anchor):
    past = events[:, :anchor + 1]
    if anchor < 144 or erk.shape != events.shape or anchor >= events.shape[1]:
        raise ValueError("Insufficient measured history")
    if not np.isin(past, (0, 1)).all():
        raise ValueError("Invalid prior division flags")
    ids = np.flatnonzero((past == 1).any(axis=1))
    mitoses = [np.flatnonzero(past[i] == 1) for i in ids]
    age = np.array([(anchor - series[-1]) / 6 for series in mitoses])
    age_features = np.column_stack([age, *[np.maximum(age - h, 0) for h in (12, 24, 36, 48)]])
    previous_interval = np.array([(m[-1] - m[-2]) / 6 if len(m) > 1 else 0. for m in mitoses])
    missing = np.array([len(m) < 2 for m in mitoses])
    history = np.column_stack([age_features, past[ids, anchor-143:anchor+1].sum(axis=1), previous_interval, missing])
    recent = erk[ids, anchor-35:anchor+1]
    previous = erk[ids, anchor-71:anchor-35]
    recent_mean = recent.mean(axis=1)
    rank = (rankdata(recent_mean) - .5) / len(ids)
    signal = np.column_stack([history, recent_mean, previous.mean(axis=1), recent.std(axis=1), rank])
    return ids, age, {"age": age_features, "history": history, "ERK": signal}


def history_labels(events, ids, anchor):
    if anchor not in ANCHORS or anchor + 72 > LANDMARK or events.shape[1] <= anchor + 72:
        raise ValueError("Historical prediction window is incomplete or outside the prefix")
    return np.any(events[ids, anchor + 1:anchor + 73] == 1, axis=1).astype(int)


def fit_local(history, penalty):
    values = np.concatenate([v for v, _ in history])
    truth = np.concatenate([y for _, y in history])
    # Each past landmark has equal total influence despite changing coverage.
    weights = np.concatenate([np.full(len(y), len(truth) / (len(history) * len(y))) for _, y in history])
    center = np.average(values, axis=0, weights=weights)
    scale = np.sqrt(np.average((values - center) ** 2, axis=0, weights=weights))
    scale[scale < 1e-9] = 1.
    design = np.column_stack([np.ones(len(values)), (values - center) / scale])
    def objective(beta):
        linear = design @ beta
        error = np.average(np.logaddexp(0, linear) - truth * linear, weights=weights) * weights.sum()
        gradient = design.T @ (weights * (expit(linear) - truth))
        gradient[1:] += penalty * beta[1:]
        return error + penalty * (beta[1:] @ beta[1:]) / 2, gradient
    fit = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
                   options={"maxiter": 1000, "ftol": 1e-12})
    if not fit.success or not 0 < truth.mean() < 1:
        raise ValueError("Historical logistic fit requires both classes and convergence")
    return dict(center=center.tolist(), scale=scale.tolist(), beta=fit.x.tolist())


def apply_local(values, fitted):
    return expit(fitted["beta"][0] + (values - fitted["center"]) / fitted["scale"] @ fitted["beta"][1:])


def local_predictions(history, target):
    losses = {}
    for penalty in (1, 10, 100):
        valid = []
        for i in (2, 3, 4):
            values, truth = history[i]
            p = apply_local(values, fit_local(history[:i], penalty))
            valid.append(float(np.mean((truth - p) ** 2)))
        losses[str(penalty)] = valid
    best = min((1, 10, 100), key=lambda k: (np.mean(losses[str(k)]), -k))
    fitted = fit_local(history, best)
    return {"penalty": best, "validation_brier": losses, "parameters": fitted}, apply_local(target, fitted)


def freeze(prefix, external_path, manifest):
    with np.load(prefix, allow_pickle=False) as source:
        erk, events = source["erk"], source["events"]
    if erk.shape != events.shape or erk.shape[1] != LANDMARK + 1:
        raise ValueError("The forecast accepts exactly 505 prefix frames")
    histories = {method: [] for method in ("age", "history", "ERK")}
    coverage = []
    trained_ids = set()
    for anchor in ANCHORS:
        ids, _, design = cohort(erk, events, anchor)
        trained_ids.update(map(int,ids))
        y = history_labels(events, ids, anchor)
        coverage.append({"landmark": anchor, "n": len(y), "divided": int(y.sum()), "outcome_last_frame": anchor + 72})
        for method in histories:
            histories[method].append((design[method], y))
    ids, age, design = cohort(erk, events, LANDMARK)
    predictions = {"recent_constant": np.full(len(ids), np.mean(histories["age"][-1][1]))}
    extern = json.loads(gzip.decompress(external_path.read_bytes()))
    predictions["MCF10A_renewal"] = event_probability(age, 12, extern["renewal"])
    models = {}
    for method, history in histories.items():
        models[method], predictions[method] = local_predictions(history, design[method])
    return {"landmark": LANDMARK, "first_outcome_frame": LANDMARK + 1, "last_outcome_frame": LANDMARK + 72,
            "models": models, "coverage": coverage, "raw_cells": len(events), "row_ids": ids.tolist(),
            "target_ids_previously_in_training": len(set(map(int,ids)) & trained_ids),
            "duplicate_event_history_excess_rows": len(ids) - len(np.unique(events[ids], axis=0)),
            "duplicate_recent_ERK_excess_rows": len(ids) - len(np.unique(erk[ids,-72:], axis=0)),
            "predictions": {m: p.tolist() for m,p in predictions.items()}, "prefix_sha256": fingerprint(prefix),
            "source_sha256": json.loads(manifest.read_text()), "external_model_sha256": fingerprint(external_path),
            "plan_sha256": fingerprint(ROOT/"docs/RPE_DIVISION_HISTORY_PLAN.md"), "code_sha256": fingerprint(Path(__file__))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True, dest="mode")
    a = sub.add_parser("prefix")
    a.add_argument("folder", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument("manifest", type=Path)
    a = sub.add_parser("freeze")
    for name in ("prefix", "external", "manifest", "output"):
        a.add_argument(name, type=Path)
    args = p.parse_args()
    if args.mode == "prefix":
        files = [args.folder/n for n in ("ERK.csv", "divisions.csv")]
        np.savez_compressed(args.output, erk=collect_prefix(files[0]), events=collect_prefix(files[1]))
        args.manifest.write_text(json.dumps({p.name:fingerprint(p) for p in files}, sort_keys=True))
    else:
        report = freeze(args.prefix, args.external, args.manifest)
        args.output.write_bytes(gzip.compress(json.dumps(report, sort_keys=True, allow_nan=False).encode(),mtime=0))
        print(fingerprint(args.output))


if __name__ == "__main__":
    main()
