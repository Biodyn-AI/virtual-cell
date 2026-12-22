"""Transfer a monotone ERK division observer between epithelial-cell reporter assays."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from random import Random

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from benchmark_kinase_division import compare_scores, sha
from kinase_division import auc, f1, mean_pad, prepare, recordings


def windows(x, relative):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all() or x.shape[1] < 6:
        raise ValueError("Expected finite cell-by-time ERK measurements")
    if relative:
        if len(x) < 2:
            raise ValueError("Percentiles require a reference population")
        x = (rankdata(x, axis=0) - .5) / len(x)
    return np.column_stack([b.mean(axis=1) for b in np.array_split(x, 6, axis=1)])


def train_positive(x, y):
    x = np.asarray(x)
    center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1.e-8)
    z = (x - center) / scale
    def objective(theta):
        logit = theta[0] + z @ theta[1:]
        residual = expit(logit) - y
        return (np.sum(np.logaddexp(0, logit) - y * logit) + theta[1:] @ theta[1:] / 2,
                np.r_[residual.sum(), residual @ z + theta[1:]])
    fit = minimize(objective, np.zeros(z.shape[1] + 1), method="L-BFGS-B", jac=True,
                   bounds=[(None, None)] + [(0, None)] * z.shape[1])
    if not fit.success:
        raise RuntimeError(fit.message)
    return dict(center=center.tolist(), scale=scale.tolist(), weights=fit.x[1:].tolist(), intercept=float(fit.x[0]))


def apply_positive(x, model):
    return expit((np.asarray(x) - model["center"]) / model["scale"] @ model["weights"] + model["intercept"])


def inputs(x, groups, median_slice):
    values = {}
    for relative, name in ((True, "rank"), (False, "absolute")):
        result = np.empty((len(x), 6))
        for g in np.unique(groups):
            keep = groups == g
            result[keep] = windows(x[keep], relative)
        values[name] = result
    values["uniform_rank"] = values["rank"].mean(axis=1, keepdims=True)
    values["mean_ERK"] = x.mean(axis=1, keepdims=True)
    values["median_ERK"] = np.median(x[:, median_slice], axis=1, keepdims=True)
    return values


def mcf_input(x, y, groups, task, lengths=None):
    values, keep, lengths = prepare(x, y, task, lengths)
    signal = values[:, 0]
    return inputs(signal, groups[keep], slice(39, 166)), y[keep], lengths, signal


def freeze(folder):
    x, y, groups, _ = recordings(folder, "high_dose", "train")
    outcome = {}
    for task in ("published", "12h"):
        all_features, truth, lengths, signal = mcf_input(x, y, groups, task)
        score_groups = {m: [] for m in all_features}
        observed = []
        for group in np.unique(groups):
            a = groups != group
            train, tr_y, lens, _ = mcf_input(x[a], y[a], groups[a], task)
            val, val_y, _, _ = mcf_input(x[~a], y[~a], groups[~a], task, lens)
            observed.extend(val_y)
            for method in train:
                model = train_positive(train[method], tr_y)
                score_groups[method].extend(apply_positive(val[method], model))
        observed = np.asarray(observed)
        models = {}
        for method, values in all_features.items():
            preds = np.asarray(score_groups[method])
            threshold = max(np.unique(preds), key=lambda t: f1(observed, preds >= t))
            models[method] = {"fit": train_positive(values, truth), "threshold": float(threshold)}
        median = np.median(signal[:, 6:], axis=0)
        outcome[task] = {"models": models, "training_lengths": lengths, "training_cells": len(truth),
                         "midpoint": float((min(median) + max(median)) / 2)}
    return {"tasks": outcome, "plan_sha256": sha(Path(__file__).resolve().parents[1] / "docs/ERK_DIVISION_TRANSFER_PLAN.md"),
            "training_manifest_sha256": sha(folder / "inputs.json"), "source_sha256": sha(Path(__file__))}


def rpe_landmark(erk, divisions):
    # Last 49 hours of the experiment, sampled every ten minutes. At-risk status
    # uses only events up to and including 12 h. Labels use later events.
    erk, divisions = erk[:, -295:], divisions[:, -295:]
    keep = (~np.any(divisions[:, :73] == 1, axis=1)) & np.isfinite(erk[:, 72])
    early = mean_pad(erk[keep, None, :73])[:, 0]
    return early, np.any(divisions[keep, 73:] == 1, axis=1).astype(int), np.flatnonzero(keep)


def rpe_published(erk, divisions, lengths):
    erk, events = erk[:, -295:].copy(), divisions[:, -295:]
    labels = (events == 1).any(axis=1)
    first = np.argmax(events == 1, axis=1)
    for i in np.where(labels)[0]:
        erk[i, first[i]:] = np.nan
    grid = np.linspace(0, 2940, 198)
    traces = np.array([np.interp(grid, np.arange(295) * 10, row) for row in erk])
    undivided = np.where(~labels)[0]
    for i, n in zip(undivided, Random(42).choices(lengths, k=len(undivided))):
        traces[i, n:] = np.nan
    keep = np.where(np.isfinite(traces).any(axis=1))[0]
    return mean_pad(traces[keep, None, :])[:, 0], labels[keep].astype(int), keep


def score(folder, frozen_path, expected):
    if sha(frozen_path) != expected:
        raise ValueError("Unexpected frozen observer")
    source = json.loads(gzip.decompress(frozen_path.read_bytes()))
    if sha(folder / "inputs.json") != source["training_manifest_sha256"]:
        raise ValueError("Unexpected training source identities")
    files = [folder / "rpe" / name for name in ("ERK.csv", "divisions.csv")]
    erk, divisions = [np.genfromtxt(p, delimiter=",", skip_header=1) for p in files]
    if erk.shape != divisions.shape or erk.shape[1] < 295:
        raise ValueError("Missing paired RPE measurements")
    result = {}
    for task, locked in source["tasks"].items():
        if task == "published":
            x, y, ids = rpe_published(erk, divisions, locked["training_lengths"])
            region = slice(39, 166)
        else:
            x, y, ids = rpe_landmark(erk, divisions)
            region = slice(51, 73)  # last 3.5 h, matching the available MCF10A median window
        center = np.median(x, axis=0)
        adjusted = x + locked["midpoint"] - (min(center) + max(center)) / 2
        covariates = inputs(adjusted, np.zeros(len(x)), region)
        preds = {m: apply_positive(v, locked["models"][m]["fit"]) for m, v in covariates.items()}
        metrics = {m: {"auc": auc(y, p), "F1": f1(y, p >= locked["models"][m]["threshold"])} for m, p in preds.items()}
        baseline = max((m for m in preds if m != "rank"), key=lambda m: metrics[m]["auc"])
        result[task] = {"scores": metrics, "n": len(y), "divided": int(sum(y)), "row_ids": ids.tolist(),
                        "labels": y.tolist(), "predictions": {m: s.tolist() for m, s in preds.items()},
                        "strongest_rerun": baseline, "paired_auc_gain_95": compare_scores(y, preds["rank"], preds[baseline])}
    return {"RPE": result, "frozen_sha256": expected, "raw_sha256": {p.name: sha(p) for p in files}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "score"))
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--frozen", type=Path)
    p.add_argument("--expected")
    args = p.parse_args()
    if args.mode == "score" and not (args.frozen and args.expected):
        p.error("Scoring requires frozen coefficients and their fingerprint")
    outcome = freeze(args.inputs) if args.mode == "freeze" else score(args.inputs, args.frozen, args.expected)
    args.output.write_bytes(gzip.compress(json.dumps(outcome, sort_keys=True, allow_nan=False).encode(), mtime=0))
    print(sha(args.output))
