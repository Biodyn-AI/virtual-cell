"""Freeze donor-trained cell-division observers and score the two published test collections."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np

from kinase_division import auc, f1, features, fit, infer, predict_sequence, prepare, recordings

ROOT = Path(__file__).resolve().parents[1]
PAPER = {"high_dose": {"auc": .725636, "F1": .524390}, "low_dose": {"auc": .694747, "F1": .400560}}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_inputs(folder):
    for name, digest in json.loads((folder / "inputs.json").read_text()).items():
        if sha(folder / name) != digest:
            raise ValueError(f"Changed benchmark input {name}")


def train_task(x, y, groups, task):
    full, kept, lengths = prepare(x, y, task)
    folds = []
    for g in sorted(set(groups)):
        other = groups != g
        base, train_keep, length_distribution = prepare(x[other], y[other], task)
        val, valid_keep, _ = prepare(x[~other], y[~other], task, length_distribution)
        folds.append((base, y[other][train_keep], val, y[~other][valid_keep]))
    all_scores = []
    for kind in ("median", "haar", "level", "relative"):
        prepared = [(features(tr, kind), a, features(va, kind), b) for tr, a, va, b in folds]
        for kernel in ([False] if kind in ("haar", "median") else [False, True]):
            for penalty in (1., 10., 100.):
                pred = [infer(va, fit(tr, a, penalty, kernel)) for tr, a, va, _ in prepared]
                ys = [b for _, _, _, b in prepared]
                fold_aucs = [auc(b, p) for b, p in zip(ys, pred)]
                pooled, truth = np.concatenate(pred), np.concatenate(ys)
                thresholds = np.unique(pooled)
                threshold = max(thresholds, key=lambda t: f1(truth, pooled >= t))
                all_scores.append(dict(feature_set=kind, kernel=kernel, penalty=penalty, threshold=float(threshold),
                                       validation_auc=mean(fold_aucs), fold_auc=fold_aucs))
    models = {}
    for method, allowed in (("median", {"median"}), ("haar", {"haar"}), ("observer", {"level", "relative"})):
        choice = max((e for e in all_scores if e["feature_set"] in allowed), key=lambda e: e["validation_auc"])
        model = fit(features(full, choice["feature_set"]), y[kept], choice["penalty"], choice["kernel"])
        models[method] = {**choice, "model": model}
    return {"train_n": len(full), "train_divided": int(y[kept].sum()), "models": models,
            "all_validation": all_scores, "training_lengths": lengths}


def freeze(directory):
    verify_inputs(directory)
    x, y, groups, _ = recordings(directory, "high_dose", "train")
    paths = [Path(__file__), ROOT / "scripts/kinase_division.py", ROOT / "docs/KINASE_DIVISION_BENCHMARK_PLAN.md"]
    return {"input_manifest_sha256": sha(directory / "inputs.json"), "source_sha256": {p.name: sha(p) for p in paths},
            "tasks": {task: train_task(x, y, groups, task) for task in ("published", "12h")}}


def compare_scores(y, pred, reference, seed=505):
    # Resampling cells conditions on these acquisition series and on the fit.
    rng = np.random.RandomState(seed)
    pos, neg = (np.flatnonzero(y == label) for label in (1, 0))
    delta = []
    for _ in range(2000):
        ix = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        delta.append(auc(y[ix], pred[ix]) - auc(y[ix], reference[ix]))
    return np.quantile(delta, [.025, .975]).tolist()


def score(folder, path, expected):
    verify_inputs(folder)
    if sha(path) != expected:
        raise ValueError("Frozen observer identity differs")
    frozen = json.loads(gzip.decompress(path.read_bytes()))
    if sha(folder / "inputs.json") != frozen["input_manifest_sha256"]:
        raise ValueError("Scoring sources differ from frozen sources")
    output = {}
    for dose, split in (("high_dose", "test"), ("low_dose", "all")):
        raw, labels, acquisitions, names = recordings(folder, dose, split)
        output[dose] = {}
        for task, locked in frozen["tasks"].items():
            values, used, _ = prepare(raw, labels, task, locked["training_lengths"])
            y, groups = labels[used], acquisitions[used]
            pred = {m: predict_sequence(values, locked, m) for m in locked["models"]}
            scores = {}
            for m, s in pred.items():
                threshold = locked["models"][m]["threshold"]
                scores[m] = {"auc": auc(y, s), "F1": f1(y, s >= threshold),
                             "group_auc": {g: auc(y[groups == g], s[groups == g]) for g in sorted(set(groups))}}
            baseline = max(("median", "haar"), key=lambda m: scores[m]["auc"])
            output[dose][task] = {"cells": len(y), "divided": int(sum(y)), "excluded_at_landmark": int(sum(~used)),
                                  "scores": scores, "strongest_rerun_baseline": baseline,
                                  "paired_cell_bootstrap_auc_gain_95": compare_scores(y, pred["observer"], pred[baseline]),
                                  "cell_ids": names[used].tolist(), "labels": y.tolist(),
                                  "predictions": {m: s.tolist() for m, s in pred.items()}}
            if task == "published":
                output[dose][task]["published_ensemble"] = PAPER[dose]
    return {"frozen_sha256": expected, "outcomes": output}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("freeze", "score"))
    cli.add_argument("inputs", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--frozen", type=Path)
    cli.add_argument("--expected")
    args = cli.parse_args()
    if args.mode == "freeze":
        report = freeze(args.inputs)
    else:
        if not args.frozen or not args.expected:
            cli.error("Scoring requires frozen weights and their expected SHA-256")
        report = score(args.inputs, args.frozen, args.expected)
    args.output.write_bytes(gzip.compress(json.dumps(report, sort_keys=True, allow_nan=False).encode(), mtime=0))
    print(sha(args.output))
