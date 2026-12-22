"""Use the same metabolic predictor across both glucose and glutamine tracer conditions."""
import argparse
import json
from pathlib import Path

import numpy as np

from external_rna_v2 import sha
from multitask_carbon import (grouped_losses, profile_distance, project_profiles, reference_forecasts)
from vhcell.landmark_transfer import LandmarkTransfer, fit_landmark_transfer, group_folds


def ridge(x, y, q, penalty):
    scale = np.maximum(x.std(axis=0), 1e-8)
    historical = (x - x.mean(axis=0)) / scale
    gram = historical.T @ historical + np.eye(x.shape[1]) * x.shape[1] * penalty
    coef = np.linalg.solve(gram, historical.T @ (y - y.mean(axis=0)))
    return y.mean(axis=0) + ((q - x.mean(axis=0)) / scale) @ coef


def forecast(source, folder):
    original = json.loads((source / "forecast_receipt.json").read_text())
    inputs = {}
    for k in ("G", "Q"):
        if sha(source / f"{k}_inputs.npz") != original[k]["input_sha256"]:
            raise ValueError(f"{k} historical input drift")
        with np.load(source / f"{k}_inputs.npz") as inputs_file:
            inputs[k] = dict(inputs_file)
    x = np.concatenate([a["x"] for a in inputs.values()])
    y = np.concatenate([a["y"] for a in inputs.values()])
    groups = np.concatenate([a["groups"] for a in inputs.values()])
    tracer = np.repeat([0, 1], [len(a["x"]) for a in inputs.values()])
    q = np.concatenate([a["q"] for a in inputs.values()])
    query_tracer = np.repeat([0, 1], [len(a["q"]) for a in inputs.values()])
    if set(groups) & set(np.concatenate([a["held_groups"] for a in inputs.values()])):
        raise ValueError("A held family entered pooled fitting")
    out = {}
    settings = {}
    folds = group_folds(groups)
    for condition in (False, True):
        hx = np.column_stack((x, tracer)) if condition else x
        hq = np.column_stack((q, query_tracer)) if condition else q
        for changes in (False, True):
            target = y - x if changes else y
            name = ("change" if changes else "levels") + ("_conditioned" if condition else "_blind")
            model = fit_landmark_transfer(hx, target, groups)
            model.save(folder / (name + "_fit.npz"))
            out["pooled_shared_" + name] = project_profiles(model.predict(hq) + (q if changes else 0))
            risks = {}
            for penalty in (0.001, 0.01, 0.1, 1, 10, 100):
                error = np.empty(len(y))
                for fold in np.unique(folds):
                    held = folds == fold
                    est = ridge(hx[~held], target[~held], hx[held], penalty)
                    pred = project_profiles(est + (x[held] if changes else 0))
                    error[held] = profile_distance(pred, y[held]).mean(axis=1)
                risks[penalty] = grouped_losses(groups, error)[1].mean()
            best = min(risks, key=risks.get)
            settings[name] = best
            estimate = ridge(hx, target, hq, best) + (q if changes else 0)
            out["pooled_ridge_" + name] = project_profiles(estimate)
    receipt = {}
    for i, (tr, other) in enumerate((("G", "Q"), ("Q", "G"))):
        a, history = inputs[tr], inputs[other]
        predictions = {k: v[query_tracer == i] for k, v in out.items()}
        for name in ("shared_landmark", "shared_change"):
            model = LandmarkTransfer.load(source / f"{other}_{name}_fit.npz")
            predictions["other_" + name] = project_profiles(model.predict(a["q"]) + (a["q"] if name == "shared_change" else 0))
        choices = original[other]["settings"]
        for method, setting, v in reference_forecasts(history["x"], history["y"], a["q"]):
            if choices[method] == setting:
                predictions["other_" + method] = v
        path = folder / f"{tr}_predictions.npz"
        np.savez_compressed(path, names=a["names"], groups=a["held_groups"], **predictions)
        receipt[tr] = sha(path)
    (folder / "seal.json").write_text(json.dumps(dict(predictions=receipt, ridge=settings), indent=2) + "\n")


def score(source, folder):
    receipt = json.loads((folder / "seal.json").read_text())
    metrics = {}
    for tr in ("G", "Q"):
        path = folder / f"{tr}_predictions.npz"
        if sha(path) != receipt["predictions"][tr]:
            raise ValueError("Forecast hash mismatch")
        with np.load(source / f"{tr}_evaluation.npz") as evaluation, np.load(path) as bank:
            lookup = {name: j for j, name in enumerate(bank["names"])}
            idx = [lookup[name] for name in evaluation["names"]]
            groups, truth = evaluation["groups"], evaluation["truth"]
            np.testing.assert_array_equal(bank["groups"][idx], groups)
            estimates = {name: bank[name][idx] for name in bank.files if name not in ("names", "groups")}
            for key in ("shared_landmark", "shared_change", "carbon_transition", "change_ridge", "change_neighbors"):
                estimates["same_" + key] = evaluation[key]
            errors = {k: grouped_losses(groups, profile_distance(v, truth))[1].mean(axis=1) for k, v in estimates.items()}
            rng = np.random.default_rng(12606)
            effects = {}
            for a, b in (("other_shared_landmark", "same_shared_landmark"),
                         ("pooled_shared_levels_blind", "pooled_shared_levels_conditioned"),
                         ("pooled_shared_change_blind", "pooled_shared_change_conditioned"),
                         ("same_shared_change", "pooled_shared_change_conditioned"),
                         ("pooled_ridge_change_conditioned", "pooled_shared_change_conditioned")):
                delta = errors[a] - errors[b]
                draws = rng.choice(delta, size=(5000, len(delta)), replace=True).mean(axis=1)
                effects[a + "_minus_" + b] = [float(delta.mean()), *np.quantile(draws, [.025, .975]).tolist()]
            metrics[tr] = dict(held_groups=len(set(groups)), mean_total_variation={k: float(v.mean()) for k, v in errors.items()},
                               comparisons=effects)
    (folder / "scores.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "score"))
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    (forecast if args.stage == "freeze" else score)(args.source, args.folder)
