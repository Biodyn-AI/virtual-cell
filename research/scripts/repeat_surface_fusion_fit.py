"""Fit the PBMC CDF alternatives on one historical laboratory at a time."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.repeat_surface_fusion import INPUTS, design, fit_residual, moments, simplex
from scripts.repeat_surface_fusion_cache import SITES


def donor_inputs(root, sample, names):
    values = np.load(root/f"{sample}.npy", mmap_mode="r")
    with np.load(root/f"{sample}.npz") as packet:
        return {key: values[names.index(key)] for key in INPUTS}, packet["query"]


def source_matrices(root, site):
    with np.load(root/f"{site}.npz") as lab:
        methods = lab["names"].tolist()
        donors = lab["donors"].tolist()
        gram = lab["gram"].mean(axis=0)
    stats = []
    for sample in donors:
        cdf, x = donor_inputs(root, sample, methods)
        with np.load(root/f"{sample}.npz") as packet:
            keys, matrix = moments(*design(cdf, x), packet["observed"])
        stats.append(matrix)
        print("Source moments", sample, flush=True)
    np.savez_compressed(root/f"{site}_moments.npz", donors=donors, columns=keys, gram=stats)
    return methods, gram, keys, np.mean(stats, axis=0)


def fit(methods, forecast, features, residual):
    target = forecast.mean(axis=0)
    ridge = np.linalg.solve(target+.001*np.eye(len(target)), np.ones(len(target)))
    alternatives = {
        "simplex": simplex(target).tolist(),
        "simplex_markers": [simplex(g).tolist() for g in forecast],
        "affine": (ridge/ridge.sum()).tolist(),
    }
    subsets = {
        "pair": ["kumo", "centered", "location", "sharpness"],
        "calibrate": [k for k in features if not k.startswith("delta_")],
        "deltas": [k for k in features if k.startswith("delta_") or k in ("kumo","centered")],
        "all": features,
    }
    corrected = {"fixed_contrast": {"centered": .1}}
    for group, keys in subsets.items():
        for penalty in (.0001, .001, .01):
            corrected[group+"_"+str(penalty)] = fit_residual(features, residual, penalty, keys)
    return dict(methods=methods, base=alternatives, residual=corrected)


def cross_fit(root):
    held = {}
    matrices = []
    for site in SITES:
        methods, forecast, columns, residual = source_matrices(root, site)
        held[site] = fit(methods, forecast, columns, residual)
        matrices.append((forecast, residual))
    # This equal-laboratory fit is exclusively for a future cohort. Never score it on either source.
    pooled = [(one+two)/2 for one, two in zip(*matrices)]
    held["future"] = fit(methods, pooled[0], columns, pooled[1])
    (root/"fits.json").write_text(json.dumps(held, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cross_fit(cli.parse_args().root)
