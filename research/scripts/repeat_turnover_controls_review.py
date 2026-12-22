"""Audit both blind-budget turnover banks, including real-plate repeatability."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_turnover_controls import digest


def summarize(groups, predictions, observed):
    measurable = np.isfinite(observed).any(1)
    target = np.nanmean(observed[measurable], 1)
    loss = np.abs(predictions[measurable] - target[:, None])
    scores = (
        pd.DataFrame(loss, index=groups[measurable]).groupby(level=0).mean().mean(0)
    )
    multi = np.isfinite(observed).sum(1) >= 2
    reference = {"proteins": int(multi.sum())}
    if multi.any():
        drugs = []
        methods = []
        for i in np.flatnonzero(multi):
            measurements = observed[i, np.isfinite(observed[i])]
            rest = (measurements.sum() - measurements) / (len(measurements) - 1)
            drugs.append(float(np.abs(rest - measurements).mean()))
            methods.append(np.abs(predictions[i] - measurements[:, None]).mean(0))
        reference.update(
            mean_other_dishes=float(
                pd.Series(drugs, index=groups[multi]).groupby(level=0).mean().mean()
            ),
            models=pd.DataFrame(methods, index=groups[multi])
            .groupby(level=0)
            .mean()
            .mean(0)
            .to_list(),
        )
    return {
        "proteins": int(measurable.sum()),
        "groups": len(set(groups[measurable])),
        "scores": scores.to_list(),
        "repeat": reference,
    }


def evaluate(root):
    for budget in ("primary", "secondary"):
        seal = json.loads((root / f"{budget}_seal.json").read_text())
        for rel, expected in seal.items():
            if digest(root / rel) != expected:
                raise ValueError(f"{budget} receipt mismatch: {rel}")
    donor = set(np.load(root / "neurons.npz")["gene"])
    out = {}
    for site in ("dalian", "munich"):
        with np.load(root / f"{site}_blind.npz") as f:
            ids = f["ids"][~f["anchor"]]
            group = f["group"][~f["anchor"]]
            gene = f["gene"][~f["anchor"]]
        with np.load(root / f"{site}_truth.npz") as f:
            iy = pd.Index(f["ids"]).get_indexer(ids)
            if np.any(iy < 0):
                raise ValueError("Held identity missing from truth archive")
            obs = f["late"][iy]
        for budget in ("primary", "secondary"):
            matrix = []
            names = []
            for key in ("controls", "project"):
                with np.load(root / key / f"{site}_{budget}.npz") as f:
                    ix = pd.Index(f["ids"]).get_indexer(ids)
                    if np.any(ix < 0):
                        raise ValueError("Held identity missing from forecast archive")
                    matrix.append(f["values"][ix])
                    names.extend(key + "/" + n for n in f["names"])
            predictions = np.column_stack(matrix)
            cells = {}
            mapped = np.isin(gene, list(donor))
            for sub, mask in (
                ("all", np.ones(len(ids), bool)),
                ("mapped_neuron", mapped),
                ("unmapped", ~mapped),
            ):
                if not (np.isfinite(obs).any(1) & mask).any():
                    continue
                section = summarize(group[mask], predictions[mask], obs[mask])
                section["scores"] = dict(zip(names, section["scores"]))
                if "models" in section["repeat"]:
                    section["repeat"]["models"] = dict(
                        zip(names, section["repeat"]["models"])
                    )
                cells[sub] = section
            out[f"{site}_{budget}"] = cells
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    (a.root / "controls/independent_results.json").write_text(
        json.dumps(evaluate(a.root), indent=2, allow_nan=False) + "\n"
    )
