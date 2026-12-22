"""Rescore CCLE and Genentech donors absent from every Broad and Sanger held dose panel."""

import argparse
from pathlib import Path
import numpy as np
from repeat_drug_data import write_json
from repeat_drug_review import interval


def score(folder):
    old = set()
    for stage in ("dose_replication", "dose_expansion"):
        with np.load(folder.parent / stage / "inputs.npz") as f:
            old.update(f["family"][~f["training"]])
    out = {}
    with np.load(folder / "held.npz") as h, np.load(folder / "forecasts.npz") as f:
        names = f["names"].tolist()
        active = names.index("robust_stack")
        others = np.delete(np.arange(len(names)), active)
        for s in np.unique(h["sites"]):
            q = (h["sites"] == s) & ~np.isin(h["families"], list(old))
            g = h["families"][q]
            ug = np.unique(g)
            out[s] = {"families": len(ug), "outcomes": int(q.sum())}
            if len(ug) < 10:
                continue
            loss = abs(f["values"][:, q].astype(float) - h["actual"][q])
            du = np.stack([loss[:, g == x].mean(1) for x in ug], axis=1)
            mean = du.mean(1)
            best = others[mean[others].argmin()]
            rng = np.random.default_rng(515327)
            w = rng.multinomial(len(ug), np.ones(len(ug)) / len(ug), size=12000)
            bt = du @ w.T / len(ug)
            out[s].update(
                best=names[best],
                candidate_mae=float(mean[active]),
                best_mae=float(mean[best]),
                gain=float(mean[best] - mean[active]),
                reselected_family_ci=interval(bt[others].min(0) - bt[active]),
            )
    write_json(folder / "new_to_broad_sanger_scores.json", out)
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    score(p.parse_args().folder)
