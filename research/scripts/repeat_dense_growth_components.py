"""Measure the seven frozen fusion ablations on the two treated physical acquisitions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_dense_growth_score import balanced_loss, bootstrap, group_truth, sha
from repeat_density_growth_strata import COMPONENTS


def review(stage, source):
    seal = json.loads((stage / "f23_joint_numeric_seal.json").read_text())
    physical = json.loads((source / "f23_physical_release.json").read_text())
    path = stage / seal["forecast"]
    if (
        sha(path) != seal["files"][seal["forecast"]]
        or sha(source / "late_nuclear_counts.csv") != physical["late_physical_sha256"]
    ):
        raise ValueError("Frozen forecast or released physical endpoint changed")
    g = group_truth(
        pd.read_csv(source / "target_groups.csv"),
        pd.read_csv(source / "late_nuclear_counts.csv"),
    )
    sites = {}
    with np.load(path) as bank:
        if bank["group_id"].tolist() != g.group_id.tolist():
            raise ValueError("Registered groups and forecast order differ")
        names = bank["names"].tolist()
        root = seal["nominee"]
        cols = [names.index(root), *[names.index(root + "/" + c) for c in COMPONENTS]]
        predictions = bank["values"][cols].T
        for site, q in g[g.role.eq("primary") & g.count72.notna()].groupby("site"):
            errors = np.abs(
                predictions[q.index] - q.observed_log2_change.to_numpy()[:, None]
            )
            cost = errors[:, 1:] - errors[:, :1]
            method = "exact_cultures" if site == "London-PARP" else "crossed"
            confidence = np.quantile(
                bootstrap(q, cost, method),
                [0.05 / (23 * 24 * len(COMPONENTS) * 2), 0.025, 0.975],
                axis=0,
                method="inverted_cdf",
            )
            points = balanced_loss(q, cost)
            sites[site] = {
                label: dict(
                    zip(
                        ("change_when_removed", "adjusted_lower", "lower95", "upper95"),
                        map(float, (points[i], *confidence[:, i])),
                        strict=True,
                    )
                )
                for i, label in enumerate(COMPONENTS)
            }
    return sites


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("source", type=Path)
    p = cli.parse_args()
    (p.stage / "diagnostics/components.json").write_text(
        json.dumps(review(p.stage, p.source), indent=2, allow_nan=False) + "\n"
    )
