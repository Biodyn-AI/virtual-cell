"""Select a single transferable algorithm from historical experimental cell-line panels."""

import argparse
from pathlib import Path

import numpy as np
from repeat_drug_data import digest, write_json
from repeat_drug_tabicl_data import PANELS


def historical_selection(names, sites):
    by_method = {k: {"mae": {}} for k in names}
    for site, pieces in sites.items():
        prediction = np.concatenate([p[0] for p in pieces], axis=1)
        outcome = np.concatenate([p[1] for p in pieces])
        family = np.concatenate([p[2] for p in pieces])
        loss = np.abs(prediction - outcome)
        error = np.mean(
            [loss[:, family == f].mean(1) for f in np.unique(family)], axis=0
        )
        for k, value in zip(names, error):
            by_method[k]["mae"][site] = float(value)
    baseline = by_method["robust_stack"]["mae"]
    for entry in by_method.values():
        entry["relative_mae_mean"] = float(
            np.mean([v / baseline[s] for s, v in entry["mae"].items()])
        )
    winner = min(names, key=lambda n: (by_method[n]["relative_mae_mean"], n))
    return winner, by_method


def choose(root, aml):
    site_parts, audit = {}, {}
    expanded = {}
    for panel in PANELS:
        stage = root / "tabicl" / panel
        with (
            np.load(stage / "combined.npz") as bank,
            np.load(root / "tabicl/boosting" / (panel + ".npz")) as extra,
            np.load(root / panel / "held.npz") as truth,
        ):
            old = bank["historical"]
            names = bank["names"].tolist() + extra["names"].tolist()
            if len(set(names)) != 74 or not all(
                np.array_equal(bank[k][old], truth[field])
                for k, field in [
                    ("family", "families"),
                    ("drug", "drugs"),
                    ("site", "sites"),
                ]
            ):
                raise ValueError(
                    "Historical studies or registered methods do not match"
                )
            for site in np.unique(truth["sites"]):
                rows = truth["sites"] == site
                predictions = np.r_[
                    bank["values"][:, old][:, rows], extra["values"][:, old][:, rows]
                ]
                packed = predictions, truth["actual"][rows], truth["families"][rows]
                site_parts.setdefault(str(site), []).append(packed)
                _, per_method = historical_selection(names, {str(site): [packed]})
                expanded.setdefault(panel, {})[str(site)] = {
                    m: z["mae"][str(site)] for m, z in per_method.items()
                }
        for p in [
            stage / "combined.npz",
            root / "tabicl/boosting" / (panel + ".npz"),
            root / panel / "held.npz",
        ]:
            audit[str(p.relative_to(root))] = digest(p)
    nominee, table = historical_selection(names, site_parts)
    for site, parts in site_parts.items():
        if not len(parts):
            raise ValueError(f"No historical donors at {site}")
    write_json(
        aml / "selected_procedure.json",
        {
            "selected": nominee,
            "historical_criterion": "equal-study mean ratio of donor-weighted MAE to robust_stack",
            "historical_scores": table,
            "per_original_panel_mae": expanded,
            "historical_curves": sum(
                len(p[1]) for row in site_parts.values() for p in row
            ),
            "inputs": audit,
            "plan": digest(aml / "frozen_plan.md"),
        },
    )


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("cell_lines", type=Path)
    args.add_argument("aml", type=Path)
    opt = args.parse_args()
    choose(opt.cell_lines, opt.aml)
