"""Evaluate untreated-well density estimates on all five already-opened growth studies."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_growth_control_density import GROUP, density_forecasts
from repeat_growth_replicate import issue, load_early
from repeat_sparse_growth_seal import weighted_mae


def evaluate(paths):
    reports = {}
    for path in paths:
        raw = load_early(path)
        # Pass independent early tables to both forecasters. Rejoin outcomes only for scoring.
        early = raw[GROUP + ["background", "acquisition", "well", "count24", "count48"]]
        pred = density_forecasts(early)
        gates = issue(early)[GROUP + ["gate_peer"]]
        means = raw.groupby(GROUP, as_index=False)[["count48", "count72"]].mean()
        joined = pred.merge(gates, on=GROUP, validate="one_to_one").merge(
            means, on=GROUP, validate="one_to_one"
        )
        joined = joined[joined.dose.gt(0) & joined.count72.notna()].copy()
        joined["observed"] = np.log2((joined.count72 + 1) / (joined.count48 + 1))
        # Also test the density correction on top of the original rule's estimate of early growth.
        joined["repeat_logistic"] = (
            joined.gate_peer + joined.control_logistic - joined.early_rate
        )
        joined["repeat_gompertz"] = (
            joined.gate_peer + joined.control_gompertz - joined.early_rate
        )
        names = [c for c in pred if c not in GROUP + ["control_wells"]] + [
            "gate_peer",
            "repeat_logistic",
            "repeat_gompertz",
        ]
        panels = dict(tuple(joined.groupby("site")))
        if "Nyman" in panels:
            nyman = panels["Nyman"]
            original = nyman.plate.eq("A2058-original")
            panels["Nyman original"], panels["Nyman validation"] = (
                nyman[original],
                nyman[~original],
            )
        for site, groups in panels.items():
            forecasts = groups[names].to_numpy()
            errors = abs(forecasts - groups.observed.to_numpy()[:, None])
            scores = weighted_mae(
                errors, groups.plate.to_numpy(), groups.drug.to_numpy()
            )
            reports[site] = {
                "groups": len(groups),
                "with_informative_controls": int(groups.control_wells.gt(0).sum()),
                "mae": dict(zip(names, map(float, scores))),
                "median_forecasts": dict(
                    zip(names, map(float, np.median(forecasts, axis=0)))
                ),
            }
    return reports


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    with a.out.open("x") as stream:
        json.dump(evaluate(a.sources), stream, indent=2, allow_nan=False)
        stream.write("\n")
