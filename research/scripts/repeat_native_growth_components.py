"""Measure four registered mechanistic contrasts on the physical image acquisition dates."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_native_growth_fit import KEYS, PANELS, panel
from repeat_native_growth_seal import NOMINEE, TAIL, verify


def clustered_difference(differences, dates):
    blocks = [differences[dates == day] for day in np.unique(dates)]
    draws = [
        float(np.concatenate(draw).mean())
        for draw in itertools.product(blocks, repeat=len(blocks))
    ]
    lo, low95, high95 = np.quantile(
        draws, (TAIL / 4, 0.025, 0.975), method="inverted_cdf"
    )
    return {
        "mean_change_when_removed": float(differences.mean()),
        "adjusted_lower": float(lo),
        "lower95": float(low95),
        "upper95": float(high95),
        "draws": draws,
    }


def review(stage, source):
    sealed = verify(stage, source)
    inputs = pd.read_csv(stage / "early_wells.csv", dtype={k: str for k in KEYS})
    measured = pd.read_csv(source / "late_counts.csv", dtype={k: str for k in KEYS})
    groups = inputs.merge(
        measured, on=KEYS, validate="one_to_one", how="outer", indicator=True
    )
    if not groups._merge.eq("both").all() or not groups.hour.eq(36).all():
        raise ValueError("Unpaired physical forecast roster")
    contrasts = {
        name: (NOMINEE, "hourly/adaptive/" + name)
        for name in ("without_capacity", "without_peer_capacity", "without_bias")
    }
    contrasts["without_count_noise_shrinkage"] = (
        sealed["historical_nominee"],
        "hourly/empirical/endpoint_12",
    )
    out = {}
    with np.load(stage / "forecasts.npz") as bank:
        names = bank["names"].tolist()
        roster = pd.Index(bank["group_id"])
        for fold in PANELS:
            chosen = panel(groups, fold)
            positions = roster.get_indexer(chosen.group_id)
            if (positions < 0).any():
                raise ValueError("A physical group is missing from the issued bank")
            true = np.log2(
                (chosen["count"].to_numpy() + 1) / (chosen.count24.to_numpy() + 1)
            )
            cost = abs(bank["values"][:, positions] - true)
            out[fold] = {
                label: clustered_difference(
                    cost[names.index(removed)] - cost[names.index(full)],
                    chosen.acquisition.to_numpy(),
                )
                for label, (full, removed) in contrasts.items()
            }
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("source", type=Path)
    p = cli.parse_args()
    (p.stage / "diagnostics/components.json").write_text(
        json.dumps(review(p.stage, p.source), indent=2, allow_nan=False) + "\n"
    )
