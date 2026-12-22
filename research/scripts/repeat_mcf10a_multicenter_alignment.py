"""Test whether borrowing curve shape while preserving a receiving series' own anchors helps."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_mcf10a_multicenter import curve
from repeat_mcf10a_multicenter_score import compare_losses, loss_grid


def align(local_x, local_y, pooled_x, pooled_y, target_x, estimate):
    # Transport curvature across physical series and preserve the local interval endpoints.
    return (
        np.asarray(estimate)
        + np.interp(target_x, local_x, local_y)
        - np.interp(target_x, pooled_x, pooled_y)
    )


def evaluate(root, source):
    with np.load(root / "forecasts.npz") as f:
        ids = f["source_row"]
        names = f["names"].tolist()
        forecasts = f["values"].T
    target = (
        pd.read_csv(source / "targets.csv", float_precision="round_trip")
        .set_index("source_row")
        .loc[ids]
        .reset_index()
    )
    anchor = pd.read_csv(source / "calibration.csv", float_precision="round_trip")
    known = (
        pd.read_csv(source / "held_outcomes.csv", float_precision="round_trip")
        .set_index("source_row")
        .loc[ids]
        .gr.to_numpy()
    )
    idx = names.index("curvature_and_tabicl")
    adjusted = forecasts[:, idx].copy()
    old = forecasts[:, names.index("pooled/local_weight_donor")]
    changes = {}
    for (site, drug, rep), g in target.groupby(["site", "drug", "repeat"]):
        af = anchor[anchor.site.eq(site) & anchor.drug.eq(drug)]
        a, b = curve(af[af["repeat"].eq(rep)])
        c, d = curve(af)
        q = np.log10(g.dose)
        corrected = align(a, b, c, d, q, old[g.index])
        adjusted[g.index] += 0.5 * (corrected - old[g.index])
        changes[f"{site}/{drug}/{rep}"] = float(np.mean(abs(corrected - old[g.index])))
    methods = ["aligned_blend", *names]
    full = np.column_stack([adjusted, forecasts])
    report = {}
    for site, g in target.groupby("site"):
        loss = loss_grid(
            full[g.index], known[g.index], g.drug.to_numpy(), g["repeat"].to_numpy()
        )
        primary = compare_losses(methods, methods[0], loss)
        original = compare_losses(
            [methods[0], names[idx]], methods[0], loss[:, :, [0, 1 + idx]]
        )
        report[site] = {
            "groups": len(g),
            "against_original": original,
            "against_original_field": primary,
        }
    return {"post_release": True, "sites": report, "mean_abs_anchor_shifts": changes}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with a.out.open("x") as stream:
        json.dump(evaluate(a.root, a.source), stream, indent=2, allow_nan=False)
