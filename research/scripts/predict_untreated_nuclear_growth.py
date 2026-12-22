"""Predict counts in individual untreated wells from five real 12-hourly observations."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from predict_dense_nuclear_growth import predict_group_counts
from repeat_dense_growth import CLOCKS
from repeat_dense_growth_reliability import posterior_curvature


def predict(measured, history=None, weights=None):
    if any(
        c.startswith("count") and c[5:].isdigit() and int(c[5:]) > 48 for c in measured
    ):
        raise ValueError("A later count entered the input")
    keys = ["site", "plate", "line", "well"]
    missing = set(keys + CLOCKS) - set(measured)
    if missing:
        raise ValueError("Missing physical input fields " + ", ".join(sorted(missing)))
    g = measured.reset_index(drop=True).copy()
    if "acquisition" not in g:
        g["acquisition"] = g.plate
    labels = [*keys, "acquisition"]
    if (
        g.empty
        or g.site.nunique() != 1
        or g[labels].isna().any().any()
        or g[labels].astype(str).apply(lambda s: s.str.strip().eq("")).any().any()
        or g.duplicated(labels).any()
    ):
        raise ValueError(
            "Specify a single laboratory and unique physical well and acquisition identifiers"
        )
    if ("dose" in g and not g.dose.eq(0).all()) or (
        "drug" in g and not g.drug.str.lower().eq("untreated").all()
    ):
        raise ValueError("The untreated-well forecast expects zero drug dose")
    g["drug"], g["dose"] = "untreated", 0.0
    g["state"] = (
        g.state.fillna("density-unreported") if "state" in g else "density-unreported"
    )
    values = g[CLOCKS].to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Five finite nonnegative physical counts are required")
    if (history is None) != (weights is None):
        raise ValueError(
            "The fusion predictor needs historical examples and its TabICL checkpoint"
        )
    g["physical_wells"], g["acquisitions"], g["sd48"] = 1, 1, 0.0
    output = g[[*labels, "state", "count48"]].copy()
    bank = posterior_curvature(g, np.log2(values + 1))
    v = np.maximum(bank["group/0.25"], -np.log2(values[:, -1] + 1))
    output["quarter_log2_change"] = v
    output["quarter_count72"] = np.maximum(0, (values[:, -1] + 1) * np.exp2(v) - 1)
    if history is not None:
        prediction = predict_group_counts(g, history, weights)
        output["fusion_log2_change"] = prediction.forecast_log2_change.to_numpy()
        output["fusion_count72"] = prediction.forecast_count72.to_numpy()
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("physical_csv", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--history", type=Path)
    cli.add_argument("--weights", type=Path)
    c = cli.parse_args()
    fields = {k: str for k in ("site", "plate", "line", "state", "acquisition", "well")}
    source = pd.read_csv(c.physical_csv, dtype=fields, float_precision="round_trip")
    if c.history:
        with np.load(c.history, allow_pickle=False) as history:
            issued = predict(source, history, str(c.weights) if c.weights else None)
    else:
        issued = predict(source, weights=c.weights)
    with c.output.open("x") as stream:
        issued.to_csv(stream, index=False)
