"""Predict 72-hour group nuclear counts from 0,12,24,36,48-hour physical measurements."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from repeat_dense_growth import (
    GROUP,
    CLOCKS,
    grouped_counts,
    trajectories,
    short_features,
    feature_packet,
)
from repeat_dense_growth_ablate import treatments
from repeat_dense_growth_fit import RECEIVERS, read_csv
from repeat_tabicl_regression import tabicl_predict


def pack_training(stage, destination):
    # All receiving laboratories must have drawn from byte-equivalent historical training examples.
    reference = None
    for fold in RECEIVERS:
        folder = stage / "features"
        with (
            np.load(folder / (fold + "_full.npz")) as full,
            np.load(folder / (fold + "_landmark.npz")) as short,
        ):
            n = len(full["train_y"])
            if len(short["train_y"]) != n + len(short["source_row"]):
                raise ValueError("Unexpected landmark training partition")
            bank = dict(
                full_X=full["train_X"],
                full_y=full["train_y"],
                full_prior=full["train_prior"],
                landmark_X=short["train_X"][:n],
                landmark_y=short["train_y"][:n],
            )
        if reference is not None and not all(
            np.array_equal(bank[k], reference[k]) for k in bank
        ):
            raise ValueError("Receiving laboratories differ in historical training")
        reference = bank
    np.savez_compressed(destination, **reference)


def predict(physical, history, weights, predict_regressor=tabicl_predict):
    later = [
        c
        for c in physical
        if c.startswith("count") and c[5:].isdigit() and int(c[5:]) > 48
    ]
    if later:
        raise ValueError("Input contains a later count observation")
    physical = physical.copy()
    physical["state"] = physical["state"].fillna("") if "state" in physical else ""
    if physical[GROUP[:-1] + ["well", "acquisition"]].isna().any().any():
        raise ValueError("Missing physical group or acquisition identifier")
    if physical.site.nunique() != 1:
        raise ValueError("Issue each independent receiving site separately")
    g = grouped_counts(physical[GROUP + ["well", "acquisition", *CLOCKS]])
    return predict_group_counts(g, history, weights, predict_regressor)


def predict_group_counts(g, history, weights, predict_regressor=tabicl_predict):
    """Apply the original selected recipe to an ordered array of measured sampling units."""
    g = g.copy()
    rules, _ = trajectories(g)
    x = feature_packet(g, rules)
    historical_residual = predict_regressor(
        history["full_X"],
        history["full_y"] - history["full_prior"],
        x,
        weights,
        "cpu",
        8,
    )["median"]
    full = rules["kinetic/shared_capacity_transient_peer"] + historical_residual
    c = g[CLOCKS].to_numpy()
    prior_x = short_features(c[:, :3], g)
    prior_y = np.log2((c[:, 4] + 1) / (c[:, 2] + 1))
    landmark = predict_regressor(
        np.vstack([history["landmark_X"], prior_x]),
        np.r_[history["landmark_y"], prior_y],
        short_features(c[:, -3:], g),
        weights,
        "cpu",
        8,
    )["median"]
    kinetic = (
        rules["peer/logistic/shared_hindcast"]
        + treatments(g)["transient/drug_state_shrunk"]
    ) / 2
    g["forecast_log2_change"] = np.maximum(
        0.75 * kinetic + 0.25 * ((full + landmark) / 2), -np.log2(g.count48 + 1)
    )
    g["forecast_count72"] = np.maximum(
        0, (g.count48 + 1) * np.exp2(g.forecast_log2_change) - 1
    )
    return g[
        [
            *GROUP,
            "physical_wells",
            "count48",
            "forecast_log2_change",
            "forecast_count72",
        ]
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    pack = sub.add_parser("package")
    pack.add_argument("stage", type=Path)
    pack.add_argument("output", type=Path)
    p = sub.add_parser("predict")
    p.add_argument("physical_csv", type=Path)
    p.add_argument("history", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.action == "package":
        pack_training(args.stage, args.output)
    else:
        physical = read_csv(args.physical_csv)
        with np.load(args.history) as history:
            forecasts = predict(physical, history, str(args.weights))
        forecasts.to_csv(args.output, index=False)
