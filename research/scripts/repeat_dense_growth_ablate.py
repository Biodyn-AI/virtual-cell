"""Issue treatment-transient controls and an otherwise matched shape-only foundation-model ablation."""

import argparse
import time
from pathlib import Path
import numpy as np
from repeat_dense_growth import CLOCKS
from repeat_dense_growth_fit import FOLDS, read_csv, save_parts
from repeat_growth_early_slowdown import DECAYS, trajectory


def treatments(g):
    x = np.log2(g[CLOCKS].to_numpy() + 1)
    same = (
        g[["line", "drug", "dose", "state"]]
        .astype(str)
        .agg("|".join, axis=1)
        .to_numpy()
    )
    units = g[["site", "plate", "line"]].astype(str).agg("|".join, axis=1).to_numpy()
    all_choices = []
    cost = []
    for d in DECAYS:
        all_choices.append(trajectory(x, d, 0.5))
        # The two-step future 24→48 is known; hide it from the transient fitting prefix.
        cost.append(abs(trajectory(x[:, :3], d, 0.5) - (x[:, 4] - x[:, 2])))
    pred = np.array(all_choices)
    cost = np.array(cost)
    own = np.empty(len(g))
    part = np.empty(len(g))
    counts = np.empty(len(g))
    for k in np.unique(same):
        ix = np.flatnonzero(same == k)
        j = np.argmin(cost[:, ix].mean(axis=1))
        own[ix] = pred[j, ix]
        counts[ix] = len(ix)
    for k in np.unique(units):
        ix = np.flatnonzero(units == k)
        j = np.argmin(cost[:, ix].mean(axis=1))
        part[ix] = pred[j, ix]
    weight = counts / (counts + 3.0)
    return {
        "transient/drug_state": own,
        "transient/shared": part,
        "transient/drug_state_shrunk": weight * own + (1 - weight) * part,
    }


def issue(root, fold):
    p = root / "features" / (fold + "_full.npz")
    with np.load(p) as z:
        a = z["train_X"]
        q = z["test_X"]
        # First 12 are the three-clock physical comparison features, next four are all early increment measurements.
        # The following two are successive changes, then three describe physical sampling. The fitted outputs follow.
        np.savez_compressed(
            root / "features" / (fold + "_geometry.npz"),
            train_X=a[:, :21],
            train_y=z["train_y"],
            test_X=q[:, :21],
            source_row=z["source_row"],
            train_prior=a[:, 14] + a[:, 15],
            test_prior=q[:, 14] + q[:, 15],
        )
        ids = z["source_row"]
    g = (
        read_csv(root / "development/groups.csv.gz")
        .fillna({"state": ""})
        .set_index("group_id")
        .loc[ids]
        .reset_index()
    )
    out = treatments(g)
    with np.load(root / "parts" / (fold + "_native.npz")) as z:
        order = dict(zip(z["names"], z["values"].T))
    out["kinetic/capacity_drug_transient"] = (
        order["peer/logistic/shared_hindcast"] + out["transient/drug_state_shrunk"]
    ) / 2
    save_parts(root / "parts" / (fold + "_treatment.npz"), ids, out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    args = cli.parse_args()
    for f in FOLDS:
        while not (args.stage / "parts" / (f + "_native.npz")).is_file():
            time.sleep(2)
        issue(args.stage, f)
