"""Reissue the selected 72-hour growth forecast from raw early wells and historical training alone."""

import argparse
import json
from pathlib import Path
import numpy as np
from predict_dense_nuclear_growth import predict
from repeat_dense_growth import GROUP
from repeat_dense_growth_fit import FOLDS, read_csv
from repeat_dense_growth_seal import digest


def replay(stage, source, weights):
    f = read_csv(source / "early_physical.csv").fillna({"state": ""})
    roster = read_csv(source / "target_groups.csv").fillna({"state": ""})
    out = stage / "portable"
    out.mkdir(exist_ok=True)
    stats = {}
    with np.load(out / "training.npz") as packet:
        for fold in ("london", "cote", "burnette"):
            local = f[f.site.eq(FOLDS[fold]) & f.eligible.eq(1)]
            native = predict(local, packet, str(weights))
            local_roster = roster[roster.site.eq(FOLDS[fold])]
            linked = local_roster[GROUP + ["group_id"]].merge(
                native, on=GROUP, validate="one_to_one"
            )
            if len(linked) != len(local_roster):
                raise ValueError("Portable issue missed a registered group")
            names = (
                ("treatment", "kinetic/capacity_drug_transient"),
                ("full_tabicl", "tabicl/residual/median"),
                ("landmark_tabicl", "tabicl/direct/median"),
            )
            forecast = []
            for kind, name in names:
                with np.load(stage / "parts" / (fold + "_" + kind + ".npz")) as z:
                    column = z["names"].tolist().index(name)
                    indexed = dict(zip(z["ids"].tolist(), z["values"][:, column]))
                    forecast.append(linked.group_id.map(indexed).to_numpy())
            expected = 0.75 * forecast[0] + 0.25 * ((forecast[1] + forecast[2]) / 2)
            expected = np.maximum(expected, -np.log2(linked.count48 + 1))
            delta = np.max(np.abs(linked.forecast_log2_change - expected))
            if delta > 1e-6:
                raise ValueError(f"{fold} portable forecast differs: {delta}")
            file = out / (fold + "_from_raw.csv")
            linked.to_csv(file, index=False)
            stats[fold] = {
                "groups": len(linked),
                "largest_absolute_log2_difference": float(delta),
                "output_sha256": digest(file),
            }
            print(fold, stats[fold], flush=True)
    receipt = {
        "historical_training": digest(out / "training.npz"),
        "original_early_physical": digest(source / "early_physical.csv"),
        "weights": digest(weights),
        "model": "fusion/landmark/0.75",
        "independent_raw_reissue": stats,
    }
    (out / "early_only_replay.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("source", type=Path)
    cli.add_argument("weights", type=Path)
    a = cli.parse_args()
    replay(a.stage, a.source, a.weights)
