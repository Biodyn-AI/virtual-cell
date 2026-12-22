"""Verify the standalone untreated-well predictors against the original masked method banks."""

import argparse
import json
from pathlib import Path

import numpy as np

from predict_untreated_nuclear_growth import predict
from repeat_dense_growth_fit import read_csv
from repeat_density_growth_fit import SITES
from repeat_density_growth_source import digest, save


def replay(stage, training, weights):
    output = stage / "portable"
    output.mkdir(exist_ok=True)
    save(output / "training.npz", training.read_bytes())
    frame = read_csv(stage / "early_physical.csv")
    trials = {}
    with np.load(training) as history:
        for fold, site in SITES.items():
            subset = frame[frame.site.eq(site)].reset_index(drop=True)
            direct = predict(subset, history, str(weights))
            direct.insert(0, "group_id", subset.group_id)
            ordered = subset.group_id.tolist()
            branches = []
            for kind, name in (
                ("treatment", "kinetic/capacity_drug_transient"),
                ("full_tabicl", "tabicl/residual/median"),
                ("landmark_tabicl", "tabicl/direct/median"),
                ("density", "reliability/group/0.25"),
            ):
                with np.load(stage / "parts" / f"{fold}_{kind}.npz") as bank:
                    pos = {k: i for i, k in enumerate(bank["ids"].tolist())}
                    branches.append(
                        bank["values"][
                            [pos[k] for k in ordered],
                            bank["names"].tolist().index(name),
                        ]
                    )
            original = 0.75 * branches[0] + 0.25 * ((branches[1] + branches[2]) / 2)
            lower = -np.log2(subset.count48.to_numpy() + 1)
            delta = {
                "fusion": float(
                    np.max(abs(direct.fusion_log2_change - np.maximum(original, lower)))
                ),
                "quarter": float(
                    np.max(
                        abs(direct.quarter_log2_change - np.maximum(branches[3], lower))
                    )
                ),
            }
            if max(delta.values()) > 1e-6:
                raise ValueError(
                    f"{fold} original method and standalone predictor differ by {delta}"
                )
            path = output / f"{fold}.csv"
            save(path, direct.to_csv(index=False).encode())
            trials[site] = {
                "physical_wells": len(direct),
                "max_log2_differences": delta,
                "predictions_sha256": digest(path),
            }
    info = {
        "early": digest(stage / "early_physical.csv"),
        "training": digest(training),
        "weights": digest(weights),
        "trials": trials,
    }
    save(output / "two_model_replay.json", (json.dumps(info, indent=2) + "\n").encode())
    return info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("training", type=Path)
    cli.add_argument("weights", type=Path)
    a = cli.parse_args()
    print(json.dumps(replay(a.stage, a.training, a.weights), indent=2))
