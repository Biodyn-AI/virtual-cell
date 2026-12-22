"""Measure the established pooled predictor against both components at all four physical receiving sites."""

import argparse
import json
from pathlib import Path
import numpy as np
from repeat_protein_score import confidence
from repeat_protein_uncertainty import bootstrap


def run(root):
    chosen = "direct_stack_pooled"
    baselines = ("cis", "direct_affine")
    result = {}
    for folder, labs in (
        (root / "new_labs", ("Lawrence", "Guo")),
        (root / "sensors", ("Kalocsay", "Wang")),
    ):
        pred = np.load(folder / "forecasts.npz")
        paired = bootstrap(folder, "new", labs, chosen)
        for lab in labs:
            h = np.load(folder / (lab + "_held.npz"))
            mask = h["mask"]
            y = h["truth"]
            sd = h["sd"]
            bank = [chosen, *baselines]
            loss = np.stack(
                [
                    np.nansum(
                        np.where(mask, abs(pred[lab + "__" + k] - y) / sd, np.nan),
                        axis=1,
                    )
                    / mask.sum(1)
                    for k in bank
                ]
            )
            cmp = confidence([loss], bank, 32815, chosen, baselines)
            result[lab] = {
                k: dict(
                    mae=cmp["mae"][k],
                    gain_over_component=cmp["fixed"][k]["gain"],
                    donor_ci=cmp["fixed"][k]["ci"],
                    donor_target_ci=paired[lab]["methods"][k][
                        "paired_donor_protein_ci"
                    ],
                    donors_improved=int(np.sum(loss[0] < loss[bank.index(k)])),
                    donors=len(y),
                )
                for k in baselines
            }
            result[lab]["pooled_mae"] = cmp["mae"][chosen]
    (root / "sensors/fusion.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
