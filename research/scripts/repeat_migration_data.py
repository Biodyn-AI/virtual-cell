"""Form causal landmark forecasts in the multisite HT1080 motility release."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

GROUP = ["Person", "Experiment", "Technical_replicate", "Condition", "Cell_id"]
VALUES = [
    "Cells_Center_X",
    "Cells_Center_Y",
    "Nuc_Center_X",
    "Nuc_Center_Y",
    "Cells_Area",
    "Nuc_Area",
    "Cells_Eccentricity",
    "Cells_Solidity",
    "Cells_Perimeter",
    "Nuc_Perimeter",
]


def landmarks(frames, measurements, development):
    # Sealing eligibility here uses only the seven rows ending at the issue frame.
    end = 6
    while end < len(frames):
        window = measurements[end - 6 : end + 1]
        if frames[end] - frames[end - 6] == 6 and np.isfinite(window).all():
            yield end, window
            if not development:
                return
            end += 10
        else:
            end += 1


def prepare(folder, stage, nucleus=False):
    destination = folder / "nucleus" if nucleus else folder
    if stage == "truth" and not (destination / "seal.json").exists():
        raise ValueError("Seal required")
    arrays = {}
    for lab in (1, 2, 3):
        if stage == "truth" and lab == 1:
            continue
        table = pd.read_csv(folder / f"geometry_lab{lab}.tsv.gz", sep="\t")
        table = table.sort_values(GROUP + ["Timepoint"])
        if table.duplicated(GROUP + ["Timepoint"]).any():
            raise ValueError("Ambiguous track/field")
        ids = []
        observed = []
        histories = []
        for (person, experiment, rep, condition, cell), group in table.groupby(
            GROUP, sort=False
        ):
            t = group.Timepoint.to_numpy(int)
            xy = group[VALUES].to_numpy(float)
            if nucleus:
                xy = xy[:, [2, 3, 0, 1, 4, 5, 6, 7, 8, 9]]
            for position, history in landmarks(t, xy, lab == 1):
                key = [
                    lab,
                    person,
                    experiment,
                    int(rep[1:]),
                    int(condition == "T"),
                    cell,
                    t[position],
                ]
                if stage == "truth" or lab == 1:
                    if (
                        position + 3 >= len(t)
                        or t[position + 3] - t[position] != 3
                        or not np.isfinite(xy[position + 3, :2]).all()
                    ):
                        if lab == 1:
                            continue
                        outcome = [np.nan, np.nan]
                    else:
                        outcome = xy[position + 3, :2] - xy[position, :2]
                    observed.append(outcome)
                if stage == "inputs":
                    histories.append(history)
                ids.append(key)
        arrays[f"ids{lab}"] = np.array(ids, int)
        if observed:
            arrays[f"y{lab}"] = np.array(observed, float)
        if histories:
            arrays[f"x{lab}"] = np.array(histories, float)
        print(
            lab,
            "eligible",
            len(ids),
            "with target",
            int(np.isfinite(observed).all(axis=1).sum()) if observed else "sealed",
        )
    np.savez_compressed(destination / f"{stage}.npz", **arrays)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["inputs", "truth"])
    p.add_argument("folder", type=Path)
    p.add_argument("--nucleus", action="store_true")
    a = p.parse_args()
    prepare(a.folder, a.stage, a.nucleus)
