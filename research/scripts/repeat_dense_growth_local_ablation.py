"""Remove either historical or local transition supervision without altering the issued landmark query."""

import argparse
from pathlib import Path
import numpy as np
from repeat_dense_growth_fit import RECEIVERS


def split_landmark(landmark, historical_rows):
    n = len(landmark["train_y"])
    if n - historical_rows != len(landmark["source_row"]) or historical_rows <= 0:
        raise ValueError("Unexpected number of local landmark examples")
    output = []
    for select in (slice(None, historical_rows), slice(historical_rows, None)):
        output.append(
            {
                key: value[select] if key.startswith("train_") else value
                for key, value in landmark.items()
            }
        )
    return output


def issue(stage):
    for fold in RECEIVERS:
        folder = stage / "features"
        with (
            np.load(folder / (fold + "_full.npz")) as full,
            np.load(folder / (fold + "_landmark.npz")) as landmark,
        ):
            packets = split_landmark(dict(landmark), len(full["train_y"]))
        for mode, packet in zip(("landmark_history", "landmark_local"), packets):
            np.savez_compressed(folder / (fold + "_" + mode + ".npz"), **packet)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    issue(cli.parse_args().stage)
