"""Supply a disjoint protein axis and paired training-run intensities for median calibration."""

import argparse
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from repeat_protein_fresh_data import native, prepare, LABS


def inputs(volume, folder):
    past = folder.parent / "new_labs"
    axis = np.load(past / "source.npz")["target"]
    prepare(volume, folder, set(axis))
    targets = np.load(folder / "source.npz")["target"]
    if set(targets) & set(axis):
        raise ValueError("Repeated target accessions")
    old = pd.read_csv(past / "cohort.tsv", sep="\t")
    new = pd.read_csv(folder / "cohort.tsv", sep="\t")
    pd.testing.assert_frame_equal(old, new)
    for k in LABS:
        case = old[(old.panel == k) & old.cal]
        runs = native(past, k, case.label.tolist(), axis.tolist())
        held = np.load(past / (k + "_held.npz"))
        np.savez_compressed(
            folder / ("original_" + k + ".npz"),
            **dict(np.load(past / (k + ".npz"))),
            runs=runs.astype("f4"),
            prior_truth=held["truth"],
            prior_mask=held["mask"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("volume", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inputs(a.volume, a.folder)
