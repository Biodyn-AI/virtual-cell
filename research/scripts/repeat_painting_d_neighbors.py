"""Fingerprint controls for the D library, using its new roster and the frozen prior compound bank."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import numpy as np
from repeat_painting_scaffold_neighbors import load_chemistry, nearest


def compute(root, dest):
    old, fp = load_chemistry(root / "scaffold")
    current, new_fp = load_chemistry(root / "confirmation_d/chemistry")
    if set(old) & set(current):
        raise ValueError("Overlapping historical chemical IDs")
    mapping = {**old, **current}
    fp.update(new_fp)
    dest.mkdir(exist_ok=True, parents=True)
    spec = json.loads((root / "confirmation_d/registry.json").read_text())
    hist = nearest(spec["compounds"], old, mapping, fp)
    with gzip.open(dest / "historical_neighbors.csv.gz", "wt") as stream:
        writer = csv.DictWriter(stream, fieldnames=hist[0])
        writer.writeheader()
        writer.writerows(hist)
    with np.load(root / "confirmation_d/forecasts.npz") as forecasts:
        for site in ("2", "3"):
            rows = nearest(
                forecasts["ids" + site], forecasts["anchors" + site], mapping, fp
            )
            with gzip.open(
                dest / ("calibration_neighbors_" + site + ".csv.gz"), "wt"
            ) as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    compute(a.root, a.dest)
