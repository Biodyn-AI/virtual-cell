"""Issue only eight neighbors per fresh NCI matrix after cross-site center-disjointness checks."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_matrix_data import NEIGHBORS, extract, file_digest
from repeat_matrix_fresh_metadata import count


def verify_roles(rosters):
    held = set()
    allowed = set()
    for r in rosters:
        if r.anchor.any() or r.id.duplicated().any():
            raise ValueError("All new matrices must be distinct and held")
        if held.intersection(r.center):
            raise ValueError("A held center occurs in both sites")
        held.update(r.center)
        allowed.update(r[NEIGHBORS].to_numpy().ravel())
    if held & allowed:
        raise ValueError("A site would reveal a withheld center as an allowed neighbor")


def build(root):
    dest = root / "analog"
    dest.mkdir(exist_ok=True)
    files = ["FF_inputs.npz", "FG_inputs.npz", "FF_roster.csv.gz", "FG_roster.csv.gz"]
    if any((dest / f).exists() for f in files):
        raise FileExistsError(
            "Refusing to overwrite an existing frozen input or roster"
        )
    counts = count(root, dest)
    sites = ["FF", "FG"]
    rosters = [pd.read_csv(dest / f"{s}_roster.csv.gz") for s in sites]
    verify_roles(rosters)
    report = {
        "source_sha256": file_digest(root / "source/ComboDrugGrowth_Nov2017.zip"),
        "prior_disjointness": counts,
        "sites": {},
    }
    for site, roster in zip(sites, rosters):
        extract(dest, site, "inputs", source=root / "source")
        with (
            np.load(root / f"{site}_inputs.npz") as old,
            np.load(root / f"{site}_truth.npz") as old_truth,
        ):
            old_ids = set(old["ids"][old["anchor"] & np.isfinite(old["y"])])
            old_ids.update(old_truth["ids"][np.isfinite(old_truth["y"])])
        with np.load(dest / f"{site}_inputs.npz") as z:
            if z["anchor"].any() or np.isfinite(z["y"]).any():
                raise ValueError("Unexpected receiving labels")
            good = np.isfinite(z["x"]).all(1)
            report["sites"][site] = {
                "registered": len(roster),
                "finite_eight_neighbors_and_dose_ratios": int(good.sum()),
                "calibration_centers": 0,
                "observed_held_centers": 0,
                "unique_pairs": len(set(z["pair"])),
                "old_labeled_archive_per_site": len(old_ids),
            }
    report["sha256"] = {f: file_digest(dest / f) for f in files}
    (dest / "masked_inputs_receipt.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("matrix", type=Path)
    print(build(cli.parse_args().matrix))
