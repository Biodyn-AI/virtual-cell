"""Read vehicle and time-zero controls from permitted surrounding NCI rows only."""

import argparse
import json
from pathlib import Path

import pandas as pd
from repeat_matrix_data import NEIGHBORS


def reference_fields(root, dest):
    groups = {}
    allowed = set()
    centers = set()
    for site in ("FF", "FG"):
        for cohort, folder in [
            ("released", root),
            ("unused_pair_and_plate", root / "analog"),
        ]:
            rows = pd.read_csv(
                folder / f"{site}_roster.csv.gz", usecols=["center", *NEIGHBORS]
            )
            groups[site, cohort] = rows
            allowed.update(rows[NEIGHBORS].to_numpy().ravel())
            centers.update(rows.center)
    if allowed & centers:
        raise ValueError("A held center overlaps an allowed neighbor")
    fields = ["CONTROLVALUE", "TZVALUE"]
    read = pd.read_csv(
        root / "source/ComboDrugGrowth_Nov2017.zip",
        usecols=fields,
        skiprows=lambda n: n > 0 and n - 1 not in allowed,
    )
    if len(read) != len(allowed):
        raise ValueError("Neighbor control row enumeration changed")
    read.index = sorted(allowed)
    summary = {}
    for (site, cohort), rows in groups.items():
        x = rows[NEIGHBORS].to_numpy()
        output = pd.DataFrame({"center_record": rows.center})
        stats = {}
        for key in fields:
            vals = pd.DataFrame(read.loc[x.ravel(), key].to_numpy().reshape(x.shape))
            med = vals.median(axis=1)
            count = vals.nunique(axis=1)
            output[key + "_from_neighbors"] = med
            output[key + "_unique"] = count
            stats[key] = {
                "available": int(med.notna().sum()),
                "identical_on_all_eight": int(
                    ((count == 1) & vals.notna().all(axis=1)).sum()
                ),
                "matrices": len(rows),
            }
        output.to_csv(dest / f"{site}_{cohort}_neighbor_reference.csv.gz", index=False)
        summary[site + "/" + cohort] = stats
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("matrix", type=Path)
    cli.add_argument("destination", type=Path)
    a = cli.parse_args()
    d = reference_fields(a.matrix, a.destination)
    (a.destination / "neighbor_reference_coverage.json").write_text(
        json.dumps(d, indent=2) + "\n"
    )
