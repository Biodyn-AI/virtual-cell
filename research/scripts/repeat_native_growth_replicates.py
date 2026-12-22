"""Measure field sampling variation and matched independent-well agreement at actual 24/36h."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd


def summary(pairs):
    return {
        "matched_pairs": len(pairs),
        "mean_absolute_log2_difference": float(np.mean([abs(a - b) for a, b in pairs]))
        if pairs
        else None,
        "median_absolute_log2_difference": float(
            np.median([abs(a - b) for a, b in pairs])
        )
        if pairs
        else None,
    }


def compare(frame):
    cols = ["acquisition", "line", "physical_group", "field", "condition"]
    selected = frame[frame.hour.isin([24, 36])]
    observed = selected.pivot(index=cols, columns="hour", values="count")
    if observed.isna().any().any() or set(observed) != {24, 36}:
        raise ValueError("Both original clocks are required per measured field")
    observed["delta"] = np.log2((observed[36] + 1) / (observed[24] + 1))
    records = observed.reset_index()
    result = {}
    for condition, d in records.groupby("condition"):
        field_pairs = []
        groups = []
        for (day, line, well), pair in d.groupby(
            ["acquisition", "line", "physical_group"]
        ):
            if len(pair) != 2:
                raise ValueError("The two physical fields of each well must be present")
            field_pairs.append(pair.delta.tolist())
            mean = pair[[24, 36]].mean()
            groups.append(
                (day, line, well, float(np.log2((mean[36] + 1) / (mean[24] + 1))))
            )
        wells = pd.DataFrame(groups, columns=["date", "line", "well", "delta"])
        same_date = []
        for _, grp in wells.groupby(["date", "line"]):
            same_date.extend(itertools.combinations(grp.delta, 2))
        between = []
        for _, grp in wells.groupby("line"):
            for a, b in itertools.combinations(grp.itertuples(), 2):
                if a.date != b.date:
                    between.append((a.delta, b.delta))
        result[condition] = {
            "fields_within_wells": summary(field_pairs),
            "different_wells_same_date": summary(same_date),
            "different_wells_distinct_dates": summary(between),
        }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    p = cli.parse_args()
    frames = [
        pd.read_csv(p.source / f"leiden_{phase}_fields.csv")
        for phase in ("early", "late")
    ]
    out = {
        "Leiden": compare(pd.concat(frames, ignore_index=True)),
        "Seattle": "Three baseline fields differ in original colony size and share one imaging date. The independent 2023 control adds one field. No matched technical duplicate for an individual colony was published.",
    }
    p.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
