"""Measure support for the early states presented to each frozen drug-time predictor."""

import argparse
import json
from pathlib import Path
import numpy as np


def coverage(root, clock):
    with (
        np.load(root / "development" / f"history_{clock}.npz") as origin,
        np.load(root / f"prefix_{clock}.npz") as query,
    ):
        train = (origin["dose"] > 0) & np.isfinite(origin["actual"])
        record = {}
        for label, fn in [
            ("log2_offset_object_or_area_at_issue", lambda x: x[:, -1]),
            (
                "preceding_24h_log2_change",
                lambda x: (
                    x[:, -1]
                    - np.array(
                        [np.interp(clock - 24, np.linspace(0, clock, 9), r) for r in x]
                    )
                ),
            ),
            ("last_half_minus_first_half", lambda x: x[:, -1] - 2 * x[:, 4] + x[:, 0]),
        ]:
            limits = np.quantile(fn(origin["prefix"][train]), [0.01, 0.5, 0.99])
            site_rows = {}
            for site in np.unique(query["site"]):
                use = (query["dose"] > 0) & (query["site"] == site)
                vals = fn(query["prefix"][use])
                site_rows[site] = {
                    "1_50_99_percentiles": np.quantile(
                        vals, [0.01, 0.5, 0.99]
                    ).tolist(),
                    "fraction_outside_historical_1_99": float(
                        np.mean((vals < limits[0]) | (vals > limits[-1]))
                    ),
                    "rows": int(len(vals)),
                }
            record[label] = {
                "older_1_50_99_percentiles": limits.tolist(),
                "external": site_rows,
            }
    (root / f"coverage_{clock}.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("clock", type=int)
    a = p.parse_args()
    coverage(a.root, a.clock)
