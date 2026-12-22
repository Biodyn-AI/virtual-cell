"""Measure how far the untreated or drug-exposed early physical counts depart from training."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_density_growth_source import digest


def compare(frame):
    log = np.log2(frame[["count0", "count24", "count48"]].to_numpy(float) + 1)
    if not np.isfinite(log).all():
        raise ValueError("Nonfinite original early count")
    g = frame[["site", "institution", "role", "is_history"]].copy()
    g["log2_count48"] = log[:, 2]
    g["first_day_log2_change"] = log[:, 1] - log[:, 0]
    g["last_day_log2_change"] = log[:, 2] - log[:, 1]
    g["change_in_day_log2_growth"] = g.last_day_log2_change - g.first_day_log2_change
    fields = g.columns[4:]
    history = g[g.is_history]
    trained = {}
    for key in fields:
        low, low_tail, median, high_tail, high = np.quantile(
            history[key], [0, 0.01, 0.5, 0.99, 1]
        )
        trained[key] = dict(
            zip(
                ("min", "p01", "median", "p99", "max"),
                map(float, (low, low_tail, median, high_tail, high)),
            )
        )
    study = {}
    for (site, role), block in g[~g.is_history].groupby(["site", "role"]):
        keys = {}
        for key in fields:
            v = block[key].to_numpy()
            ref = trained[key]
            keys[key] = {
                "median": float(np.median(v)),
                "min": float(v.min()),
                "max": float(v.max()),
                "below_historic_min": int((v < ref["min"]).sum()),
                "above_historic_max": int((v > ref["max"]).sum()),
                "outside_empirical_98_percent": int(
                    ((v < ref["p01"]) | (v > ref["p99"])).sum()
                ),
            }
        study[site + "/" + role] = {"groups": len(block), "fields": keys}
    return {
        "historical_groups": len(history),
        "historical_institutions": history.institution.nunique(),
        "historical_ranges": trained,
        "receiving": study,
        "interpretation": "Early measurements only. Ranges weight the actual historical input rows equally. Absolute counts depend on the imaged area, acquisition and pooling.",
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    stage = cli.parse_args().stage
    history = stage / "development/groups.csv.gz"
    record = compare(
        pd.read_csv(
            history,
            usecols=[
                "site",
                "institution",
                "role",
                "is_history",
                "count0",
                "count24",
                "count48",
            ],
        )
    )
    record["issued_input_sha256"] = digest(history)
    dest = stage / "diagnostics/early_support.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
