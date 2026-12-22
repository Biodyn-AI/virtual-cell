"""Resolve a missing external TIFF endpoint and independently score the registered source cross-check."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def resolve(channels, names, forecasts, counts, count24, spots):
    if {r["channel"] for r in channels} != {1, 2, 3, 4} or any(r["nonzero"] for r in channels):
        raise ValueError("This source resolution applies only to a completely blank four-channel image")
    if spots <= 0 or count24 <= 0:
        raise ValueError("The alternate detector or common baseline is absent")
    target = np.log2((spots + 1) / (count24 + 1))
    alternate = {}
    for key, observed, values in [("count", spots, counts), ("log2", target, forecasts)]:
        error = np.abs(values - observed)
        order = np.argsort(error, kind="stable")
        alternate[key] = {names[i]: {"absolute_error": float(error[i]), "rank": 1 + int((error < error[i] - 1e-12).sum())}
                          for i in order}
    return {
        "registered_tiff": {"status": "unevaluable", "measured_count": None,
                            "reason": "All original pixels in every channel are zero at hour 36."},
        "trackmate_descriptive": alternate,
        "trackmate_count36": spots, "native_count24": count24, "groups": 1,
        "independent_primary_success": False,
    }


def review(stage, source):
    from repeat_native_growth_seal import verify

    seal = verify(stage, source)
    independent = json.loads((stage / "repro/independent_held_projection.json").read_text())
    channels = json.loads((source / "held36_source_channel_audit.json").read_text())["channels"]
    with (source / "early_counts.csv").open() as stream:
        current, = [int(r["count"]) for r in csv.DictReader(stream) if r["hour"] == "24"]
    with np.load(stage / "forecasts.npz") as bank:
        out = resolve(channels, bank["names"].tolist(), bank["values"][:, 0], bank["counts"][:, 0],
                      current, independent["spot_count"])
    if independent["tiff_count"] != 0 or independent["plane_sha256"] != channels[3]["sha256"]:
        raise ValueError("Published native image disagrees across independent readers")
    differences = []
    for scale, values in out["trackmate_descriptive"].items():
        other = independent["detection_sensitivity"][scale]
        if set(other) != set(values):
            raise ValueError("Missing scored external method")
        for name, result in values.items():
            if result["rank"] != other[name]["rank"]:
                raise ValueError("Different paired rank")
            differences.append(abs(result["absolute_error"] - other[name]["absolute_error"]))
    if max(differences) > 1e-10:
        raise ValueError("Independent numerical source diagnostic differs")
    out.update({"nominees": [seal["nominee"], seal["historical_nominee"]], "methods": seal["methods"],
                "joint_sha256": hashlib.sha256((stage / "joint_numeric_seal.json").read_bytes()).hexdigest(),
                "all_held_alternate_errors_checked": len(differences),
                "maximum_independent_difference": max(differences),
                "native_blank_sha256": channels[3]["sha256"]})
    (stage / "external_resolution.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("source", type=Path)
    p = cli.parse_args()
    review(p.stage, p.source)
