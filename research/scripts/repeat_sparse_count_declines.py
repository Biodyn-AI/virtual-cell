"""Measure steep post-48-hour declines across the jointly sealed nuclear-count forecasts."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def decline_summary(truth, forecast, cutoff):
    eligible = len(truth)
    mask = np.isfinite(truth) & np.isfinite(forecast)
    truth, forecast = truth[mask], forecast[mask]
    observed, predicted = truth <= np.log2(cutoff), forecast <= np.log2(cutoff)
    tp = int((observed & predicted).sum())
    actual, called = int(observed.sum()), int(predicted.sum())
    return {
        "n": len(truth),
        "eligible_held_groups": eligible,
        "actual_declines": actual,
        "called_declines": called,
        "true_positive": tp,
        "false_positive": called - tp,
        "false_negative": actual - tp,
        "precision": tp / called if called else None,
        "recall": tp / actual if actual else None,
        "mean_signed_error_on_declines": (
            float((forecast - truth)[observed].mean()) if actual else None
        ),
    }


def audit(stage, run):
    seal_path = run / "f20_joint_numeric_seal.json"
    seal = json.loads(seal_path.read_text())
    release = json.loads((stage / "f20_physical_release.json").read_text())
    physical_path = stage / "late_nuclear_counts.csv"
    forecast_path = run / "all_methods.npz"
    for path, digest in [
        (physical_path, release["late"]),
        (seal_path, release["joint_forecast_sha256"]),
        (forecast_path, seal["files"][forecast_path.name]),
    ]:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Sealed {path.name} changed")
    with physical_path.open() as stream:
        groups = defaultdict(list)
        for row in csv.DictReader(stream):
            if float(row["dose"]) <= 0:
                continue
            key = tuple(row[k] for k in ("site", "plate", "line", "drug")) + (
                float(row["dose"]),
            )
            groups[key].append(
                [
                    float(row["count24"]),
                    float(row["count48"]),
                    float(row["count72"]) if row["count72"] else np.nan,
                ]
            )
    observed = {
        k: np.nanmean(v, axis=0)
        for k, v in groups.items()
        if any(np.isfinite(row[2]) for row in v)
    }
    stats = {}
    with np.load(forecast_path, allow_pickle=False) as bank:
        ids = list(
            zip(
                *(bank[k].tolist() for k in ("site", "plate", "line", "drug", "dose")),
                strict=True,
            )
        )
        for site in ("Kraków", "Oregon"):
            index = [i for i, k in enumerate(ids) if k[0] == site and k in observed]
            observations = np.array([observed[ids[i]] for i in index])
            early, mid, late = observations.T
            truth = np.log2((late + 1) / (mid + 1))
            for stratum, mask in [
                ("all", np.ones(len(truth), dtype=bool)),
                ("early_declining", mid < early),
                ("early_stable_or_increasing", mid >= early),
            ]:
                for cutoff in (0.75, 0.50):
                    methods = {}
                    for name, v in zip(
                        bank["names"].tolist(), bank["values"][:, index], strict=True
                    ):
                        methods[name] = decline_summary(truth[mask], v[mask], cutoff)
                    stats[f"{site}/{stratum}/{cutoff}"] = methods
    return {
        "nominee": seal["nominee"],
        "frozen_forecast_sha256": seal["files"][forecast_path.name],
        "statistics": stats,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            audit(args.stage, args.run), indent=2, ensure_ascii=False, allow_nan=False
        )
    )
