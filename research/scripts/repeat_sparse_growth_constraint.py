"""Measure deceleration relative to the exact-fit bound for a stationary growth mixture."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

GROUP = ["site", "plate", "line", "drug", "dose"]
CLOCKS = ["count24", "count48", "count72"]


def minimum_future(first, second):
    # Cauchy-Schwarz for positive clone weights w and constant per-day factors g:
    # (sum w*g)^2 <= (sum w)*(sum w*g^2), with equality for one growth factor.
    a, b = np.broadcast_arrays(np.asarray(first, float), np.asarray(second, float))
    if (a <= 0).any() or (b < 0).any() or not (np.isfinite(a) & np.isfinite(b)).all():
        raise ValueError(
            "The first count must be positive and both counts finite and nonnegative"
        )
    return b * b / a


def annotate(frame):
    valid = frame.loc[
        (frame.count24 > 0) & (frame.count48 > 0) & frame.count72.notna()
    ].copy()
    valid["minimum_count72"] = minimum_future(valid.count24, valid.count48)
    valid["ratio"] = valid.count72 / valid.minimum_count72
    # Lower limit on any exactly early-fitting model's absolute error on the official log scale.
    valid["minimum_log2_error"] = np.maximum(
        0, np.log2((valid.minimum_count72 + 1) / (valid.count72 + 1))
    )
    return valid


def summary(frame):
    valid = annotate(frame)
    weighted = (
        valid.groupby(["plate", "drug"])
        .minimum_log2_error.mean()
        .groupby("plate")
        .mean()
        .mean()
    )
    return {
        "groups": len(valid),
        "below_bound": int(valid.ratio.lt(1 - 1e-12).sum()),
        "at_least_10_percent_below": int(valid.ratio.le(0.9).sum()),
        "at_least_25_percent_below": int(valid.ratio.le(0.75).sum()),
        "plate_drug_weighted_exact_fit_minimum_mae": float(weighted),
    }


def analyze(stage, source):
    late_file = source / "late_nuclear_counts.csv"
    seal = stage / "f20_joint_numeric_seal.json"
    release = json.loads((source / "f20_physical_release.json").read_text())
    sha = lambda file: hashlib.sha256(file.read_bytes()).hexdigest()
    if sha(late_file) != release["late"] or release["joint_forecast_sha256"] != sha(
        seal
    ):
        raise ValueError("Physical data and joint forecast receipt differ")
    all_wells = pd.read_csv(
        late_file, dtype={"plate": str}, float_precision="round_trip"
    )
    output = {
        "status": "exploratory post-release diagnostic",
        "joint_seal_sha256": sha(seal),
        "physical_sha256": sha(late_file),
        "sites": {},
    }
    tables = []
    for site, wells in all_wells.loc[all_wells.dose.gt(0)].groupby("site"):
        matched = wells.dropna(subset=CLOCKS)
        measured = matched.groupby(GROUP, as_index=False)[CLOCKS].mean()
        nominal = wells.groupby(GROUP, as_index=False)[CLOCKS].mean()
        # A matched aggregate of stationary positive mixtures also satisfies the same bound.
        detailed = annotate(measured)
        tables.append(detailed)
        physical = annotate(matched)
        replicates = (
            ["plate", "line", "drug", "dose"]
            if site == "Kraków"
            else ["line", "drug", "dose"]
        )
        repeated = (
            physical.groupby(replicates)
            .ratio.agg(
                n="size",
                below_bound=lambda x: (x < 1 - 1e-12).sum(),
                strong=lambda x: (x <= 0.9).sum(),
            )
            .reset_index()
            .query("n >= 2")
        )
        output["sites"][site] = {
            "matched_physical_means": summary(measured),
            "registered_available_means": summary(nominal),
            "physical_histories": summary(matched),
            "by_drug": {k: summary(v) for k, v in measured.groupby("drug")},
            "repeated_conditions": {
                "at_least_two_independent_measurements": len(repeated),
                "every_measurement_below_bound": int(
                    (repeated.n == repeated.below_bound).sum()
                ),
                "every_measurement_at_least_10_percent_below": int(
                    (repeated.n == repeated.strong).sum()
                ),
            },
        }
    folder = stage / "phenopop"
    pd.concat(tables, ignore_index=True).to_csv(
        folder / "postrelease_stationary_bound_cases.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    (folder / "postrelease_stationary_bound.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n"
    )
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("source", type=Path)
    args = cli.parse_args()
    print(json.dumps(analyze(args.stage, args.source), indent=2, ensure_ascii=False))
