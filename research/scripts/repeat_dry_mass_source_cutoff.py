"""Audit fitted field cutoffs and live-series blocks against original per-cell acquisition clocks."""

import argparse
import csv
import gzip
import json
import math
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_dry_mass_source import digest


def field_cutoffs(clocks):
    valid = sorted(x for x in clocks if x is not None)
    if not valid:
        return [(None, 0, len(clocks))]
    if len(valid) != len(clocks):
        raise ValueError(
            "Mixed known and unknown decision clocks within one physical field"
        )
    buckets = defaultdict(list)
    for t in valid:
        buckets[math.floor(t / 6)].append(t)
    return [
        (v[0], bisect_right(valid, v[0]), len(v)) for _, v in sorted(buckets.items())
    ]


def audit(source, model, check_chronos=True):
    frozen = json.loads((model / "early_dynamics.json").read_text())
    with gzip.open(model / "model_rows.csv.gz", "rt") as stream:
        cols = [
            "track_id",
            "study",
            "acquisition",
            "field",
            "well",
            "role",
            "first_hours",
            "final_early_hours",
            "final_early_frame",
        ]
        rows = pd.read_csv(
            stream, usecols=cols, keep_default_na=False, dtype=str
        ).reset_index(drop=True)
    if rows.track_id.duplicated().any():
        raise ValueError("Repeated physical model identity")
    source_clock = {}
    files = [source / "York/native_clocks.csv"]
    if "Utah" in set(rows.study):
        files.append(source / "Utah/native_clocks.csv")
    for p in files:
        with p.open() as stream:
            for r in csv.DictReader(stream):
                source_clock[r["track_id"]] = (
                    r["site"],
                    r["acquisition"],
                    r["well"],
                    r["field"],
                    int(r["final_early_frame"]),
                    float(r["first_hours"]),
                    float(r["final_early_hours"]),
                )
    if "Brno" in set(rows.study):
        brno = model / "brno/tables/early.csv"
        files.append(brno)
        with brno.open() as stream:
            for r in csv.DictReader(stream):
                start = int(r["origin_frame"])
                source_clock[r["track_id"]] = (
                    "Brno",
                    r["acquisition"],
                    r["well"],
                    r["well"],
                    start + 40,
                    start * 0.05,
                    start * 0.05 + float(r["time4"]),
                )
    groups = defaultdict(list)
    by_row = []
    counts = Counter()
    physical = {}
    for r in rows.itertuples(index=False):
        if r.study == "Harvard":
            if r.first_hours or r.final_early_hours or r.final_early_frame:
                raise ValueError(
                    "Undated historical public cell classified as having a physical decision clock"
                )
            t, frame = None, None
        else:
            site, acq, well, field, frame, start, t = source_clock[r.track_id]
            if (
                (site, acq, well, field) != (r.study, r.acquisition, r.well, r.field)
                or abs(float(r.final_early_frame) - frame) > 1e-8
                or abs(float(r.first_hours) - start) > 1e-8
                or abs(float(r.final_early_hours) - t) > 1e-8
            ):
                raise ValueError(
                    f"Original source and physical model metadata differ for {r.track_id}"
                )
            key = (site, acq, field)
            if physical.setdefault(key, well) != well:
                raise ValueError(
                    "Different physical wells merged into the same peer field"
                )
        groups[r.study, r.acquisition, r.field].append(t)
        counts[r.study] += 1
        by_row.append((r.study, r.acquisition, r.field, frame, t))
    if {"/".join(g) for g in groups} != set(frozen["fields"]):
        raise ValueError("Model/source decision field rosters differ")
    snapshots = 0
    for g, times in groups.items():
        expected = field_cutoffs(times)
        actual = frozen["fields"]["/".join(g)]
        if len(expected) != len(actual):
            raise ValueError("Different number of held decision snapshots")
        for (t, peers, focal), item in zip(expected, actual, strict=True):
            cutoff = item["decision_cutoff_hours"]
            if (
                (t is None) != (cutoff is None)
                or (t is not None and abs(t - cutoff) > 1e-8)
                or (item["available_tracks"], item["issued"], item["fixed_prior"])
                != (peers, focal, peers < 3)
            ):
                raise ValueError(
                    "A model snapshot used the wrong physical early roster"
                )
            snapshots += 1
    summary = {
        "tracks": dict(counts),
        "physical_fields": len(groups),
        "native_clock_snapshots": snapshots,
        "source_sha256": {str(p.relative_to(p.parents[1])): digest(p) for p in files},
        "model_row_sha256": digest(model / "model_rows.csv.gz"),
        "original_snapshot_sha256": digest(model / "early_dynamics.json"),
    }
    if check_chronos:
        from repeat_dry_mass_chronos import blocks

        membership = np.zeros(len(rows), int)
        simultaneous = single = 0
        for indices in blocks(rows, True):
            membership[indices] += 1
            q = {by_row[i] for i in indices}
            if len(q) != 1 or (next(iter(q))[-1] is None and len(indices) != 1):
                raise ValueError(
                    "A time-series block uses other clocks, fields, or undocumented same-time peers"
                )
            if len(indices) == 1:
                single += 1
            else:
                simultaneous += 1
        if not np.all(membership == 1):
            raise ValueError("Time series block coverage differs from original roster")
        summary.update(simultaneous_blocks=simultaneous, single_cell_blocks=single)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--field-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit(args.source, args.model, not args.field_only), indent=2))
