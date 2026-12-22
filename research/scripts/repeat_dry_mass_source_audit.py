"""Reconstruct the eligible York roster independently from raw IDs, minimum frame and native counts."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def verify_york_clock(sidecar, first_frame, measured_fifth):
    observed = (
        int(sidecar["first_frame"]),
        int(sidecar["final_early_frame"]),
        float(sidecar["first_hours"]),
        float(sidecar["final_early_hours"]),
    )
    expected = (
        first_frame,
        measured_fifth,
        (first_frame - 1) / 10,
        (measured_fifth - 1) / 10,
    )
    if measured_fifth - first_frame != 20 or observed != expected:
        raise ValueError(
            "York clock sidecar does not match the two original physical frames"
        )


def audit(source, with_clocks=False):
    york = source / "York"
    frozen = json.loads((york / "source_registry.json").read_text())
    with (york / "early.csv").open() as stream:
        early = {row["track_id"]: row for row in csv.DictReader(stream)}
    with (york / "calibration.csv").open() as stream:
        calib = {
            row["track_id"]: float(row["mass_at_4h"]) for row in csv.DictReader(stream)
        }
    if with_clocks:
        with (york / "native_clocks.csv").open() as stream:
            clocks = {row["track_id"]: row for row in csv.DictReader(stream)}
        if set(clocks) != set(early):
            raise ValueError("York clock sidecar does not cover every enrolled track")
    enrolled, matched_calibration = set(), set()
    counts = Counter()
    for physical in frozen["physical_files"]:
        path = source / physical["path"]
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream)
            next(rows)
            headings = next(rows)
            frame_col, id_col, mass_col = (
                headings.index(col) for col in ("Frame", "Tracking ID", "Dry Mass (pg)")
            )
            # Determine every track's absolute origin from IDs and timestamps only.
            starts = {}
            for row in rows:
                k = row[id_col].strip()
                if k:
                    frame = int(row[frame_col])
                    starts[k] = min(frame, starts.get(k, frame))
            stream.seek(0)
            rows = csv.reader(stream)
            next(rows)
            next(rows)
            values = defaultdict(dict)
            decision_frames = {}
            for row in rows:
                k = row[id_col].strip()
                if not k:
                    continue
                elapsed_minutes = (int(row[frame_col]) - starts[k]) * 6
                if elapsed_minutes in (0, 30, 60, 90, 120) or (
                    physical["role"] == "calibration" and elapsed_minutes == 240
                ):
                    mass = row[mass_col].strip()
                    if mass and math.isfinite(float(mass)) and float(mass) > 0:
                        values[k][elapsed_minutes] = float(mass)
                        if with_clocks and elapsed_minutes == 120:
                            decision_frames[k] = int(row[frame_col])
        prefix = f"York/{physical['date']}/{physical['line']}/{physical['field']}/"
        for k, times in values.items():
            track = prefix + k
            if not all(t in times for t in (0, 30, 60, 90, 120)):
                if track in early:
                    raise ValueError(f"Enrolled an incomplete prefix {track}")
                continue
            enrolled.add(track)
            ref = early[track]
            if with_clocks:
                verify_york_clock(clocks[track], starts[k], decision_frames[k])
            for i, t in enumerate((0, 30, 60, 90, 120)):
                if (
                    float(ref[f"mass{i}"]) != times[t]
                    or float(ref[f"time{i}"]) != t / 60
                ):
                    raise ValueError(f"Source discrepancy {track} at minute {t}")
            if (
                ref["role"] != physical["role"]
                or ref["arm"] != physical["arm"]
                or int(ref["origin_frame"]) != starts[k]
            ):
                raise ValueError(f"Incorrect identity {track}")
            if 240 in times:
                if calib[track] != times[240]:
                    raise ValueError(f"Calibration outcome mismatch {track}")
                matched_calibration.add(track)
            counts[ref["role"], ref["arm"]] += 1
    if enrolled != set(early) or matched_calibration != set(calib):
        raise ValueError("Source, calibration or enrollment identity mismatch")
    # Canonical sorted digest permits comparison on another machine without
    # transmitting future observations from either prospective arm.
    digest = hashlib.sha256("\n".join(sorted(enrolled)).encode()).hexdigest()
    receipt = {
        "original_fields": len(frozen["physical_files"]),
        "native_tracks": len(enrolled),
        "verified_early_measurements": len(enrolled) * 5,
        "verified_labeled_calibration": len(calib),
        "enrollment": {"/".join(k): v for k, v in sorted(counts.items())},
        "sorted_track_ids_sha256": digest,
        "prospective_targets_decoded": 0,
    }
    if with_clocks:
        receipt["verified_track_and_decision_clocks"] = len(enrolled)
        receipt["clock_sha256"] = hashlib.sha256(
            (york / "native_clocks.csv").read_bytes()
        ).hexdigest()
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--clocks", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit(args.source, args.clocks), indent=2))
