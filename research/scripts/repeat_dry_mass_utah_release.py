"""Decode the author-identified and independently position-linked Utah targets after the two-site numeric seal."""

import argparse
import csv
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from repeat_dry_mass_gate import require_chronological_receipt, validate_banks
from repeat_dry_mass_source import digest, write_csv
from repeat_dry_mass_utah import (
    CLOCKS,
    closest_native,
    control_metadata,
    read_selected_mass,
)
from scipy.spatial import cKDTree


def reciprocal_links(previous, following):
    if not len(previous) or not len(following):
        return {}
    # Requiring a unique mutual nearest match leaves crowded or ambiguous
    # positions unassigned. No dry mass values enter the association.
    d1, n1 = cKDTree(following).query(previous, k=2)
    d2, n2 = cKDTree(previous).query(following, k=2)
    links = {}
    for idx, (dist, target) in enumerate(zip(d1[:, 0], n1[:, 0])):
        if (
            dist <= 40
            and d1[idx, 1] > dist + 1e-10
            and n2[target, 0] == idx
            and d2[target, 1] > d2[target, 0] + 1e-10
        ):
            links[idx] = int(target)
    return links


def endpoints_for_field(meta, table, issued, censoring=None):
    # Physical source rows (index, time, ID, field, frame, drug) arrive sorted
    # by native track. Preserve a second view sorted by original image frame.
    ordered = meta[np.argsort(meta[:, 4], kind="stable")]
    cuts = np.r_[0, 1 + np.flatnonzero(np.diff(ordered[:, 4])), len(ordered)]
    frames, clocks, successor = [], [], {}
    lo, hi = int(ordered[:, 0].min()), int(ordered[:, 0].max()) + 1
    positions = table[:2, lo:hi].T
    last_frame = last_indices = None
    for start, stop in itertools.pairwise(cuts):
        frame = int(ordered[start, 4])
        idx = ordered[start:stop, 0].astype(int)
        times = ordered[start:stop, 1]
        if np.ptp(times) > 1e-8:
            raise ValueError("Single original image has conflicting clocks")
        frames.append(frame)
        clocks.append(float(times[0]))
        if last_frame is not None and frame == last_frame + 1:
            links = reciprocal_links(positions[last_indices - lo], positions[idx - lo])
            successor.update(
                {int(last_indices[a]): int(idx[b]) for a, b in links.items()}
            )
        last_frame, last_indices = frame, idx
    frame_index = {num: i for i, num in enumerate(frames)}
    by_id = defaultdict(list)
    for r in meta:
        by_id[int(r[2])].append(r)
    outputs = {}
    for native, early in issued.items():
        track = np.asarray(by_id[native])
        origin = track[0, 1]
        times = track[:, 1] - origin
        selected = closest_native(times, CLOCKS)
        if selected is None or any(
            abs(times[ix] - float(early[f"time{i}"])) > 1e-8
            for i, ix in enumerate(selected)
        ):
            raise ValueError(f"Original early clocks changed {early['track_id']}")
        official = closest_native(times, [4.0])
        author_idx = int(track[official[0], 0]) if official is not None else None
        landmark = track[selected[-1]]
        field_target = closest_native(np.asarray(clocks) - origin, [4.0])
        if censoring is not None:
            censoring[early["track_id"]] = {
                "track_id": early["track_id"],
                "field_recorded_at_target": int(field_target is not None),
                "target_after_last_field_frame": int(
                    clocks[-1] < origin + 4 - 1 / 6 - 1e-8
                ),
            }
        paired_idx = None
        if field_target is not None:
            current = int(landmark[0])
            first_frame = int(landmark[4])
            target_frame = frames[field_target[0]]
            for f in range(first_frame, target_frame):
                if f + 1 not in frame_index or current not in successor:
                    current = None
                    break
                current = successor[current]
            paired_idx = current
        outputs[early["track_id"]] = (author_idx, paired_idx)
    return outputs


def release(source, seal_path):
    require_chronological_receipt(seal_path, "untreated", "Utah")
    utah = source / "Utah"
    frozen = json.loads((utah / "source_registry.json").read_text())
    for name in ["calibration", "early"]:
        if digest(utah / f"{name}.csv") != frozen[f"{name}_sha256"]:
            raise ValueError(f"Original Utah {name} CSV changed")
    with (utah / "early.csv").open() as stream:
        issued = [r for r in csv.DictReader(stream) if r["role"] == "test"]
    york = source / "York"
    with (york / "early.csv").open() as stream:
        york_ids = {
            r["track_id"]
            for r in csv.DictReader(stream)
            if r["role"] == "test" and r["arm"] == "untreated"
        }
    validate_banks(
        seal_path,
        "Utah",
        york_ids,
        {r["track_id"] for r in issued},
        {
            "York": digest(york / "source_registry.json"),
            "Utah": digest(utah / "source_registry.json"),
        },
    )
    out = []
    censoring = {}
    for panel in frozen["physical_recordings"]:
        if panel["role"] != "test":
            continue
        physical = [r for r in issued if r["date"] == panel["date"]]
        group = defaultdict(dict)
        for row in physical:
            group[int(row["native_location"])][int(row["native_track"])] = row
        path = source / "source_sealed/Utah2022" / panel["source_file"]
        with path.open("rb") as native:
            if hashlib.file_digest(native, "md5").hexdigest() != panel["source_md5"]:
                raise ValueError(f"Original Figshare table changed {path.name}")
        with h5py.File(path) as handle:
            table = handle["tracks"]
            meta = control_metadata(table)
            target_rows = {}
            for loc, enrolled in group.items():
                target_rows.update(
                    endpoints_for_field(
                        meta[meta[:, 3] == loc], table, enrolled, censoring
                    )
                )
            masses = read_selected_mass(
                table,
                [
                    idx
                    for pair in target_rows.values()
                    for idx in pair
                    if idx is not None
                ],
            )
            for track, (official, geometric) in target_rows.items():
                row = {
                    "track_id": track,
                    "same_native_detection": int(official == geometric)
                    if official is not None and geometric is not None
                    else "",
                }
                for label, idx in [
                    ("mass_at_4h", official),
                    ("centroid_mass_at_4h", geometric),
                ]:
                    mass = masses[idx] if idx is not None else np.nan
                    row[label] = mass if np.isfinite(mass) and mass > 0 else ""
                out.append(row)
    if {r["track_id"] for r in out} != {r["track_id"] for r in issued}:
        raise ValueError("Original Utah target coverage mismatch")
    out.sort(key=lambda r: r["track_id"])
    write_csv(
        utah / "censoring.csv",
        ["track_id", "field_recorded_at_target", "target_after_last_field_frame"],
        [censoring[track] for track in sorted(censoring)],
    )
    path = utah / "held_outcomes.csv"
    write_csv(
        path,
        ["track_id", "mass_at_4h", "centroid_mass_at_4h", "same_native_detection"],
        out,
    )
    receipt = {
        "joint_seal_sha256": digest(seal_path),
        "source_registry_sha256": digest(utah / "source_registry.json"),
        "future_sha256": digest(path),
        "issued": len(out),
        "measured": sum(r["mass_at_4h"] != "" for r in out),
        "geometry_measured": sum(r["centroid_mass_at_4h"] != "" for r in out),
        "both_present": sum(r["same_native_detection"] != "" for r in out),
        "same_detection": sum(r["same_native_detection"] == 1 for r in out),
    }
    (utah / "physical_release.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("seal", type=Path)
    args = parser.parse_args()
    release(args.source, args.seal)
