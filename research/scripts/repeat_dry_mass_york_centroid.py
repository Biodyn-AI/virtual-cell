"""Reidentify released York cells using the frozen Utah positional rule on every native frame."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from repeat_dry_mass_gate import require_chronological_receipt
from repeat_dry_mass_source import digest, write_csv
from repeat_dry_mass_utah_release import reciprocal_links


def relink(rows, decision_frames, steps=20):
    frames = defaultdict(list)
    official = {}
    coordinate_headers = None
    for row in rows:
        if coordinate_headers is None:
            # Native versions differ only in capitalizing Pixels in the X header.
            header = {name.casefold(): name for name in row}
            coordinate_headers = [
                header[f"pixel position {axis} (pixels)"] for axis in ("x", "y")
            ]
        f = int(row["Frame"])
        native_id = row["Tracking ID"].strip()
        coords = tuple(
            float(row[label].strip() or "nan") for label in coordinate_headers
        )
        if native_id in decision_frames and f in (
            decision_frames[native_id],
            decision_frames[native_id] + steps,
        ):
            if (native_id, f) in official:
                raise ValueError(f"Duplicate tracked object {native_id} at {f}")
            official[native_id, f] = (
                len(frames[f]) if all(map(math.isfinite, coords)) else None
            )
        if all(map(math.isfinite, coords)):
            # Missing original IDs can still be physically present as segmented
            # objects. Their mass string is decoded only at the eventual endpoint.
            frames[f].append((coords, row["Dry Mass (pg)"]))
    positions = {
        f: np.asarray([point[0] for point in objects]) for f, objects in frames.items()
    }
    transitions = {
        f: reciprocal_links(pos, positions[f + 1])
        for f, pos in positions.items()
        if f + 1 in positions
    }
    outputs = {}
    for cell, start in decision_frames.items():
        target = start + steps
        linked = official.get((cell, start))
        for f in range(start, target):
            if linked is None:
                break
            linked = transitions.get(f, {}).get(linked)
        mass = same = None
        if linked is not None:
            raw = frames[target][linked][1].strip()
            value = float(raw or "nan")
            if math.isfinite(value) and value > 0:
                mass = value
            origin_target = official.get((cell, target))
            if origin_target is not None:
                same = int(origin_target == linked)
        outputs[cell] = (mass, same)
    return outputs


def release(source, model, arm, plan):
    seal = model / "joint_seal.json"
    other = "Utah" if arm == "untreated" else "Brno"
    require_chronological_receipt(seal, arm, other)
    york = source / "York"
    physical = json.loads((york / f"{arm}_release.json").read_text())
    joint = json.loads(seal.read_text())
    registry = york / "source_registry.json"
    official = york / f"{arm}_held_outcomes.csv"
    if (
        digest(seal) != physical["joint_seal_sha256"]
        or digest(official) != physical["future_sha256"]
        or digest(registry) != joint["source_registry_sha256"]["York"]
    ):
        raise ValueError(
            "York positional outcomes require an authenticated original physical release"
        )
    with official.open() as stream:
        original = {r["track_id"]: r["mass_at_4h"] for r in csv.DictReader(stream)}
    with (york / "early.csv").open() as stream:
        early = {
            r["track_id"]: int(r["origin_frame"]) + 20
            for r in csv.DictReader(stream)
            if r["role"] == "test" and r["arm"] == arm
        }
    if set(original) != set(early):
        raise ValueError("Issued York cell roster differs")
    output = {}
    for field in json.loads(registry.read_text())["physical_files"]:
        if field["role"] != "test" or field["arm"] != arm:
            continue
        path = source / field["path"]
        if digest(path) != field["source_sha256"]:
            raise ValueError("Original York coordinate table changed")
        prefix = "/".join(field[k] for k in ("acquisition", "line", "field")) + "/"
        starts = {
            k.removeprefix(prefix): v for k, v in early.items() if k.startswith(prefix)
        }
        with path.open(encoding="utf-8-sig", newline="") as stream:
            next(csv.reader(stream))
            found = relink(csv.DictReader(stream), starts)
        for key, (mass, same) in found.items():
            track = prefix + key
            output[track] = {
                "track_id": track,
                "mass_at_4h": original[track],
                "centroid_mass_at_4h": mass,
                "same_native_detection": same,
            }
    if set(output) != set(original):
        raise ValueError("Incomplete original positional data")
    values = york / f"{arm}_centroid_outcomes.csv"
    write_csv(
        values,
        ["track_id", "mass_at_4h", "centroid_mass_at_4h", "same_native_detection"],
        [output[k] for k in sorted(output)],
    )
    record = {
        "joint_seal_sha256": digest(seal),
        "future_sha256": digest(values),
        "original_outcome_sha256": digest(official),
        "source_registry_sha256": digest(registry),
        "analysis_plan_sha256": digest(plan),
        "issued": len(output),
        "geometry_measured": sum(
            r["centroid_mass_at_4h"] is not None for r in output.values()
        ),
    }
    (york / f"{arm}_centroid_release.json").write_text(
        json.dumps(record, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("arm", choices=("treated", "untreated"))
    p.add_argument("plan", type=Path)
    args = p.parse_args()
    release(args.source, args.model, args.arm, args.plan)
