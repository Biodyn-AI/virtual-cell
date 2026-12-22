"""Reidentify frozen eight-hour mass targets using only successive optical positions."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from repeat_dry_mass_source import digest
from repeat_dry_mass_utah_release import reciprocal_links
from repeat_dry_mass_york_centroid import relink
from repeat_morphology_mass_endpoint_review import nearest
from repeat_morphology_mass_extension import verify
from repeat_morphology_mass_gate import validate
from repeat_morphology_mass_prefix_review import location
from repeat_morphology_mass_source import write_table


def native_field(points, cells):
    """Follow reciprocal positions from the actual decision object to the target camera frame."""
    frames = np.unique(points[:, 1])
    groups = {int(f): points[points[:, 1] == f] for f in frames}
    clocks = []
    successor = {}
    for frame, rows in groups.items():
        if np.ptp(rows[:, 2]) > 1e-8:
            raise ValueError("A single camera frame has different measured times")
        clocks.append(rows[0, 2])
        following = groups.get(frame + 1)
        if following is None:
            continue
        links = reciprocal_links(rows[:, 4:6], following[:, 4:6])
        successor.update(
            {int(rows[a, 0]): int(following[b, 0]) for a, b in links.items()}
        )
    out = {}
    for cell in cells:
        native = points[points[:, 3] == int(cell["native_id"])]
        origin = float(cell["origin_hours"])
        decision = native[
            np.isclose(native[:, 2], origin + float(cell["time4"]), rtol=0, atol=1e-8)
        ]
        if len(decision) != 1:
            raise ValueError("Missing or repeated source decision-frame detection")
        target = nearest(clocks, origin + 8)
        end = nearest(native[:, 2], origin + 8)
        official = None if end is None else int(native[end, 0])
        linked, same = None, None
        if target is not None:
            start = decision[0]
            linked = int(start[0])
            for _ in range(int(start[1]), int(frames[target])):
                linked = successor.get(linked)
                if linked is None:
                    break
            if linked is not None and official is not None:
                same = int(linked == official)
        out[cell["track_id"]] = (linked, same)
    return out


def utah(path, cells):
    by_field = defaultdict(list)
    for cell in cells:
        by_field[location(cell["field"])].append(cell)
    out = {}
    with h5py.File(path) as archive:
        table = archive["tracks"]
        locations = table[7]
        for field, roster in by_field.items():
            idx = np.flatnonzero(locations == field)
            lo, hi = idx[0], idx[-1] + 1
            # Load identity, position and clock only. The mass channel stays untouched
            # until a physical object has been selected entirely by x/y position.
            x, y, hours, cell, native_frame = table[[0, 1, 3, 4, 8], lo:hi]
            keep = (
                (locations[lo:hi] == field)
                & (native_frame > 0)
                & np.isfinite(hours + x + y)
            )
            points = np.column_stack(
                (np.arange(lo, hi), native_frame, hours, cell, x, y)
            )[keep]
            found = native_field(points, roster)
            selected = sorted({row for row, _ in found.values() if row is not None})
            mass = dict(
                zip(selected, table[2, selected] if selected else [], strict=True)
            )
            for track, (row, same) in found.items():
                value = mass.get(row)
                out[track] = (
                    float(value)
                    if value is not None and np.isfinite(value) and value > 0
                    else None,
                    same,
                )
    return out


def original(source, model, extension, raw, primary_sha, extra_sha):
    registration = json.loads((source / "geometry_plan_receipt.json").read_text())
    if (
        registration["projector_sha256"] != digest(Path(__file__))
        or registration["protocol_sha256"]
        != digest(source / "geometry_link_protocol.md")
        or registration["issued_sha256"] != digest(source / "issued.csv")
    ):
        raise ValueError("Position-only registration or population changed")
    validate(
        model / "f32_joint_numeric_seal.json",
        source / "registry.json",
        source / "issued.csv",
        primary_sha,
    )
    verify(
        extension / "f35_joint_numeric_seal.json",
        model / "f32_joint_numeric_seal.json",
        source / "issued.csv",
        extra_sha,
    )
    with (source / "issued.csv").open() as stream:
        roster = [r for r in csv.DictReader(stream) if r["role"] == "test"]
    parts = json.loads((source / "registry.json").read_text())["records"]
    checksums = json.loads((source / "source_files_sha256.json").read_text())[
        "files_relative_to_analyses"
    ]
    out = {}
    for study in parts:
        if study["role"] != "test":
            continue
        site, date = study["site"], study["date"]
        cells = [r for r in roster if r["site"] == site and r["date"] == date]
        path = (
            raw / study["path"]
            if site == "York"
            else raw / "source_sealed/Utah2022" / study["source_file"]
        )
        if digest(path) != checksums[str(path.relative_to(raw.parent))]["sha256"]:
            raise ValueError("Original optical source changed")
        if site == "York":
            cells = [
                r
                for r in cells
                if r["field"] == study["field"] and r["drug"] == study["drug"]
            ]
            starts = {r["native_id"]: int(r["origin_frame"]) + 20 for r in cells}
            identifiers = {r["native_id"]: r["track_id"] for r in cells}
            with path.open(encoding="utf-8-sig", newline="") as stream:
                next(csv.reader(stream))
                found = {
                    identifiers[k]: v
                    for k, v in relink(csv.DictReader(stream), starts, steps=60).items()
                }
        else:
            found = utah(path, cells)
        if found.keys() & out.keys():
            raise ValueError("Repeated original source track")
        out.update(found)
        print(site, date, path.name, len(found), flush=True)
    if set(out) != {r["track_id"] for r in roster}:
        raise ValueError("Lost or substituted original forecast")
    output = source / "geometry_held_outcomes.csv"
    write_table(
        output,
        ["track_id", "geometry_mass8", "same_detection"],
        [
            {
                "track_id": r["track_id"],
                "geometry_mass8": out[r["track_id"]][0],
                "same_detection": out[r["track_id"]][1],
            }
            for r in roster
        ],
    )
    receipt = {
        "primary_seal_sha256": primary_sha,
        "secondary_seal_sha256": extra_sha,
        "outcome_sha256": digest(output),
        "protocol_sha256": digest(source / "geometry_link_protocol.md"),
        "issued": len(out),
        "registration_sha256": digest(source / "geometry_plan_receipt.json"),
    }
    (source / "geometry_release.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "model", "extension", "raw"):
        parser.add_argument(name, type=Path)
    parser.add_argument("primary_sha")
    parser.add_argument("extra_sha")
    original(**vars(parser.parse_args()))
