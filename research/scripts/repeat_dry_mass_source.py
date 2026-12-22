"""Project the York CATbox per-frame dry mass observations on fixed, native clocks."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import date as calendar_date
from pathlib import Path

EARLY_FRAMES = (0, 5, 10, 15, 20)
EARLY_FIELDS = [
    "track_id",
    "site",
    "line",
    "acquisition",
    "date",
    "well",
    "field",
    "lineage",
    "arm",
    "drug",
    "dose_uM",
    "panel",
    "role",
    "origin_frame",
    *(f"time{i}" for i in range(5)),
    *(f"mass{i}" for i in range(5)),
]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assign_roles(records):
    """Reuse the earliest culture date per line for calibration across every arm."""
    by_line = defaultdict(list)
    for record in records:
        by_line[record["line"]].append(record["date"])
    return {min(dates) for dates in by_line.values()}


def project_native(frames, origin):
    masses = [frames.get(origin + offset) for offset in EARLY_FRAMES]
    if all(m is not None and math.isfinite(m) and m > 0 for m in masses):
        return masses
    return None


def york_projection(rows, release):
    """Read the five scheduled early masses. Open +4h only on an authorized series."""
    origins = {}
    lineages = {}
    selected = defaultdict(dict)
    targets = {}
    last_frames = {}
    for row in rows:
        track = row["Tracking ID"].strip()
        if not track or not row["Frame"].strip():
            continue
        frame = int(row["Frame"])
        origin = origins.setdefault(track, frame)
        if track in last_frames and frame <= last_frames[track]:
            raise ValueError(f"Duplicate or unsorted observation in track {track}")
        last_frames[track] = frame
        offset = frame - origin
        if offset not in EARLY_FRAMES and not (release and offset == 40):
            continue
        lineage = row["Lineage ID"].strip()
        if lineages.setdefault(track, lineage) != lineage:
            raise ValueError(f"Source lineage changed within track {track}")
        text = row["Dry Mass (pg)"].strip()
        mass = float(text) if text else float("nan")
        if offset in EARLY_FRAMES:
            selected[track][frame] = mass
        elif math.isfinite(mass) and mass > 0:
            targets[track] = mass
    enrolled = {}
    for track, frames in selected.items():
        masses = project_native(frames, origins[track])
        if masses is not None:
            enrolled[track] = (lineages[track], origins[track], masses)
    return enrolled, {
        track: mass for track, mass in targets.items() if track in enrolled
    }


def write_csv(path, fields, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def originals(root):
    """Match original per-well source archives exactly, skipping the demonstration copy."""
    metadata = root / "source_metadata"
    expected = {
        (panel, Path(member).stem)
        for panel, _, _, member, *_ in json.loads(
            (metadata / "York_nested_wells.json").read_text()
        )
    }
    known_arms = {}
    with (metadata / "York_treatment_map.csv").open() as stream:
        for record in csv.DictReader(stream):
            known_arms[record["panel"], record["well_label"]] = record
    records = []
    observed = set()
    seen_physical = set()
    for path in sorted((root / "source_sealed").glob("York_*/*.csv")):
        panel = path.parent.name.removeprefix("York_")
        if panel == "example_data":
            continue
        label, original = path.name.split("__", 1)
        if (panel, label) in observed or (panel, label) not in expected:
            raise ValueError(f"Unexpected or duplicate archive {panel}/{label}")
        observed.add((panel, label))
        date = calendar_date(
            int(original[4:8]), int(original[2:4]), int(original[:2])
        ).isoformat()
        with path.open(encoding="utf-8-sig", newline="") as stream:
            meta = next(csv.reader(stream))
        field = meta[meta.index("Region:") + 1]
        well = field.split("_")[0]
        if not label.endswith(well):
            raise ValueError(f"Conflicting source well {label}/{field}")
        line = "MDA-MB-231" if panel.startswith("231_") else "MCF-7"
        physical = date, line, field
        if physical in seen_physical:
            raise ValueError(f"Repeated physical field {physical}")
        seen_physical.add(physical)
        label_metadata = known_arms[panel, label]
        record = {
            "panel": panel,
            "path": str(path.relative_to(root)),
            "source_sha256": digest(path),
            "line": line,
            "date": date,
            "acquisition": f"York/{date}",
            "well": well,
            "field": field,
            "arm": label_metadata["arm"],
            "drug": label_metadata["drug"],
            "dose_uM": label_metadata["dose_uM"],
            "arm_evidence": label_metadata["evidence"],
        }
        records.append(record)
    if observed != expected:
        raise ValueError(
            f"Missing original well archives: {sorted(expected - observed)}"
        )
    if len(known_arms) != len(expected):
        raise ValueError("Dose provenance table has unused or missing source labels")
    return records


def extract_york(root, destination):
    destination.mkdir(parents=True, exist_ok=True)
    records = originals(root)
    calibration_dates = assign_roles(records)
    entries, calibration, counts = [], [], Counter()
    for record in records:
        role = "calibration" if record["date"] in calibration_dates else "test"
        record["role"] = role
        with (root / record["path"]).open(encoding="utf-8-sig", newline="") as stream:
            next(csv.reader(stream))
            tracked, late = york_projection(
                csv.DictReader(stream), role == "calibration"
            )
        for track, (lineage, origin, masses) in tracked.items():
            track_id = "/".join(
                [record["acquisition"], record["line"], record["field"], track]
            )
            row = {
                key: record[key]
                for key in [
                    "line",
                    "acquisition",
                    "date",
                    "well",
                    "field",
                    "arm",
                    "drug",
                    "dose_uM",
                    "panel",
                    "role",
                ]
            }
            row.update(
                track_id=track_id,
                site="York",
                lineage=lineage or f"track_{track}",
                origin_frame=origin,
            )
            row.update(
                {f"time{i}": offset / 10 for i, offset in enumerate(EARLY_FRAMES)}
            )
            row.update({f"mass{i}": m for i, m in enumerate(masses)})
            entries.append(row)
            counts[role, record["arm"]] += 1
            if track in late:
                calibration.append({"track_id": track_id, "mass_at_4h": late[track]})
    entries.sort(key=lambda r: r["track_id"])
    if len({r["track_id"] for r in entries}) != len(entries):
        raise ValueError("Duplicate physical track")
    calibration.sort(key=lambda r: r["track_id"])
    write_csv(destination / "early.csv", EARLY_FIELDS, entries)
    write_csv(destination / "calibration.csv", ["track_id", "mass_at_4h"], calibration)
    registry = {
        "source": "10.5061/dryad.4xgxd25f0",
        "version": "Zenodo 7675462",
        "calibration_dates": sorted(calibration_dates),
        "physical_files": records,
        "enrolled": {"/".join(key): value for key, value in sorted(counts.items())},
        "calibration_outcomes": len(calibration),
        "early_sha256": digest(destination / "early.csv"),
        "calibration_sha256": digest(destination / "calibration.csv"),
    }
    (destination / "source_registry.json").write_text(
        json.dumps(registry, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    extract_york(args.source, args.destination)
