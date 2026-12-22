"""Reproduce the released York positional tracks directly from publisher coordinates."""

import argparse
import csv
import gzip
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from repeat_dry_mass_archive_audit import audit_original
from repeat_dry_mass_endpoint_audit import canonical
from repeat_dry_mass_source import digest


def nearest(point, field):
    if not len(field):
        return None
    d = np.hypot(field[:, 0] - point[0], field[:, 1] - point[1])
    i = int(np.argmin(d))
    if d[i] > 40 or np.count_nonzero(d <= d[i] + 1e-10) != 1:
        return None
    return i


def physical_matches(rows, starts, steps=20):
    frames = defaultdict(list)
    columns = None
    for row in rows:
        if columns is None:
            native = {k.casefold(): k for k in row}
            columns = [native[f"pixel position {axis} (pixels)"] for axis in ("x", "y")]
        x, y = (float(row[col].strip() or "nan") for col in columns)
        if math.isfinite(x) and math.isfinite(y):
            frames[int(row["Frame"])].append(
                (row["Tracking ID"].strip(), x, y, row["Dry Mass (pg)"])
            )
    coordinates = {
        f: np.array([[v[1], v[2]] for v in group]) for f, group in frames.items()
    }
    selected = {}
    for cell, start in starts.items():
        end = start + steps
        initial = [j for j, v in enumerate(frames[start]) if v[0] == cell]
        if len(initial) > 1:
            raise ValueError(f"Duplicate initial observation {cell}/{start}")
        j = initial[0] if initial else None
        for f in range(start, end):
            if j is None or f + 1 not in coordinates:
                j = None
                break
            next_j = nearest(coordinates[f][j], coordinates[f + 1])
            if (
                next_j is None
                or nearest(coordinates[f + 1][next_j], coordinates[f]) != j
            ):
                j = None
                break
            j = next_j
        mass = same = None
        if j is not None:
            target = frames[end][j]
            value = float(target[3].strip() or "nan")
            if math.isfinite(value) and value > 0:
                mass = value
            if any(v[0] == cell for v in frames[end]):
                same = int(target[0] == cell)
        selected[cell] = [mass, same]
    return selected


def prepare(source, arm, raw_ticket, dest):
    york = source / "York"
    official = json.loads((york / f"{arm}_release.json").read_text())
    physical = json.loads((york / f"{arm}_centroid_release.json").read_text())
    csv_path = york / f"{arm}_centroid_outcomes.csv"
    with gzip.open(raw_ticket, "rt") as stream:
        ticket = json.load(stream)
    if (
        ticket["release"]["joint_seal_sha256"] != physical["joint_seal_sha256"]
        or ticket["outcomes_sha256"] != official["future_sha256"]
        or physical["original_outcome_sha256"] != official["future_sha256"]
        or physical["future_sha256"] != digest(csv_path)
    ):
        raise ValueError(
            "Original and positional endpoints are not bound to the same physical release"
        )
    with csv_path.open() as stream:
        targets = {r["track_id"]: r for r in csv.DictReader(stream)}
    used = set()
    for field in ticket["wells"]:
        src = field["original"]
        prefix = "/".join(src[k] for k in ("acquisition", "line", "field")) + "/"
        expected = {}
        for cell in field["origins"]:
            key = prefix + cell
            r = targets[key]
            if key in used:
                raise ValueError("Duplicate original physical cell")
            used.add(key)
            expected[cell] = [
                float(r["centroid_mass_at_4h"]) if r["centroid_mass_at_4h"] else None,
                int(r["same_native_detection"]) if r["same_native_detection"] else None,
            ]
        field["position_signature"] = canonical(expected)
    if used != set(targets):
        raise ValueError("Positional roster changed")
    ticket["position_sha256"] = digest(csv_path)
    with gzip.open(dest, "wt") as stream:
        json.dump(ticket, stream, separators=(",", ":"))


def replay(path):
    with gzip.open(path, "rt") as stream:
        ticket = json.load(stream)
    counts = Counter()
    for field in ticket["wells"]:
        src, job = field["original"], field["job"]
        if not field["origins"]:
            continue
        with io.BytesIO() as raw:
            audit_original(job, {(job[0], Path(job[3]).stem): src}, copy_to=raw)
            raw.seek(0)
            stream = io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")
            next(csv.reader(stream))
            points = physical_matches(
                csv.DictReader(stream), {k: v + 20 for k, v in field["origins"].items()}
            )
        if canonical(points) != field["position_signature"]:
            raise ValueError(f"Replicated physical tracking differs in {src['path']}")
        counts.update(
            issued=len(points),
            observed=sum(v[0] is not None for v in points.values()),
            wells=1,
        )
    return {
        "counts": counts,
        "joint_seal_sha256": ticket["release"]["joint_seal_sha256"],
        "positional_outcome_sha256": ticket["position_sha256"],
        "original_outcome_sha256": ticket["outcomes_sha256"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="action", required=True)
    pack = modes.add_parser("prepare")
    pack.add_argument("source", type=Path)
    pack.add_argument("arm", choices=("treated", "untreated"))
    pack.add_argument("raw_ticket", type=Path)
    pack.add_argument("dest", type=Path)
    verify = modes.add_parser("replay")
    verify.add_argument("ticket", type=Path)
    args = p.parse_args()
    if args.action == "prepare":
        prepare(args.source, args.arm, args.raw_ticket, args.dest)
    else:
        print(json.dumps(replay(args.ticket), indent=2))
