"""Reproduce the original endpoint and censoring classifications using independent physical lookups."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from repeat_dry_mass_source import digest
from repeat_morphology_mass_gate import authorized_enrollment, validate
from repeat_morphology_mass_prefix_review import location


def nearest(clocks, target):
    clocks = np.asarray(clocks)
    if not len(clocks):
        return None
    distances = np.abs(clocks - target)
    delta = distances.min()
    if delta > 1 / 6 + 1e-8:
        return None
    choices = np.flatnonzero(distances <= delta + 1e-8)
    winner = int(choices[np.argmin(clocks[choices])])
    if (clocks == clocks[winner]).sum() != 1:
        return None
    return winner


def check(row, mass, field, ended):
    if mass is not None and not (np.isfinite(mass) and mass > 0):
        mass = None
    expected = None if pd.isna(row.mass8) else row.mass8
    if mass != expected and (
        mass is None
        or expected is None
        or not np.isclose(mass, expected, rtol=0, atol=1e-9)
    ):
        raise ValueError(f"Different measured mass {row.track_id}")
    if int(field) != row.field_imaged or int(ended) != row.after_field_end:
        raise ValueError(f"Different field clock {row.track_id}")


def york(path, issued, sha):
    if digest(path) != sha:
        raise ValueError("Original York file mismatch")
    wanted = {
        (int(r.native_id), int(r.origin_frame) + 80): r
        for r in issued.itertuples(index=False)
    }
    rows = {}
    frames = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        next(stream)
        for r in csv.DictReader(stream):
            frame = int(r["Frame"])
            frames.add(frame)
            if not r["Tracking ID"].strip():
                continue
            ky = (int(r["Tracking ID"]), frame)
            if ky in wanted:
                if ky in rows:
                    raise ValueError("Duplicated physical clock")
                rows[ky] = float(r["Dry Mass (pg)"] or "nan")
    last = max(frames)
    for k, r in wanted.items():
        check(r, rows.get(k), k[1] in frames, k[1] > last)


def utah(path, issued, md5):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != md5:
            raise ValueError("Original Utah file mismatch")
    wanted = {
        (location(r.field), int(r.native_id)): r for r in issued.itertuples(index=False)
    }
    fields = defaultdict(set)
    tracks = defaultdict(list)
    with h5py.File(path) as h:
        table = h["tracks"]
        for start in range(0, table.shape[1], 200000):
            t, cell, loc, frame, drug, dose = table[
                [3, 4, 7, 8, 10, 11], start : start + 200000
            ]
            valid = np.flatnonzero(
                (drug == 6) & (dose > 0) & (frame > 0) & (cell > 0) & np.isfinite(t)
            )
            for i in valid:
                field = int(loc[i])
                ky = (field, int(cell[i]))
                fields[field].add(t[i])
                if ky in wanted:
                    tracks[ky].append((t[i], start + i))
        pending = []
        for (f, c), r in wanted.items():
            track = tracks[f, c]
            origin = min(t for t, _ in track)
            if abs(origin - r.origin_hours) > 1e-8:
                raise ValueError("Source clock changed")
            clocks = np.array([t for t, _ in track])
            target = nearest(clocks, origin + 8)
            field = fields[f]
            recorded = nearest(sorted(field), origin + 8) is not None
            ended = max(field) < origin + 8 - 1 / 6 - 1e-8
            if target is None:
                check(r, None, recorded, ended)
            else:
                pending.append((track[target][1], r, recorded, ended))
        # Read only actual pre-authorized physical target rows from the HDF5 mass channel.
        pending.sort(key=lambda rec: rec[0])
        for start in range(0, len(pending), 512):
            group = pending[start : start + 512]
            masses = table[2, [v[0] for v in group]]
            for (_, r, field, end), mass in zip(group, masses, strict=True):
                check(r, mass, field, end)


def review(source, original, model, stage, sha):
    authorized_enrollment(
        source / "registry.json", source / "issued.csv", source / "enrollment.json"
    )
    if stage == "held":
        validate(
            model / "f32_joint_numeric_seal.json",
            source / "registry.json",
            source / "issued.csv",
            sha,
        )
    role = "test" if stage == "held" else "calibration"
    frame = pd.read_csv(source / "issued.csv", float_precision="round_trip")
    late = pd.read_csv(source / f"{stage}_outcomes.csv", float_precision="round_trip")
    frame = frame[frame.role == role].merge(late, on="track_id", validate="1:1")
    if set(frame.track_id) != set(late.track_id):
        raise ValueError("Unregistered outcome")
    registry = json.loads((source / "registry.json").read_text())
    review = {}
    for info in registry["records"]:
        if info["role"] != role:
            continue
        g = frame[(frame.site == info["site"]) & (frame.date == info["date"])]
        if info["site"] == "Utah":
            filename = info["source_file"]
            utah(original / "source_sealed/Utah2022" / filename, g, info["source_md5"])
        else:
            filename = info["path"]
            g = g[(g.field == info["field"]) & (g.drug == info["drug"])]
            york(original / filename, g, info["source_sha256"])
        review[filename] = {"issued": len(g), "observed": int(g.mass8.notna().sum())}
        print(stage, filename, len(g), flush=True)
    if sum(r["issued"] for r in review.values()) != len(frame):
        raise ValueError("Incomplete independent original files")
    report = {
        "scope": stage,
        "source_registry_sha256": digest(source / "registry.json"),
        "outcomes_sha256": digest(source / f"{stage}_outcomes.csv"),
        "files": review,
    }
    (source / f"{stage}_independent_check.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("original", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("stage", choices=["held", "calibration"])
    p.add_argument("--authorized")
    a = p.parse_args()
    review(a.source, a.original, a.model, a.stage, a.authorized)
