"""Independently verify issued mass and geometry landmarks from the original lab exports."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from repeat_dry_mass_source import digest


def location(field):
    well, where = field.split("/")
    col = int(well[1:]) - 1
    row = ord(well[0]) - ord("A")
    serpentine = row if col % 2 == 0 else 7 - row
    return 9 * (8 * col + serpentine) + int(where.removeprefix("position_"))


def audit_native(path, physical, signature):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != signature:
            raise ValueError("Original Utah checksum disagrees")
    requested = {}
    for r in physical.itertuples(index=False):
        for j in range(5):
            actual = r.origin_hours + getattr(r, f"time{j}")
            key = (location(r.field), int(r.native_id), round(actual, 7))
            if key in requested:
                raise ValueError("Duplicated native observation request")
            requested[key] = [
                getattr(r, f"x{j}"),
                getattr(r, f"y{j}"),
                getattr(r, f"mass{j}"),
                getattr(r, f"area{j}"),
                r.dose_uM,
            ]
    checked = 0
    with h5py.File(path) as h:
        table = h["tracks"]
        pixel = float(np.asarray(h["pxlsize"]).item()) * 1000
        if not np.isclose(pixel, 0.5):
            raise ValueError("Pixel calibration differs")
        chunk = table.chunks[-1]
        for start in range(0, table.shape[1], chunk):
            end = min(start + chunk, table.shape[1])
            t, cell, loc, drug, dose = table[[3, 4, 7, 10, 11], start:end]
            indices = np.flatnonzero(
                (drug == 6) & (dose > 0) & (cell > 0) & np.isfinite(t)
            )
            chosen = []
            rows = []
            for j in indices:
                key = (int(loc[j]), int(cell[j]), round(t[j], 7))
                if key in requested:
                    chosen.append(j)
                    rows.append(requested.pop(key))
            if not chosen:
                continue
            # Only the pre-enrolled first five original observations may be accessed.
            at = np.array(chosen) + start
            observed = np.column_stack(
                [
                    table[channel, at] * scale
                    for channel, scale in [
                        (0, pixel),
                        (1, pixel),
                        (2, 1.0),
                        (5, pixel**2),
                    ]
                ]
                + [dose[chosen]]
            )
            if not np.allclose(observed, rows, rtol=0, atol=1e-8):
                raise ValueError(
                    "Physical area, mass, centroid or concentration changed"
                )
            checked += len(rows)
    if requested or checked != len(physical) * 5:
        raise ValueError("Original early observations missing")
    return {
        "cells": len(physical),
        "checked_observations": checked,
        "original_md5": signature,
        "verified_channels": ["mass_pg", "area_um2", "x_um", "y_um", "dose_uM"],
    }


def audit_york(path, physical):
    channels = ("Position X (µm)", "Position Y (µm)", "Dry Mass (pg)", "Area (µm²)")
    expected = {}
    for cell in physical.itertuples(index=False):
        for i in range(5):
            key = int(cell.native_id), int(cell.origin_frame) + 5 * i
            if key in expected:
                raise ValueError("Duplicate requested York camera frame")
            expected[key] = [
                getattr(cell, f"{name}{i}") for name in ("x", "y", "mass", "area")
            ]
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        next(csv.reader(stream))
        for row in csv.DictReader(stream):
            cell_id = row["Tracking ID"].strip()
            if not cell_id:
                continue
            key = int(cell_id), int(row["Frame"])
            if key not in expected:
                continue
            measured = [float(row[name]) for name in channels]
            if key in seen or not np.allclose(
                measured, expected[key], rtol=0, atol=1e-8
            ):
                raise ValueError(
                    "Original York mass or geometry disagrees with the issued track"
                )
            seen.add(key)
    if seen != expected.keys():
        raise ValueError("Missing original York early observations")
    return len(seen)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("original", type=Path)
    p.add_argument("--site", choices=["Utah", "York"], default="Utah")
    a = p.parse_args()
    roster = pd.read_csv(a.source / "issued.csv", float_precision="round_trip")
    registry = json.loads((a.source / "registry.json").read_text())
    out = {}
    for r in registry["records"]:
        if r["site"] != a.site:
            continue
        if a.site == "York":
            path = a.original / r["path"]
            if digest(path) != r["source_sha256"]:
                raise ValueError("Wrong original York optical export")
            physical = roster[
                (roster.site == "York")
                & (roster.date == r["date"])
                & (roster.field == r["field"])
                & (roster.drug == r["drug"])
            ]
            out[r["path"]] = {
                "cells": len(physical),
                "checked_observations": audit_york(path, physical),
            }
            continue
        physical = roster[(roster.site == "Utah") & (roster.date == r["date"])]
        out[r["source_file"]] = audit_native(
            a.original / r["source_file"], physical, r["source_md5"]
        )
        print(r["source_file"], out[r["source_file"]], flush=True)
    filename = (
        "York_early_geometry_audit.json"
        if a.site == "York"
        else "Utah_early_identity_audit.json"
    )
    (a.source / filename).write_text(
        json.dumps(
            {"issued_sha256": digest(a.source / "issued.csv"), "files": out},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
