"""Bind the source enrollment and all numeric predictions before opening either test site."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from repeat_dry_mass_source import digest
from repeat_morphology_mass_source import FIELDS, write_table


def aggregate(root):
    registry = json.loads((root / "registry.json").read_text())
    stems = {
        "York",
        *[
            Path(r["source_file"]).stem
            for r in registry["records"]
            if r["site"] == "Utah"
        ],
    }
    parts = {
        p.name.removesuffix(".json.gz"): p for p in (root / "early").glob("*.json.gz")
    }
    if set(parts) != stems:
        raise ValueError("Both original labs and six native Utah records required")
    rows = []
    wells = []
    for name, p in sorted(parts.items()):
        with gzip.open(p, "rt") as f:
            r = json.load(f)
        rows += r["rows"]
        wells += r["wells"]
    if len({r["track_id"] for r in rows}) != len(rows) or sum(
        w["issued"] for w in wells
    ) != len(rows):
        raise ValueError("Physical enrollment duplicated or incomplete")
    for group in ("calibration", "test"):
        if {r["site"] for r in rows if r["role"] == group} != {"York", "Utah"}:
            raise ValueError("Both laboratories required in each physical split")
    write_table(root / "issued.csv", FIELDS, sorted(rows, key=lambda r: r["track_id"]))
    write_table(
        root / "physical_wells.csv",
        ["site", "date", "well", "eligible", "issued"],
        sorted(wells, key=lambda r: (r["site"], r["date"], r["well"])),
    )
    output = {
        "source_registry_sha256": digest(root / "registry.json"),
        "issued_sha256": digest(root / "issued.csv"),
        "physical_wells_sha256": digest(root / "physical_wells.csv"),
        "source_part_sha256": {n: digest(p) for n, p in parts.items()},
        "cells": len(rows),
        "physical_wells": len(wells),
        "eligible": sum(w["eligible"] for w in wells),
    }
    path = root / "enrollment.json"
    payload = json.dumps(output, indent=2, sort_keys=True) + "\n"
    if path.exists() and path.read_text() != payload:
        raise ValueError("Source enrollment changed")
    path.write_text(payload)


def authorized_enrollment(registry, issued, enrollment):
    if not enrollment or enrollment.name != "enrollment.json":
        raise ValueError(
            "Both original source rosters must be bound before calibration"
        )
    saved = json.loads(enrollment.read_text())
    if saved["source_registry_sha256"] != digest(registry) or saved[
        "issued_sha256"
    ] != digest(issued):
        raise ValueError("Calibration roster differs from its frozen enrollment")


def check(expected, ids, names, changes, masses, nominee, early):
    if (
        ids != expected
        or len(ids) != len(set(ids))
        or len(names) < 2
        or len(set(names)) != len(names)
        or nominee not in names
    ):
        raise ValueError("Unbound physical roster or comparison field")
    if (
        changes.shape != (len(ids), len(names))
        or masses.shape != changes.shape
        or not np.isfinite(changes).all()
        or not np.isfinite(masses).all()
        or not (masses > 0).all()
    ):
        raise ValueError("Incomplete physical predictions")
    if not np.allclose(masses, early[:, None] * np.exp2(changes), rtol=1e-8, atol=1e-8):
        raise ValueError("Forecast mass does not reproduce forecast growth")


def validate(seal_path, registry, issued, authorized):
    if (
        not seal_path
        or seal_path.name != "f32_joint_numeric_seal.json"
        or digest(seal_path) != authorized
    ):
        raise ValueError(
            "Authorized joint numeric receipt required for both held sites"
        )
    seal = json.loads(seal_path.read_text())
    if (
        seal["family"] != 32
        or set(seal["sites"]) != {"York", "Utah"}
        or seal["source_registry_sha256"] != digest(registry)
        or seal["issued_sha256"] != digest(issued)
    ):
        raise ValueError("Source and predictor receipts disagree")
    for name, value in seal["files"].items():
        p = (seal_path.parent / name).resolve()
        if not p.is_relative_to(seal_path.parent.resolve()) or digest(p) != value:
            raise ValueError(f"Unverified model file {name}")
    if seal["forecast"] not in seal["files"]:
        raise ValueError("Joint numeric bank must be pinned")
    with issued.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["role"] == "test"]
    if {r["site"] for r in rows} != {"York", "Utah"}:
        raise ValueError("Missing laboratory in original roster")
    with np.load(seal_path.parent / seal["forecast"], allow_pickle=False) as b:
        check(
            [r["track_id"] for r in rows],
            b["ids"].tolist(),
            b["names"].tolist(),
            b["values"],
            b["mass8"],
            seal["nominee"],
            np.array([float(r["mass4"]) for r in rows]),
        )
    return seal


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    a = p.parse_args()
    aggregate(a.source)
