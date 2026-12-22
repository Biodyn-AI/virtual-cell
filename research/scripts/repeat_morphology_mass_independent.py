"""Reproduce the two-site mass rankings from issued numbers and original observations."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def verify_rows(source, late, ordered):
    prefix = [row for row in source if row["role"] == "test"]
    expected = [r["track_id"] for r in prefix]
    measured = [r["track_id"] for r in late]
    if len(set(expected)) != len(expected) or len(set(measured)) != len(measured):
        raise ValueError("Repeated original physical track")
    if expected != ordered or expected != measured:
        raise ValueError("Physical cells lost, replaced or reordered")
    return prefix


def aggregate(keys, measurements):
    """Reduce original cells to wells, wells to doses, doses to drugs, drugs to dates."""
    grouped = defaultdict(list)
    for key, values in zip(keys, measurements, strict=True):
        grouped[key].append(values)
    means = {k: np.mean(group, axis=0) for k, group in grouped.items()}
    for _ in range(3):
        grouped = defaultdict(list)
        for key, values in means.items():
            grouped[key[:-1]].append(values)
        means = {k: np.mean(group, axis=0) for k, group in grouped.items()}
    return means


def review(root, source, extra, primary_sha, extra_sha):
    # Check the immutable predictor/outcome inputs before reading their numeric fields.
    main = root / "f32_joint_numeric_seal.json"
    secondary = extra / "f35_joint_numeric_seal.json"
    if sha(main) != primary_sha or sha(secondary) != extra_sha:
        raise ValueError("Wrong authorization digests")
    primary = json.loads(main.read_text())
    extension = json.loads(secondary.read_text())
    late = json.loads((source / "held_receipt.json").read_text())
    checks = [
        (root / "forecasts.npz", primary["files"]["forecasts.npz"]),
        (extra / "additional.npz", extension["files"]["additional.npz"]),
        (source / "issued.csv", primary["issued_sha256"]),
        (source / "registry.json", primary["source_registry_sha256"]),
        (source / "held_outcomes.csv", late["outcomes_sha256"]),
    ]
    if extension["primary_joint_numeric_sha256"] != primary_sha or any(
        sha(path) != expected for path, expected in checks
    ):
        raise ValueError("Published membership or source checksum differs")
    observed = read_rows(source / "held_outcomes.csv")
    with np.load(checks[0][0]) as first, np.load(checks[1][0]) as second:
        ids = first["ids"].tolist()
        if second["ids"].tolist() != ids:
            raise ValueError("Unequal family rosters")
        rows = verify_rows(read_rows(source / "issued.csv"), observed, ids)
        mass2 = np.array([float(row["mass4"]) for row in rows])
        one = first["values"]
        np.testing.assert_allclose(first["mass8"], mass2[:, None] * np.exp2(one))
        values = np.column_stack((one, second["values"]))
        names = first["names"].tolist() + ["F35/" + n for n in second["names"]]
    mass8 = np.array(
        [float(row["mass8"]) if row["mass8"] else np.nan for row in observed]
    )
    keys = [(r["site"], r["date"], r["drug"], r["dose_uM"], r["well"]) for r in rows]
    reports = {}
    for number, path, width in [(32, root, one.shape[1]), (35, extra, len(names))]:
        panels = json.loads((path / "scores.json").read_text())["panels"]
        verified = {}
        for key, panel in panels.items():
            site, drug = key.split("/")
            idx = [
                i
                for i, k in enumerate(keys)
                if k[0] == site and drug in ("all", k[2]) and np.isfinite(mass8[i])
            ]
            expected = abs(
                values[idx, :width] - np.log2(mass8[idx] / mass2[idx])[:, None]
            )
            expected_pg = abs(
                mass2[idx, None] * np.exp2(values[idx, :width]) - mass8[idx, None]
            )
            g = [keys[i] for i in idx]
            grouped = aggregate(g, expected)
            grouped_pg = aggregate(g, expected_pg)
            if len(idx) != panel["observed"] or len(grouped) != panel["date_count"]:
                raise ValueError("Reported physical sample size differs")
            for (_, date), measured in grouped.items():
                stated = [panel["date_mae"][date][name] for name in names[:width]]
                np.testing.assert_allclose(measured, stated, atol=1e-12, rtol=1e-12)
            pg = np.mean(list(grouped_pg.values()), axis=0)
            stated_pg = [panel["pg_mae"][name] for name in names[:width]]
            np.testing.assert_allclose(pg, stated_pg, atol=1e-10, rtol=1e-12)
            scores = np.mean(list(grouped.values()), axis=0)
            avg = dict(panel["ranking"])
            np.testing.assert_allclose(
                scores, [avg[name] for name in names[:width]], atol=1e-12
            )
            verified[key] = {
                "observed": len(idx),
                "dates": len(grouped),
                "methods": width,
            }
        reports[str(number)] = verified
    return {
        "source_sha256": checks[-1][1],
        "issued_cells": len(rows),
        "verified": reports,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "source", "extra"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("primary_sha")
    parser.add_argument("extra_sha")
    args = parser.parse_args()
    print(json.dumps(review(**vars(args)), indent=2, sort_keys=True))
