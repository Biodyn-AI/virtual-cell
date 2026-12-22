"""Recalculate the USC plate from released cycles, without importing the issuing code.

Read a tar stream containing the release receipts, physical well table, cycle table,
two issued prediction matrices and the original score card. No temporary disk needed.
"""

import csv
import hashlib
import io
import json
import sys
import tarfile
from collections import defaultdict
from statistics import median

import numpy as np


def observed_endpoint(row):
    cycles = [float(row[f"cycle{i}"] or "nan") for i in range(3)]
    valid = [reading for reading in cycles if np.isfinite(reading)]
    return median(valid) if len(valid) >= 2 else np.nan


def plate_errors(rows, errors):
    if len({(r["date"], r["plate"]) for r in rows}) != 1:
        raise ValueError("This audit expects a single held acquisition")
    by_line = defaultdict(list)
    for row, error in zip(rows, errors, strict=True):
        by_line[row["donor"]].append(error)
    return np.mean([np.mean(group, axis=0) for group in by_line.values()], axis=0)


def verify_release(files):
    def digest(name):
        return hashlib.sha256(files[name]).hexdigest()

    def csv_rows(name):
        return list(csv.DictReader(io.StringIO(files[name].decode())))

    seal = json.loads(files["usc_seal.json"])
    release = json.loads(files["local/USC/truth.json"])
    card = json.loads(files["scores.json"])
    if (
        release["joint_sha256"] != digest("usc_seal.json")
        or card["joint_sha256"] != release["joint_sha256"]
    ):
        raise ValueError("Score and observations belong to different releases")
    held_file = "local/USC/held.csv"
    if (
        release["held_sha256"] != digest(held_file)
        or card["physical_truth_sha256"] != release["held_sha256"]
    ):
        raise ValueError("Released observations differ")
    registry = json.loads(files["local/USC/source_registry.json"])
    if seal["local_registry_sha256"] != digest(
        "local/USC/source_registry.json"
    ) or registry["early_sha256"] != digest("local/USC/early.csv"):
        raise ValueError("Physical registry differs")
    rows = [r for r in csv_rows("local/USC/early.csv") if r["role"] == "held"]
    ids = [r["well_id"] for r in rows]
    physical = csv_rows(held_file)
    measured = {r["well_id"]: observed_endpoint(r) for r in physical}
    if (
        len(measured) != len(physical)
        or len(set(ids)) != len(ids)
        or set(measured) != set(ids)
    ):
        raise ValueError("Physical and forecast well registers differ")
    truth = np.array([measured[i] for i in ids])
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups["all"].append(i)
        if row["condition"] == "U6":
            groups["reference_condition"].append(i)
        groups[row["donor"]].append(i)
        groups[row["donor"] + "/" + row["condition"]].append(i)

    summaries = {}
    for path, bank_digest in seal["banks"].items():
        if digest(path) != bank_digest:
            raise ValueError("A frozen prediction matrix differs")
        arm = path.split("/")[0]
        panels = card["panels"][arm]
        if set(panels) != set(groups):
            raise ValueError("A registered comparison is missing")
        with np.load(io.BytesIO(files[path])) as bank:
            if bank["ids"].tolist() != ids:
                raise ValueError("Forecast order differs")
            names, values = bank["names"].tolist(), bank["values"]
        differences = []
        for tag, indices in groups.items():
            idx = [i for i in indices if np.isfinite(truth[i])]
            errors = np.abs(values[idx] - truth[idx, None])
            calculated = plate_errors([rows[i] for i in idx], errors)
            reported = panels[tag]["mae"]
            if set(reported) != set(names) or len(names) != len(reported):
                raise ValueError("An issued competitor is missing from the score")
            differences.extend(np.abs(calculated - [reported[n] for n in names]))
        largest = float(max(differences))
        if not np.isfinite(largest) or largest > 1e-10:
            raise ValueError(f"{arm} maximum score discrepancy {largest}")
        summaries[arm] = {
            "methods": len(names),
            "panels": len(groups),
            "scores": len(differences),
            "max_abs_error": largest,
        }
    return {
        "release": release["joint_sha256"],
        "measured_wells": int(np.isfinite(truth).sum()),
        "arms": summaries,
    }


if __name__ == "__main__":
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|*") as archive:
        members = {
            member.name: archive.extractfile(member).read()
            for member in archive
            if member.isfile()
        }
    print(json.dumps(verify_release(members), indent=2))
