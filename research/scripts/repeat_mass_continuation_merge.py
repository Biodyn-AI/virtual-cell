"""Verify native eight-hour risk sets, then store one common prefix table per cohort."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from repeat_dry_mass_source import digest


def merge(folder, prior, mode):
    out = folder / "source"
    reg = json.loads((folder / "source_registration.json").read_text())
    files = reg["files"]
    for key in ("calibration_outcomes.csv", "held_outcomes.csv"):
        if [v for k, v in files.items() if k.endswith("/" + key)] != [
            digest(prior / key)
        ]:
            raise ValueError("Historical decision cohort changed")
    roles = ["test"] if mode == "held" else ["calibration", "test"]
    keep = {}
    for role in roles:
        shards = out / (mode + "_" + role)
        jobs = (shards / "jobs.txt").read_text().splitlines()
        rows = []
        for name in jobs:
            with gzip.open(shards / (name + ".json.gz"), "rt") as f:
                rows.extend(json.load(f))
        rows.sort(key=lambda r: r["id"])
        keys = [r["id"] for r in rows]
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate calibration or receiving decision")
        if mode == "held":
            with (out / "early.csv").open() as f:
                issued = [r["id"] for r in csv.DictReader(f)]
            if keys != issued:
                raise ValueError("Later physical population differs")
            path = out / "held.csv"
        else:
            original = prior / (
                "held_outcomes.csv" if role == "test" else "calibration_outcomes.csv"
            )
            with original.open() as f:
                expected = {
                    r["track_id"]: float(r["mass8"])
                    for r in csv.DictReader(f)
                    if r["mass8"]
                }
            at8 = {r["track_id"]: r["mass4"] for r in rows if r["landmark"] == 8}
            if set(at8) != set(expected) or any(
                abs(v - expected[k]) > 1e-8 for k, v in at8.items()
            ):
                raise ValueError("Original eight-hour risk set or mass differs")
            if role == "test" and any(
                r["landmark"] != 8
                or {"original", "position", "field_imaged"} & r.keys()
                for r in rows
            ):
                raise ValueError("Receiving outcomes in early projection")
            path = out / ("early.csv" if role == "test" else "calibration.csv")
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        keep[path.name] = {
            "sha256": digest(path),
            "decisions": len(rows),
            "shards": {name: digest(shards / (name + ".json.gz")) for name in jobs},
        }
    keep["source_registration_sha256"] = digest(folder / "source_registration.json")
    if mode == "held":
        keep["numeric_issue_sha256"] = digest(folder / "f44_joint_numeric_seal.json")
    (out / (mode + "_receipt.json")).write_text(
        json.dumps(keep, indent=2, sort_keys=True) + "\n"
    )
    print(
        {k: v["decisions"] for k, v in keep.items() if isinstance(v, dict)}, flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("mode", choices=("early", "held"))
    merge(**vars(p.parse_args()))
