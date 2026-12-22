"""Join only the source-stage roster represented by the completed original projections."""

import argparse
import csv
import gzip
import json
from pathlib import Path

from repeat_dry_mass_source import digest
from repeat_morphology_mass_source import write_table


def collect(source, stage):
    expected_role = "test" if stage == "held" else "calibration"
    with (source / "issued.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["role"] == expected_role]
    registry = json.loads((source / "registry.json").read_text())
    stems = {
        "York",
        *[
            Path(r["source_file"]).stem
            for r in registry["records"]
            if r["site"] == "Utah" and r["role"] == expected_role
        ],
    }
    parts = {
        p.name.removesuffix(".json.gz"): p for p in (source / stage).glob("*.json.gz")
    }
    if set(parts) != stems:
        raise ValueError(
            "Stage must cover exactly both laboratories and every eligible acquisition"
        )
    values = {}
    for p in parts.values():
        with gzip.open(p, "rt") as stream:
            for r in json.load(stream)["late"]:
                if r["track_id"] in values:
                    raise ValueError("Repeated physical outcome")
                values[r["track_id"]] = r
    if set(values) != {r["track_id"] for r in rows}:
        raise ValueError("Physical enrollment and outcome roster disagree")
    out = source / f"{stage}_outcomes.csv"
    write_table(
        out,
        ["track_id", "mass8", "field_imaged", "after_field_end"],
        [values[r["track_id"]] for r in rows],
    )
    receipt = {
        "role": expected_role,
        "records": len(rows),
        "observed": sum(r["mass8"] is not None for r in values.values()),
        "source_registry_sha256": digest(source / "registry.json"),
        "enrollment_sha256": digest(source / "enrollment.json"),
        "files": {k: digest(p) for k, p in parts.items()},
        "outcomes_sha256": digest(out),
    }
    (source / f"{stage}_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("stage", choices=["calibration", "held"])
    a = p.parse_args()
    collect(a.source, a.stage)
