"""Mask native multicenter GR measurements by position on each exact dose grid."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

SITES = {"Center 2": "Broad", "Center 3": "DToxS", "Center 5": "NeuroLINCS"}
COUNTS = {"Broad": (40, 32), "DToxS": (80, 64), "NeuroLINCS": (120, 92)}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def dose_is_held(i, n):
    return 0 < i < n - 1 and i % 2 == 1


def masked_projection(row, held):
    control = {
        "time0": float(row["cell_count__time0"]),
        "control": float(row["cell_count__ctrl"]),
    }
    if not held:
        control.update(gr=float(row["GRvalue"]), count=float(row["cell_count"]))
    return control


def source_rows(stage, outputs=False):
    raw = stage / "source_sealed"
    measures = read_csv(raw / "grvalues_merged.csv")
    fits = read_csv(raw / "gr_metric_merged_centres.csv")
    anchor, targets = [], []
    for center, site in SITES.items():
        labels = defaultdict(list)
        for fit in fits:
            if fit["center"] == center:
                if fit["timepoint"] != "72":
                    raise ValueError(f"{site} has a different end time")
                labels[fit["agent"]].append(fit["replicate"])
        by_drug = defaultdict(list)
        for source_row, row in enumerate(measures, start=1):
            if row["center"] == center:
                by_drug[row["agent"]].append((source_row, row))
        if len(by_drug) != 8 or by_drug.keys() != labels.keys():
            raise ValueError(f"Unmatched source panel at {site}")
        for drug, rows in sorted(by_drug.items()):
            # The deposited ordering restarts the complete ordered grid for each
            # 72h series. Verify every block against the separately named fits.
            doses = sorted({float(r["concentration"]) for _, r in rows})
            n = len(doses)
            if len(rows) != n * len(labels[drug]) or len(set(labels[drug])) != len(
                labels[drug]
            ):
                raise ValueError("Dose and recorded series disagree")
            for rep, source_label in enumerate(labels[drug]):
                block = rows[rep * n : (rep + 1) * n]
                if [float(r["concentration"]) for _, r in block] != doses or doses[
                    0
                ] <= 0:
                    raise ValueError(f"Incorrect dose ordering for {site} {drug}")
                # Some treatments straddle control batches. Keep each deposited denominator.
                for i, (source_row, row) in enumerate(block):
                    held = dose_is_held(i, n)
                    record = {
                        "site": site,
                        "repeat": f"series{rep + 1}",
                        "source_repeat": source_label,
                        "line": "MCF10A-GM",
                        "drug": drug,
                        "dose": doses[i],
                        "source_dose": row["concentration"],
                        "source_row": source_row,
                        **masked_projection(row, held and not outputs),
                    }
                    (targets if held else anchor).append(record)
    for site, count in COUNTS.items():
        if (
            tuple(sum(v["site"] == site for v in group) for group in (anchor, targets))
            != count
        ):
            raise ValueError(f"Original panel coverage changed at {site}")
    return anchor, targets


def project(stage):
    calibration, targets = source_rows(stage)
    write_csv(stage / "calibration.csv", calibration)
    write_csv(stage / "targets.csv", targets)


def register(stage):
    files = [
        stage / name
        for name in (
            "source_sealed/grvalues_merged.csv",
            "source_sealed/gr_metric_merged_centres.csv",
            "source_metadata/github_design.json",
            "source_metadata/synapse_replicate_catalogue.json",
            "frozen_acquisition_plan.md",
            "calibration.csv",
            "targets.csv",
            "donor.csv",
            "donor_provenance.csv",
            "donor_audit.json",
        )
    ]
    donor = json.loads((stage / "donor_audit.json").read_text())
    files.extend(stage / "donor_sources" / filename for filename in donor["sources"])
    output = {
        "family": 22,
        "coverage": {
            site: {"calibration": n[0], "held": n[1]} for site, n in COUNTS.items()
        },
        "point_ids": "original 1-based data-row numbers in grvalues_merged.csv",
        "files": {str(p.relative_to(stage)): sha(p) for p in files},
    }
    path = stage / "frozen_source_registry.json"
    frozen = json.dumps(output, indent=2) + "\n"
    if path.exists() and path.read_text() != frozen:
        raise ValueError("Registered acquisition or projection changed")
    path.write_text(frozen)
    print("Source registry", sha(path))


def validate_forecasts(bank, expected_ids, nominee):
    import numpy as np

    keys = bank["source_row"].tolist()
    names = bank["names"].tolist()
    if len(keys) != len(set(keys)) or set(keys) != expected_ids:
        raise ValueError(
            "Held 72-hour receiving roster disagrees with registered intake"
        )
    if len(names) < 2 or len(set(names)) != len(names) or nominee not in names:
        raise ValueError("Missing or repeated method in the complete forecast field")
    for field in ("values", "counts"):
        array = bank[field]
        if array.shape != (len(names), len(keys)) or not np.isfinite(array).all():
            raise ValueError(f"{field} matrix incomplete")
        if field == "counts" and np.any(array < 0):
            raise ValueError("Negative predicted count")


def release(stage, run):
    import numpy as np

    registry = stage / "frozen_source_registry.json"
    seal_path = run / "f22_joint_numeric_seal.json"
    seal = json.loads(seal_path.read_text())
    if sha(registry) != seal["source_registry_sha256"]:
        raise ValueError("Acquisition registry changed")
    for root, assets in (
        (stage, json.loads(registry.read_text())["files"]),
        (run, seal["files"]),
    ):
        for name, digest in assets.items():
            path = (root / name).resolve()
            if not path.is_relative_to(root.resolve()) or sha(path) != digest:
                raise ValueError(f"Sealed {name} has changed")
    point = seal["forecast"]
    if point not in seal["files"]:
        raise ValueError("Numeric forecast is unpinned")
    targets = read_csv(stage / "targets.csv")
    if {r["site"] for r in targets} != set(COUNTS):
        raise ValueError("Missing receiving laboratory")
    ids = {int(r["source_row"]) for r in targets}
    with np.load(run / point, allow_pickle=False) as bank:
        validate_forecasts(bank, ids, seal["nominee"])
    _, outcomes = source_rows(stage, outputs=True)
    for row, expected in zip(outcomes, targets, strict=True):
        if any(str(row[k]) != v for k, v in expected.items()):
            raise ValueError("Held source row changed identity between clocks")
    dest = stage / "held_outcomes.csv"
    write_csv(dest, outcomes)
    receipt = {
        "family": 22,
        "rows": len(outcomes),
        "nominee": seal["nominee"],
        "joint_forecast_sha256": sha(seal_path),
        "source_registry_sha256": sha(registry),
        "held_outcomes_sha256": sha(dest),
    }
    (stage / "f22_physical_release.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--register", action="store_true")
    mode.add_argument("--release", type=Path)
    args = parser.parse_args()
    if args.register:
        register(args.stage)
    elif args.release:
        release(args.stage, args.release)
    else:
        project(args.stage)
