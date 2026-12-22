"""Read basal oxygen-consumption wells and separately registered calibration responses."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def date_roles(dates):
    ordered = sorted(set(dates))
    if len(ordered) < 2:
        raise ValueError("Need physically separate calibration and test dates")
    n = math.ceil(len(ordered) / 5)
    return {date: "calibration" if i < n else "held" for i, date in enumerate(ordered)}


def response_rows(observations, ids, cycles, with_cycles=False):
    rows = []
    for ident in ids:
        record = observations.get(ident, {})
        measured = [
            record[k] for k in cycles if k in record and math.isfinite(record[k])
        ]
        rows.append(
            {
                "well_id": ident,
                "response": (
                    statistics.median(measured)
                    if len(measured) == len(cycles)
                    else float("nan")
                ),
                "available_cycle_median": (
                    statistics.median(measured) if measured else float("nan")
                ),
                "measured_cycles": len(measured),
            }
        )
        if with_cycles:
            rows[-1].update(
                {f"cycle{i}": record.get(k, float("nan")) for i, k in enumerate(cycles)}
            )
    return rows


def munich_read(stream, roles, stage, seal=None):
    if stage == "held" and not seal:
        raise ValueError("A complete cross-laboratory numerical freeze is required")
    early = defaultdict(dict)
    late = defaultdict(dict)
    meta = {}
    for row in csv.DictReader(stream, delimiter="\t"):
        plate = row["plate_id"]
        date = plate.split("_")[0]
        role = roles[date]
        key = "Munich/" + plate + "/" + row["well"]
        cycle = int(row["time"])
        # Guard by original treatment and cycle BEFORE accessing the OCR field. The
        # cell_n column is an end-of-assay cell count and never enters a forecast.
        if (
            row["Interval"] == "Int1"
            and row["Treat"] == "Initial"
            and cycle in (1, 2, 3)
        ):
            values = early[key]
            metadata = {
                "well_id": key,
                "lab": "Munich",
                "plate": plate,
                "date": date,
                "well": row["well"],
                "donor": row["Cell_line"],
                "culture": row["cell_culture"],
                "condition": "untreated_as_reported",
                "role": role,
            }
            if meta.setdefault(key, metadata) != metadata:
                raise ValueError("Conflicting physical well identities")
        elif (
            row["Interval"] == "Int2"
            and row["Treat"] == "OLIGOMYCIN"
            and cycle in (4, 5, 6)
            and role == ("held" if stage == "held" else "calibration")
        ):
            values = late[key]
        else:
            continue
        if cycle in values:
            raise ValueError("Multiple readings for the same instrument cycle")
        try:
            values[cycle] = float(row["OCR"])
        except ValueError:
            if row["OCR"] not in ("", "NA", "NaN"):
                raise
            values[cycle] = float("nan")
    roster = []
    for key in sorted(early):
        v = early[key]
        if all(j in v and math.isfinite(v[j]) for j in (1, 2, 3)):
            roster.append(
                {**meta[key], **{"basal" + str(j - 1): v[j] for j in (1, 2, 3)}}
            )
    eligible = [
        r["well_id"]
        for r in roster
        if r["role"] == ("held" if stage == "held" else "calibration")
    ]
    return roster, response_rows(
        late, eligible, (4, 5, 6), stage == "calibration_cycles"
    )


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_table(path, records):
    if not records:
        raise ValueError("Empty scientific roster")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def verify_joint(root):
    path = root / "joint_seal.json"
    rec = json.loads(path.read_text())
    if set(rec["forecast_banks_sha256"]) != {"Munich", "Columbia"}:
        raise ValueError("Required independent labs absent")
    for lab, (name, h) in rec["forecast_banks_sha256"].items():
        if (
            sha(root / name) != h
            or sha(root / lab / "source_registry.json")
            != rec["source_registry_sha256"][lab]
        ):
            raise ValueError("Forecast or source registry changed")
    return sha(path)


def project_munich(root, stage):
    source = root / "source/Munich"
    out = root / "Munich"
    out.mkdir(exist_ok=True)
    file = source / "pone.0199938.s004.txt"
    original = json.loads((source / "raw_sha256.json").read_text())
    if original[file.name] != sha(file):
        raise ValueError("Changed original raw oxygen data")
    with file.open() as stream:
        dates = {
            r["plate_id"].split("_")[0] for r in csv.DictReader(stream, delimiter="\t")
        }
    if any(len(d) != 8 or not d.isdigit() for d in dates):
        raise ValueError("Invalid acquisition chronology")
    calendar = date_roles(dates)
    token = verify_joint(root) if stage == "held" else None
    with file.open() as stream:
        roster, observations = munich_read(stream, calendar, stage, token)
    if stage == "early":
        write_table(out / "early.csv", roster)
        write_table(out / "calibration.csv", observations)
        record = {
            "original_sha256": original,
            "dates": calendar,
            "observed_early_wells": len(roster),
            "measurable_calibration": sum(
                math.isfinite(x["response"]) for x in observations
            ),
            "held_early_wells": sum(x["role"] == "held" for x in roster),
            "early_sha256": sha(out / "early.csv"),
            "calibration_sha256": sha(out / "calibration.csv"),
            "elapsed_clock": "instrument cycle index only in supplied public raw table",
        }
        (out / "source_registry.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n"
        )
    elif stage == "calibration_cycles":
        write_table(out / "calibration_cycles.csv", observations)
    else:
        write_table(out / "held.csv", observations)
        (out / "truth.json").write_text(
            json.dumps({"joint_sha256": token, "held_sha256": sha(out / "held.csv")})
            + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=("early", "held", "calibration_cycles"))
    a = p.parse_args()
    project_munich(a.root, a.stage)
