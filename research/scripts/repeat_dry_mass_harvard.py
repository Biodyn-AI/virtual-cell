"""Export the author's processed Harvard trajectories as a separately labeled sensitivity."""

import argparse
import json
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from repeat_dry_mass_source import EARLY_FIELDS, digest, write_csv

SHEETS = {
    1: ("HeLa", "untreated", "none", "baseline_30min"),
    2: ("HeLa", "treated", "thymidine", "thymidine"),
    3: ("HeLa", "treated", "rapamycin", "rapamycin"),
    4: ("HeLa", "untreated", "none", "baseline_15min"),
    6: ("RPE1", "untreated", "none", "baseline_30min"),
}


def colno(cell):
    label = re.match("[A-Z]+", cell.get("r")).group()
    value = 0
    for letter in label:
        value = value * 26 + ord(letter) - ord("A") + 1
    return value


def extract_workbook(path, destination):
    destination.mkdir(parents=True, exist_ok=True)
    records, cal = [], []
    with zipfile.ZipFile(path) as archive:
        strings = [
            "".join(n.itertext())
            for n in ET.fromstring(archive.read("xl/sharedStrings.xml"))
        ]
        for sheet, (line, arm, drug, panel) in SHEETS.items():
            root = ET.fromstring(archive.read(f"xl/worksheets/sheet{sheet}.xml"))
            rows = root.findall(".//{*}row")
            experiments = {
                colno(c): strings[int(c.findtext("{*}v"))]
                for c in rows[1].findall("{*}c")
                if c.get("t") == "s"
                and strings[int(c.findtext("{*}v"))].startswith("Expt")
            }
            names = {
                colno(c): strings[int(c.findtext("{*}v"))]
                for c in rows[0].findall("{*}c")
                if c.get("t") == "s"
            }
            selected, origins = {}, {}
            for row in rows[3:]:
                cells = {colno(c): c for c in row.findall("{*}c")}
                for col, experiment in experiments.items():
                    clock_cell, mass_cell = cells.get(col), cells.get(col + 1)
                    if (
                        clock_cell is None
                        or mass_cell is None
                        or mass_cell.get("t") in {"s", "e"}
                    ):
                        continue
                    if (
                        clock_cell.findtext("{*}v") is None
                        or mass_cell.findtext("{*}v") is None
                    ):
                        continue
                    clock = float(clock_cell.findtext("{*}v"))
                    offset = round(clock - origins.setdefault(col, clock), 7)
                    permitted = offset in {0, 0.5, 1, 1.5, 2}
                    if permitted or (experiment == "Expt #1" and offset == 4):
                        selected.setdefault(col, {})[offset] = float(
                            mass_cell.findtext("{*}v")
                        )
            for col, landmarks in selected.items():
                if any(landmarks.get(k, 0) <= 0 for k in (0, 0.5, 1, 1.5, 2)):
                    continue
                experiment = experiments[col]
                acquisition = f"Harvard_processed/{line}/{panel}/{experiment}"
                track = acquisition + "/" + names[col]
                role = "calibration" if experiment == "Expt #1" else "test"
                record = {
                    "track_id": track,
                    "site": "Harvard_processed",
                    "line": line,
                    "acquisition": acquisition,
                    "date": "",
                    "well": "unreported",
                    "field": "unreported",
                    "lineage": names[col],
                    "arm": arm,
                    "drug": drug,
                    "dose_uM": "",
                    "panel": panel,
                    "role": role,
                    "origin_frame": "",
                }
                for i in range(5):
                    record[f"time{i}"], record[f"mass{i}"] = i / 2, landmarks[i / 2]
                records.append(record)
                if role == "calibration" and landmarks.get(4, 0) > 0:
                    cal.append({"track_id": track, "mass_at_4h": landmarks[4]})
    write_csv(destination / "early.csv", EARLY_FIELDS, records)
    write_csv(destination / "calibration.csv", ["track_id", "mass_at_4h"], cal)
    report = {
        "source": "10.1073/pnas.2002152117 Dataset S1",
        "source_sha256": digest(path),
        "source_level": "processed; complete trajectories filtered and linear interpolants unmarked",
        "split": "Source experiment 1 per line and arm is calibration; original dates unavailable",
        "held_fields_decoded": 0,
        "enrolled": len(records),
        "labeled_calibration": len(cal),
        "early_sha256": digest(destination / "early.csv"),
        "calibration_sha256": digest(destination / "calibration.csv"),
    }
    (destination / "source_registry.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    extract_workbook(args.workbook, args.output)
