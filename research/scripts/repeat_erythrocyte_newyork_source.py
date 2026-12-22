"""Decode only authorized weekly supernatant chemistry cells in the original New York workbook."""

import argparse
import csv
import json
import math
import re
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from repeat_erythrocyte_storage_source import check_forecast, digest, save_csv

ROW = {"glucose": (5, "D-Glucose"), "lactate": (7, "Lactate")}
ORIGINAL = "22b9665503f91c742827fef5a32dd650599d7d2240eba7abcc7c851c22a2922e"


def extract(path, weeks):
    """The source decoder converts numeric measurements only for the requested clock(s)."""
    with zipfile.ZipFile(path) as book:
        tree = ET.fromstring(book.read("xl/workbook.xml"))
        sheet = tree.findall(".//{*}sheet")
        if len(sheet) != 1 or sheet[0].get("name") != "Summary":
            raise ValueError("Unexpected original workbook schema")
        strings = []
        if "xl/sharedStrings.xml" in book.namelist():
            strings = [
                "".join(t.text or "" for t in s.findall(".//{*}t"))
                for s in ET.fromstring(book.read("xl/sharedStrings.xml")).findall(
                    "{*}si"
                )
            ]
        cells = {
            c.get("r"): c
            for c in ET.fromstring(book.read("xl/worksheets/sheet1.xml")).findall(
                ".//{*}c"
            )
        }

    def read(address):
        cell = cells.get(address)
        if cell is None:
            return None
        raw = cell.findtext("{*}v")
        if cell.get("t") == "s":
            return strings[int(raw)]
        if cell.get("t") == "inlineStr":
            return "".join(t.text or "" for t in cell.findall(".//{*}t"))
        return raw

    for row, label in ROW.values():
        if read("A" + str(row)) != label or read("B" + str(row)) != "uM":
            raise ValueError(
                "Expected absolute supernatant concentration in micromolar"
            )
    donor_week = {}
    projected = {}
    for address in cells:
        col = re.fullmatch(r"([A-Z]+)2", address)
        if not col:
            continue
        header = read(address)
        field = re.fullmatch(r"Vol (\d+) - (\d+) Week Sup", str(header))
        if not field:
            continue
        donor, week = field[1], int(field[2])
        unit = (donor, week)
        donor_week.setdefault(unit, []).append(col[1])
        projected.setdefault(donor, {})
    for (donor, week), columns in donor_week.items():
        # An original duplicated label cannot identify which aliquot to use.
        # It excludes only that clock and leaves unambiguous later clocks intact.
        if week not in weeks or len(columns) != 1:
            continue
        column = columns[0]
        values = {}
        for analyte, (row, _) in ROW.items():
            raw = read(column + str(row))
            # Empty cells or the investigator's non-numeric missing notation
            # retain the issued biological donor in the endpoint denominator.
            if raw is None or str(raw).strip() in ("", "NA", "N/A", "#N/A", "ND"):
                values[analyte] = None
            else:
                value = float(raw) / 1000
                if not math.isfinite(value) or value < 0:
                    raise ValueError("Invalid native molarity")
                values[analyte] = value
        projected[donor][week] = values
    return projected


def main(source, model, mode, auth=None):
    orig = source / "native/JCI133530.sdt2.xlsx"
    if digest(orig) != ORIGINAL:
        raise ValueError("Different original New York donor workbook")
    reg = json.loads((source / "source_registry.json").read_text())
    for name, h in reg["files_relative_to_analyses"].items():
        if digest(source.parent / name) != h:
            raise ValueError("Different registration member " + name)
    if mode == "early":
        n = extract(orig, (1, 2))
        rows = []
        missing = {}
        for donor in sorted(n, key=int):
            v = n[donor]
            if any((v.get(w, {}).get(a) or 0) <= 0 for w in (1, 2) for a in ROW):
                missing[donor] = "One or more missing nonpositive week 1 or 2 analytes"
                continue
            row = {
                "id": "NewYork/Vol" + donor,
                "site": "NewYork",
                "unit": "Vol" + donor,
                "sex": "Men",
                "hct1": 0.6,
                "hct2": 0.6,
                "day1": 7,
                "day2": 14,
                "requested_day": 21,
            }
            for w in (1, 2):
                for analyte in ROW:
                    row[f"{analyte}{w}"] = v[w][analyte]
            rows.append(row)
        save_csv(source / "early.csv", rows)
        output = {
            "native_sha256": ORIGINAL,
            "source_registry_sha256": digest(source / "source_registry.json"),
            "early_sha256": digest(source / "early.csv"),
            "original_volunteer_identifiers": len(n),
            "issued": len(rows),
            "predecision_not_eligible": missing,
            "missing_reported_hct": len(rows),
            "clocks_days": [7, 14, 21],
        }
        (source / "early_receipt.json").write_text(
            json.dumps(output, indent=2, sort_keys=True) + "\n"
        )
        print(output)
        return
    seal = model / "joint_seal.json"
    if not auth or digest(seal) != auth:
        raise ValueError("Missing authentic New York forecast seal")
    issue = json.loads(seal.read_text())
    if (
        issue["early_sha256"] != digest(source / "early.csv")
        or issue["source_registry_sha256"] != digest(source / "source_registry.json")
        or issue["nominee"] != reg["nominee"]
    ):
        raise ValueError("Wrong source roster or historical nominee")
    for name, checksum in issue["files"].items():
        if digest(model / name) != checksum:
            raise ValueError("Different numeric issue " + name)
    with (source / "early.csv").open() as f:
        early = list(csv.DictReader(f))
    with np.load(model / issue["forecast"], allow_pickle=False) as z:
        check_forecast(z, [r["id"] for r in early], issue["nominee"])
    if (source / "held_receipt.json").exists():
        raise FileExistsError("Physical release already issued")
    n = extract(orig, (3,))
    rows = []
    for row in early:
        values = n[row["unit"].removeprefix("Vol")].get(3, {})
        rows.append(
            {
                "id": row["id"],
                "site": row["site"],
                "unit": row["unit"],
                "glucose3": values.get("glucose"),
                "lactate3": values.get("lactate"),
            }
        )
    save_csv(source / "held.csv", rows)
    out = {
        "issued": datetime.now(UTC).isoformat(),
        "joint_sha256": auth,
        "held_sha256": digest(source / "held.csv"),
        "original_sha256": ORIGINAL,
        "issued_donors": len(rows),
    }
    (source / "held_receipt.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("mode", choices=("early", "release"))
    cli.add_argument("--auth")
    main(**vars(cli.parse_args()))
