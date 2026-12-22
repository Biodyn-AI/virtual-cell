"""Issue early donor hemograms and authenticate the two-site MCV forecast before decoding."""

import argparse
import csv
import io
import json
import math
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from repeat_erythrocyte_storage_source import digest, save_csv

FIELDS = ("hct", "hgb", "mch", "mchc", "mcv", "rbc")
MEN_HEADERS = dict(zip(FIELDS, (2, 21, 40, 59, 78, 97), strict=True))
WOMEN_HEADERS = dict(zip(FIELDS, (2, 23, 44, 64, 84, 104), strict=True))
NATIVE = {
    "native/Krakow.zip": "81501d80950a0829e6758faa7bfd752fad42606739cf59b9e4b65af9babac14f",
    "native/Berlin.xlsx": "3b69c871ca5ff844ecea30fdabc7bfe25933adbad810ed56babb9686b30f7884",
    "native/Iceland_development.xlsx": "58105120d68fba11ffa4829955fa1228aabe409b94edace0c39240eb7b03a2d0",
}


def polish_row(sex, field, week):
    if sex == "Men":
        row = MEN_HEADERS[field] + 1 + (week - 1) * 2
        return row, row + 1
    # In the women's worksheet SD and mean each occupy a contiguous block.
    row = WOMEN_HEADERS[field] + (2 if field in ("hct", "hgb") else 1) + week - 1
    return row, row + 9


def physical_units(site, field, value):
    if value is None:
        return None
    scale = 1.0
    if site == "Krakow" and field == "hct":
        scale = 100.0
    if site == "Iceland" and field in ("hgb", "mchc"):
        scale = 10.0
    converted = float(value) / scale
    if not math.isfinite(converted) or converted < 0:
        raise ValueError(f"Invalid native {site} {field}")
    return converted


def check_forecast(bank, ids, nominee):
    names = bank["names"].tolist()
    values = bank["values"]
    if (
        bank["ids"].tolist() != ids
        or len(set(ids)) != len(ids)
        or len(names) < 2
        or len(set(names)) != len(names)
        or nominee not in names
        or values.shape != (len(names), len(ids))
        or not np.isfinite(values).all()
        or np.any(values <= 0)
    ):
        raise ValueError("Invalid joint two-center volume forecast")


def krakow(source, held):
    with zipfile.ZipFile(source / "native/Krakow.zip") as archive:
        book = load_workbook(
            io.BytesIO(archive.read("Data for Figure 4 B-G- Morphology.xlsx")),
            data_only=True,
        )
    for sex, headers in (("Men", MEN_HEADERS), ("Women", WOMEN_HEADERS)):
        sheet = book[sex]
        for col in range(3, 15):
            donor = sheet.cell(2, col).value
            record = {
                "id": f"Krakow/{sex}/{donor}",
                "site": "Krakow",
                "unit": str(donor),
                "medium": "SAGM",
                "cohort": "documented",
            }
            for week in (3,) if held else (1, 2):
                record[f"day{week}"] = (week - 1) * 7
                for field in ("mcv",) if held else FIELDS:
                    if sheet.cell(headers[field], col).value != donor:
                        raise ValueError("Polish block donor identity differs")
                    mean, sd = polish_row(sex, field, week)
                    if sheet.cell(mean, 1 if sex == "Men" else 2).value != week:
                        raise ValueError("Polish block time differs")
                    record[f"{field}{week}"] = physical_units(
                        "Krakow", field, sheet.cell(mean, col).value
                    )
                    record[f"{field}{week}_sd"] = physical_units(
                        "Krakow", field, sheet.cell(sd, col).value
                    )
            yield record


def berlin(source, held):
    sheet = load_workbook(source / "native/Berlin.xlsx", data_only=True)["I-Data"]
    columns = {str(c.value).strip().lower(): c.column for c in sheet[1] if c.value}
    roster = {}
    # Only metadata are used to index rows; no quality-based selection at any future week.
    for index in range(2, sheet.max_row + 1):
        donor, week = sheet.cell(index, 3).value, sheet.cell(index, 2).value
        if (
            not isinstance(donor, str)
            or not donor.startswith("S")
            or not donor[1:].isdigit()
        ):
            continue
        if sheet.cell(index, 1).value != f"{donor}T{week}":
            raise ValueError("Berlin sample does not identify this donor and week")
        key = donor, week
        if key in roster:
            raise ValueError("Repeated Berlin donor and sample")
        roster[key] = index
    donors = sorted({donor for donor, _ in roster}, key=lambda name: int(name[1:]))
    if donors != [f"S{i}" for i in range(1, 25)] or {
        w for d, w in roster if d == "S24"
    } != {0, 1, 2}:
        raise ValueError("Changed Berlin roster")
    for donor in donors:
        record = {
            "id": f"Berlin/{donor}",
            "site": "Berlin",
            "unit": donor,
            "medium": "PAGGS-M",
            "cohort": "unverified_S24" if donor == "S24" else "documented",
        }
        for week in (3,) if held else (1, 2):
            record[f"day{week}"] = 7 * (week - 1)
            index = roster.get((donor, week - 1))
            for field in ("mcv",) if held else FIELDS:
                value = (
                    sheet.cell(index, columns[field]).value
                    if index is not None
                    else None
                )
                record[f"{field}{week}"] = physical_units("Berlin", field, value)
                record[f"{field}{week}_sd"] = None
        yield record


def iceland(source):
    sheet = load_workbook(source / "native/Iceland_development.xlsx", data_only=True)[
        "assay"
    ]
    fields = (
        "hematocrit",
        "hemoglobin concentration",
        "mean cell hemoglobin",
        "mean cell hemoglobin concentration",
        "mean cell volume",
        "RBC count",
    )
    for col, field, unit in zip(
        (4, 5, 8, 9, 10, 11),
        fields,
        ("L/L", "g/L", "pg", "g/L", "fL", "10e12/L"),
        strict=True,
    ):
        if (sheet.cell(1, col).value.strip(), sheet.cell(2, col).value.strip()) != (
            field,
            unit,
        ):
            raise ValueError(f"Changed Icelandic field {field}")
    if sheet["A3"].value != "4 degrees C" or sheet["A27"].value == "4 degrees C":
        raise ValueError("Changed Icelandic temperature blocks")
    for donor, start in enumerate((3, 11, 19), 1):
        for index in range(start, start + 8):
            row = {
                "id": f"Iceland/{donor}",
                "site": "Iceland",
                "medium": "SAGM",
                "day": sheet.cell(index, 2).value,
            }
            for field, column in zip(FIELDS, (4, 5, 8, 9, 10, 11), strict=True):
                row[field] = physical_units(
                    "Iceland", field, sheet.cell(index, column).value
                )
            yield row


def main(source, model, stage, auth):
    if any(digest(source / name) != checksum for name, checksum in NATIVE.items()):
        raise ValueError("Original source hash differs")
    registry_path = source / "source_registry.json"
    if stage == "register":
        files = {
            **NATIVE,
            **{
                name: digest(source / name)
                for name in (
                    "source_protocol.md",
                    "repro/repeat_erythrocyte_volume_source.py",
                    "repro/repeat_erythrocyte_storage_source.py",
                )
            },
        }
        with registry_path.open("x") as stream:
            json.dump(
                {
                    "family": 57,
                    "issued": datetime.now(UTC).isoformat(),
                    "files": files,
                    "donors": {"Krakow": 24, "Berlin": 23},
                },
                stream,
                indent=2,
                sort_keys=True,
            )
        return
    registry = json.loads(registry_path.read_text())
    for name, checksum in registry["files"].items():
        if digest(source / name) != checksum:
            raise ValueError("Changed source registry file " + name)
    if stage == "development":
        save_csv(source / "iceland_development.csv", list(iceland(source)))
        return
    held = stage == "release"
    if held:
        issue = model / "f57_joint_numeric_seal.json"
        if not auth or digest(issue) != auth:
            raise ValueError("Missing authenticated joint F57 receipt")
        receipt = json.loads(issue.read_text())
        if (receipt["source_registry_sha256"], receipt["early_sha256"]) != (
            digest(registry_path),
            digest(source / "early.csv"),
        ):
            raise ValueError("Issue source hash differs")
        if receipt["forecast"] not in receipt["files"]:
            raise ValueError("Forecast was not sealed")
        for name, checksum in receipt["files"].items():
            if digest(model / name) != checksum:
                raise ValueError("Changed forecast receipt file " + name)
        with (source / "early.csv").open() as stream:
            ids = [row["id"] for row in csv.DictReader(stream)]
        with np.load(model / receipt["forecast"], allow_pickle=False) as bank:
            check_forecast(bank, ids, receipt["nominee"])
    rows = [*krakow(source, held), *berlin(source, held)]
    if not held:
        eligible = [
            row for row in rows if all((row[f"mcv{week}"] or 0) > 0 for week in (1, 2))
        ]
        save_csv(source / "early.csv", eligible)
        return
    by_id = {row["id"]: row for row in rows}
    save_csv(source / "held.csv", [by_id[key] for key in ids])
    with (source / "held_receipt.json").open("x") as stream:
        json.dump(
            {
                "joint_sha256": auth,
                "held_sha256": digest(source / "held.csv"),
                "donors": len(ids),
                "released": datetime.now(UTC).isoformat(),
            },
            stream,
            indent=2,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "stage", choices=("register", "development", "early", "release")
    )
    parser.add_argument("--auth")
    main(**vars(parser.parse_args()))
