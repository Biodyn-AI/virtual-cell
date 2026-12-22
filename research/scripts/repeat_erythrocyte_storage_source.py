"""Project two early chemical draws, then release the sealed weekly donor outcomes."""

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

TARGETS = ("glucose", "lactate")
ORIGINAL = {
    "native/Krakow.xlsx": "1059fd5fdecfd8b3bfa73cc28a32f1b6c86e16417ee31041389a1c93c1b4d805",
    "native/Krakow_hematology.zip": "81501d80950a0829e6758faa7bfd752fad42606739cf59b9e4b65af9babac14f",
    "native/Reykjavik.xlsx": "58105120d68fba11ffa4829955fa1228aabe409b94edace0c39240eb7b03a2d0",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def average_molar(values):
    observed = [float(v) for v in values if v is not None]
    if any(not math.isfinite(v) or v < 0 for v in observed):
        raise ValueError("Invalid native molar concentration")
    return (statistics.mean(observed), len(observed)) if observed else (None, 0)


def physical_features(value, percent):
    if value is None:
        return None, None
    hct = float(value) / (100 if percent else 1)
    if not 0 < hct < 1:
        raise ValueError(
            "Hematocrit requires fraction of whole volume between zero and one"
        )
    return hct, 1 - hct


def check_forecast(bank, ids, nominee):
    names = bank["names"].tolist()
    values = bank["values"]
    if (
        bank["ids"].tolist() != ids
        or len(set(ids)) != len(ids)
        or bank["targets"].tolist() != list(TARGETS)
        or nominee not in names
        or len(names) < 2
        or len(set(names)) != len(names)
        or values.shape != (len(names), len(ids), len(TARGETS))
        or not np.isfinite(values).all()
        or np.any(values < 0)
    ):
        raise ValueError("Invalid joint glucose/lactate forecast roster")


def krakow(folder, targets):
    chemistry = load_workbook(folder / "native/Krakow.xlsx", data_only=True)
    with zipfile.ZipFile(folder / "native/Krakow_hematology.zip") as archive:
        hematology = load_workbook(
            io.BytesIO(archive.read("Data for Figure 4 B-G- Morphology.xlsx")),
            data_only=True,
        )
    for sex, header, first in [("Men", 3, 4), ("Women", 23, 24)]:
        blood = hematology[sex]
        columns = {blood.cell(2, c).value: c for c in range(3, 15)}
        for col in range(2, 14):
            donor = chemistry["Glucose"].cell(header, col).value
            if (
                donor != chemistry["Lactate"].cell(header, col).value
                or donor not in columns
            ):
                raise ValueError("Polish donor crosswalk mismatch")
            row = {
                "id": f"Krakow/{sex}/{donor}",
                "site": "Krakow",
                "unit": str(donor),
                "sex": sex,
            }
            for week in [3] if targets else [1, 2]:
                chemistry_row = first + 2 * (week - 1)
                for target in TARGETS:
                    sheet = chemistry[target.title()]
                    if sheet.cell(chemistry_row, 1).value != week:
                        raise ValueError("Changed native Polish clock")
                    concentrations = [
                        sheet.cell(chemistry_row + offset, col).value
                        for offset in (0, 1)
                    ]
                    value, repeats = average_molar(concentrations)
                    key = f"{target}{week}"
                    row[key] = value
                    row[key + "_readings"] = repeats
                    row[key + "_raw"] = json.dumps(
                        concentrations, separators=(",", ":")
                    )
                if not targets:
                    # Male cells have a separate SD row. Female means form a contiguous block.
                    hct_row = (3 + 2 * (week - 1)) if sex == "Men" else (3 + week)
                    clock_col = 1 if sex == "Men" else 2
                    if blood.cell(hct_row, clock_col).value != week:
                        raise ValueError("Changed native Polish hematocrit mapping")
                    row[f"hct{week}"], _ = physical_features(
                        blood.cell(hct_row, columns[donor]).value, True
                    )
            if not targets:
                row.update(day1=0.0, day2=7.0, requested_day=14.0)
            yield row


def iceland(folder, targets):
    chemistry = load_workbook(folder / "native/Reykjavik.xlsx", data_only=True)["assay"]
    columns = {cell.value: cell.column for cell in chemistry[1] if cell.value}
    paired = {"glucose": "D-glucose (exo)", "lactate": "L-lactate (exo)"}
    if any(
        chemistry.cell(2, columns[target]).value != "mM" for target in paired.values()
    ):
        raise ValueError("Icelandic source physical unit changed")
    if (
        chemistry.cell(2, columns["hematocrit"]).value != "L/L"
        or chemistry["A3"].value != "4 degrees C"
    ):
        raise ValueError(
            "Icelandic hematocrit concentration or storage assignment differs"
        )
    for index, start in enumerate((3, 11, 19), 1):
        row = {
            "id": f"Iceland/bag-{index}",
            "site": "Iceland",
            "unit": f"block-{index}",
            "sex": "unspecified",
        }
        selected = [(3, 5, 14.0417)] if targets else [(1, 0, 0.0), (2, 3, 7.0417)]
        for week, offset, expected in selected:
            native_row = start + offset
            elapsed = chemistry.cell(native_row, columns["time"]).value
            if elapsed != expected:
                raise ValueError("Changed native Icelandic clock")
            for target, name in paired.items():
                raw = chemistry.cell(native_row, columns[name]).value
                key = f"{target}{week}"
                row[key], row[key + "_readings"] = average_molar([raw])
                row[key + "_raw"] = json.dumps([raw], separators=(",", ":"))
            if not targets:
                row[f"hct{week}"], _ = physical_features(
                    chemistry.cell(native_row, columns["hematocrit"]).value, False
                )
                row[f"day{week}"] = elapsed
        if not targets:
            row["requested_day"] = 14.0417
        yield row


def save_csv(path, rows):
    fields = rows[0].keys()
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(source, model, stage, auth):
    for name, checksum in ORIGINAL.items():
        if digest(source / name) != checksum:
            raise ValueError("Changed original source " + name)
    if stage == "register":
        members = [
            *ORIGINAL,
            "source_protocol.md",
            "repro/repeat_erythrocyte_storage_source.py",
        ]
        registry = {
            "family": 51,
            "registered_utc": datetime.now(UTC).isoformat(),
            "files": {name: digest(source / name) for name in members},
            "clocks": {"Krakow": [0, 7, 14], "Iceland": [0, 7.0417, 14.0417]},
            "experimental_units": {"Krakow": 24, "Iceland": 3},
        }
        with (source / "source_registry.json").open("x") as out:
            json.dump(registry, out, indent=2, sort_keys=True)
        return
    reg = json.loads((source / "source_registry.json").read_text())
    for name, checksum in reg["files"].items():
        if digest(source / name) != checksum:
            raise ValueError("Changed source registry member " + name)
    targets = stage == "release"
    if targets:
        issue = model / "f51_joint_numeric_seal.json"
        if not auth or digest(issue) != auth:
            raise ValueError("Need authenticated two-site issue")
        receipt = json.loads(issue.read_text())
        if receipt["source_registry_sha256"] != digest(
            source / "source_registry.json"
        ) or receipt["early_sha256"] != digest(source / "early.csv"):
            raise ValueError("Original input hashes differ")
        for name, checksum in receipt["files"].items():
            if digest(model / name) != checksum:
                raise ValueError("Changed forecast issue member " + name)
        with (source / "early.csv").open() as stream:
            ids = [row["id"] for row in csv.DictReader(stream)]
        forecast = receipt["forecast"]
        if forecast not in receipt["files"]:
            raise ValueError("Forecast missing from issue")
        with np.load(model / forecast, allow_pickle=False) as bank:
            check_forecast(bank, ids, receipt["nominee"])
    rows = [*krakow(source, targets), *iceland(source, targets)]
    if not targets:
        kept = [
            r
            for r in rows
            if all(r.get(f"{v}{k}") is not None for v in TARGETS for k in (1, 2))
        ]
        save_csv(source / "early.csv", kept)
    else:
        lookup = {r["id"]: r for r in rows}
        save_csv(source / "held.csv", [lookup[k] for k in ids])
        (source / "held_receipt.json").write_text(
            json.dumps(
                {
                    "joint_sha256": auth,
                    "held_sha256": digest(source / "held.csv"),
                    "physical_donors": len(ids),
                    "released_utc": datetime.now(UTC).isoformat(),
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("stage", choices=["register", "early", "release"])
    parser.add_argument("--auth")
    main(**vars(parser.parse_args()))
