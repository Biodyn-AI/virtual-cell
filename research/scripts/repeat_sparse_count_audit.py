"""Independently verify physical target and early-count exports from primary sources."""

import argparse
import csv
import hashlib
import json
import re
import shutil
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def workbook_counts(path, hours):
    values = {}
    with zipfile.ZipFile(path) as book:
        sheets = ET.fromstring(book.read("xl/workbook.xml")).findall(".//{*}sheet")
        refs = {
            s.attrib["name"]: next(v for k, v in s.attrib.items() if k.endswith("}id"))
            for s in sheets
        }
        rels = {
            s.attrib["Id"]: s.attrib["Target"]
            for s in ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
        }
        for hour in hours:
            # Resolve only the requested worksheet. The registration does not authorize any other clocks.
            target = rels[refs[f"{hour}h"]]
            source = ET.fromstring(book.read("xl/" + target))
            raw = {v.attrib["r"]: v.findtext("{*}v") for v in source.findall(".//{*}c")}
            for address, number in raw.items():
                col, row_text = re.fullmatch(r"([A-Z]+)([0-9]+)", address).groups()
                row = int(row_text)
                if row not in (2, 12) or col in ("A", "B") or number is None:
                    continue
                condition = "condition-" + str(int(number))
                for repeat in range(1, 5):
                    cell = raw.get(f"{col}{row+3+repeat}")
                    key = (condition, f"experiment-{repeat}", hour)
                    if key in values:
                        raise ValueError(f"Duplicated source condition {key}")
                    values[key] = int(cell) if cell is not None else None
    return values


def plate_counts(files, hours):
    counts = defaultdict(dict)
    clocks = {hour * 60: hour for hour in hours}
    for path in files:
        with path.open() as stream:
            reader = csv.reader(stream)
            columns = {v: i for i, v in enumerate(next(reader))}
            for record in reader:
                minute = Decimal(record[columns["elapsed_minutes"]])
                if minute not in clocks:
                    continue
                n, mean = (record[columns[k]] for k in ("n", "Cell_NR_count_nuclei"))
                if n in ("NA", "") or (Decimal(n) and mean in ("NA", "")):
                    continue
                total = Decimal(n) * Decimal(mean) if Decimal(n) else Decimal(0)
                count = round(total)
                if abs(total - count) > Decimal("0.000001"):
                    raise ValueError("Non-integer nuclear sum")
                plate, well, field = (
                    record[columns[k]] for k in ("plateID", "well", "field")
                )
                key = (plate, well, clocks[minute])
                if field in counts[key]:
                    raise ValueError(f"Physical field occurs twice: {key}, {field}")
                counts[key][field] = count
    return counts


def published_plates(stage):
    """Stream each pinned Oregon source into one temporary file for an independent machine."""
    prefix = "source_sealed/Heiser/"
    registry = json.loads((stage / "frozen_source_registry.json").read_text())
    base = "https://raw.githubusercontent.com/meyer-lab/DrugResponseModel.jl/377638d2adde53065f995255a8636bd17b1a6cf4/"
    for name, expected in registry["pinned_files"].items():
        if not name.startswith((prefix + "data/21MT1/", prefix + "data/MDAMB/")):
            continue
        with tempfile.TemporaryDirectory() as working:
            path = Path(working) / Path(name).name
            with (
                urllib.request.urlopen(
                    base + name.removeprefix(prefix), timeout=90
                ) as source,
                path.open("wb") as target,
            ):
                shutil.copyfileobj(source, target)
            if sha(path) != expected:
                raise ValueError(f"Original public source digest differs for {name}")
            yield path


def audit(stage, late=False, public_oregon=False):
    csv_path = stage / (
        "late_nuclear_counts.csv" if late else "early_nuclear_counts.csv"
    )
    if late:
        receipt = json.loads((stage / "f20_physical_release.json").read_text())
        if (
            sha(csv_path) != receipt["late"]
            or sha(stage / "early_nuclear_counts.csv") != receipt["early"]
        ):
            raise ValueError("Sealed physical release does not match the CSVs")
    source = stage / "source_sealed"
    hours = (24, 48, 72) if late else (24, 48)
    kr = workbook_counts(source / "nucleus_counts_JuliStage_PANC-1.xlsx", hours)
    files = [
        p
        for d in ("21MT1", "MDAMB")
        for p in (source / "Heiser/data" / d).glob("*.csv")
    ]
    ore = plate_counts(published_plates(stage) if public_oregon else files, hours)
    count = Counter()
    physical = set()
    with csv_path.open() as source_csv:
        for record in csv.DictReader(source_csv):
            site, plate, well = (record[k] for k in ("site", "plate", "well"))
            key = (site, plate, well, record["acquisition"])
            if key in physical:
                raise ValueError(f"Duplicate physical records: {key}")
            physical.add(key)
            if site == "Oregon":
                fields = set(record["fields"].split("|"))
                if fields != ore[plate, well, 24].keys() & ore[plate, well, 48].keys():
                    raise ValueError(f"24h and 48h enrolled fields differ for {key}")
            for h in hours:
                if site == "Kraków":
                    value = kr[well, record["acquisition"], h]
                elif site == "Oregon":
                    native = ore[plate, well, h]
                    value = (
                        sum(native[f] for f in fields)
                        if fields <= native.keys()
                        else None
                    )
                else:
                    raise ValueError(f"Unknown laboratory {site}")
                report = record[f"count{h}"]
                if (int(report) if report else None) != value:
                    raise ValueError(f"Disagreement on {key} at {h}")
                count[f"{site}/{h}/" + ("missing" if value is None else "exact")] += 1
    summary = {
        "physical_rows": len(physical),
        "checked": dict(sorted(count.items())),
        "source_projection_sha256": sha(csv_path),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--released", action="store_true")
    parser.add_argument("--public-oregon", action="store_true")
    args = parser.parse_args()
    audit(args.stage, args.released, args.public_oregon)
