"""Cross-check F23 requested clocks against independent OOXML worksheet coordinates."""

import argparse
import csv
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path


def source_members(stage):
    archives = stage / "audit_worksheets"
    archives.mkdir(exist_ok=True)
    for name in ("Burnette", "London", "CoteAzur"):
        raw = next((stage / name / "source_sealed").glob("*"))
        with zipfile.ZipFile(raw) as z:
            if name == "CoteAzur":
                payload = z.read("Source_data_Figure_2/Sources_data_Figure_2C.xlsx")
                (archives / "CoteAzur.xlsx").write_bytes(payload)
                continue
            sheets = [26] if name == "London" else [2, 3, 4, 5]
            with zipfile.ZipFile(
                archives / f"{name}.xlsx", "w", zipfile.ZIP_DEFLATED
            ) as chosen:
                for member in [
                    "xl/workbook.xml",
                    "xl/sharedStrings.xml",
                    *[f"xl/worksheets/sheet{i}.xml" for i in sheets],
                ]:
                    info = zipfile.ZipInfo(member, date_time=(2000, 1, 1, 0, 0, 0))
                    chosen.writestr(info, z.read(member), zipfile.ZIP_DEFLATED)


def column_number(s):
    n = 0
    for ch in s:
        n = n * 26 + ord(ch) - 64
    return n


def raw_observations(path, hours):
    values = {}

    def add(key, x):
        if key in values:
            raise ValueError(f"Duplicated source coordinate {key}")
        values[key] = None if x is None else float(x.rstrip("*"))

    with zipfile.ZipFile(path) as workbook:
        strings = [
            "".join(n.itertext())
            for n in ET.fromstring(workbook.read("xl/sharedStrings.xml"))
        ]

        def decoded(c):
            if c is None:
                return None
            raw = c.findtext("{*}v")
            return strings[int(raw)] if c.get("t") == "s" and raw is not None else raw

        names = [
            s.get("name")
            for s in ET.fromstring(workbook.read("xl/workbook.xml")).findall(
                ".//{*}sheet"
            )
        ]
        members = [
            n
            for n in workbook.namelist()
            if re.fullmatch(r"xl/worksheets/sheet\d+.xml", n)
        ]
        for member in sorted(members):
            sheet = int(re.search(r"(\d+)\.xml", member).group(1))
            table = ET.fromstring(workbook.read(member))
            labels = {}
            plate = 0
            run = None
            for row in table.findall(".//{*}row"):
                cells = {re.sub(r"\d+", "", c.get("r")): c for c in row.findall("{*}c")}
                a = decoded(cells.get("A"))
                b = decoded(cells.get("B"))
                if path.stem == "Burnette":
                    if (a, b) == ("Date Time", "Elapsed"):
                        plate += 1
                        labels = {
                            k: decoded(c)
                            for k, c in cells.items()
                            if re.fullmatch(
                                r"[A-P](?:[1-9]|1\d|2[0-4])", str(decoded(c))
                            )
                        }
                        continue
                    if (
                        b not in hours
                        or a is None
                        or not re.fullmatch(r"4\d{4}(?:\.\d+)?", a)
                        or not labels
                    ):
                        continue
                    for k, well in labels.items():
                        add(
                            (
                                "Vanderbilt-Burnette",
                                f"screen{sheet - 1}-plate{plate}",
                                well,
                                b,
                            ),
                            decoded(cells.get(k)),
                        )
                elif path.stem == "London":
                    if a in {"1", "2", "3"}:
                        run = a
                    if b not in hours or run is None:
                        continue
                    for j, k in enumerate("CDEFGHIJKLMN"):
                        state = ("vehicle", "total", "low", "high")[j // 3]
                        add(
                            (
                                "London-PARP",
                                "biorep" + run,
                                f"{state}-technical{1 + j % 3}",
                                b,
                            ),
                            decoded(cells.get(k)),
                        )
                else:
                    if a == "Time (h)":
                        labels = {
                            column_number(k): decoded(c)
                            for k, c in cells.items()
                            if k != "A" and decoded(c) is not None
                        }
                        continue
                    if a not in hours or not labels:
                        continue
                    for k, c in cells.items():
                        pos = column_number(k)
                        if pos <= 1 or pos > 97:
                            continue
                        first = max(n for n in labels if n <= pos)
                        add(
                            (
                                "CoteAzur-DDR",
                                "Fig2C-" + names[sheet - 1].split()[-1],
                                labels[first] + f"/column{1 + pos - first:02d}",
                                a,
                            ),
                            decoded(c),
                        )
    return values


def verified_value(source, key, exported, clock_status):
    if clock_status == "not_acquired":
        if key in source or exported is not None:
            raise ValueError(f"Source has an observation marked as missing at {key}")
        return False
    if clock_status != "acquired" or key not in source or source[key] != exported:
        raise ValueError(f"Source disagreement at {key}")
    return True


def compare(stage, released):
    requested = ["0", "12", "24", "36", "48"]
    path = stage / "early_physical.csv"
    if released:
        report = json.loads((stage / "f23_physical_release.json").read_text())
        path = stage / "late_nuclear_counts.csv"
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != report["late_physical_sha256"]
        ):
            raise ValueError("Released count digest changed")
        requested = ["72"]
    source = {}
    for name in ("Burnette", "London", "CoteAzur"):
        source.update(
            raw_observations(
                stage / "audit_worksheets" / f"{name}.xlsx", set(requested)
            )
        )
    verified = Counter()
    missing = Counter()
    seen = set()
    absent = set()
    with path.open() as stream:
        for record in csv.DictReader(stream):
            for h in requested:
                key = record["site"], record["plate"], record["well"], h
                observed = record["count" + h]
                expected = None if observed == "" else float(observed)
                if key in seen or key in absent:
                    raise ValueError(f"Duplicate export at {key}")
                if verified_value(
                    source, key, expected, record.get("source_clock72", "acquired")
                ):
                    seen.add(key)
                else:
                    absent.add(key)
                verified[key[0]] += 1
                if expected is None:
                    missing[key[0]] += 1
    if seen != set(source):
        raise ValueError("Unrepresented original source observation")
    return {
        **(
            {
                "unacquired_by_plate": dict(
                    sorted(
                        Counter(
                            f"{site}/{plate}" for site, plate, well, h in absent
                        ).items()
                    )
                )
            }
            if released
            else {}
        ),
        "read_hours": requested,
        "physical_observations_verified": dict(sorted(verified.items())),
        "original_missing": dict(sorted(missing.items())),
        "compared_projection_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("--released", action="store_true")
    p.add_argument("--extract-members", action="store_true")
    a = p.parse_args()
    if a.extract_members:
        source_members(a.stage)
    print(json.dumps(compare(a.stage, a.released), sort_keys=True, indent=2))
