"""Recover matched historical nuclei and phase observations from disjoint Berlin experiments."""

import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path
import re
import zipfile

import openpyxl

HOURS = (0, 12, 24, 36, 42)


def series(rows, channel):
    rows = iter(rows)
    vessel = None
    for row in rows:
        first = str(row[0]).strip().removeprefix(".") if row else ""
        if first.startswith("Vessel Name:"):
            vessel = first.split(":", 1)[1].strip()
        if "Elapsed" in row and "Date Time" in row:
            header = row
            break
    else:
        return {"vessel": vessel, "observations": {}}
    labels = Counter(v for v in header if isinstance(v, str))
    indices = {}
    for i, label in enumerate(header):
        if not isinstance(label, str) or not re.search(
            r"\(([A-P]\d{1,2})\)\s*$", label
        ):
            continue
        if (
            not re.search(r"\b(DMSO|Control|Untreated)\b", label, re.I)
            or labels[label] != 1
        ):
            continue
        clocks = [j for j in range(i) if header[j] == "Elapsed"]
        stamps = [j for j in range(i) if header[j] == "Date Time"]
        if clocks and stamps:
            indices[label] = (i, clocks[-1], stamps[-1])
    values = defaultdict(dict)
    for row in rows:
        for label, (i, t, s) in indices.items():
            if len(row) <= max(i, t, s) or not isinstance(row[s], datetime):
                continue
            hour, val = row[t], row[i]
            if (
                not isinstance(hour, (float, int))
                or not isinstance(val, (float, int))
                or not math.isfinite(val)
                or val < 0
                or (channel == "area" and val > 100)
            ):
                continue
            if hour in values[label]:
                raise ValueError(f"Duplicated observed time in {vessel}, {label}")
            values[label][hour] = row[s], float(val)
    return {"vessel": vessel, "observations": dict(values)}


def matched_windows(counts, areas, study, line, excluded):
    vessel = counts["vessel"] or areas["vessel"]
    if (
        counts["vessel"] and areas["vessel"] and counts["vessel"] != areas["vessel"]
    ) or not vessel:
        return []
    excluded_names = {v for v, _ in excluded}
    excluded_dates = {d for _, d in excluded}
    if vessel in excluded_names:
        return []
    out = []
    for label, field in counts["observations"].items():
        surface = areas["observations"].get(label, {})
        if 0 not in field:
            continue
        date = field[0][0].strftime("%Y%m%d")
        if date in excluded_dates:
            continue
        # Disjoint 48h windows keep repeated periods from a single well identifiable.
        for start in range(0, int(max(field)) + 1, 48):
            if start + 42 not in field or not all(
                start + h in field
                and start + h in surface
                and field[start + h][0] == surface[start + h][0]
                for h in HOURS[:-1]
            ):
                continue
            record = {
                "study": study,
                "date": date,
                "vessel": vessel,
                "line": line,
                "label": label,
                "well": re.search(r"\(([A-P]\d{1,2})\)\s*$", label)[1],
                "start": start,
                "spacing": 12,
            }
            for h in HOURS:
                record[f"count{h}"] = field[start + h][1]
                if h != 42:
                    record[f"area{h}"] = surface[start + h][1]
            out.append(record)
    return out


def original_sources(history, previous):
    exclusion = json.loads((previous / "Berlin/early_projection.json").read_text())[
        "rows"
    ]
    excluded = {(r["vessel"], r["date"]) for r in exclusion}
    rows = []
    provenance = {}
    for path in sorted(history.glob("*_DR_*.xlsx")):
        name = path.name
        if not re.match(r"^\d{8}_DR_", name):
            continue
        d = name.split("_")[0]
        if d in {date for _, date in excluded}:
            continue
        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        line = path.stem.split("_DR_", 1)[1]
        try:
            for sheet in book.sheetnames:
                if (
                    not sheet.startswith("CellNr_")
                    or sheet.replace("CellNr_", "Conf_") not in book.sheetnames
                ):
                    continue
                count = series(book[sheet].values, "count")
                area = series(book[sheet.replace("CellNr_", "Conf_")].values, "area")
                rows.extend(
                    matched_windows(count, area, "Ector-Figure3", line, excluded)
                )
        finally:
            book.close()
        provenance[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    archive = history / "Raw_Data_Time_Matters.zip"
    pairs = {
        "041922_Dose_Response.xlsx": [("CellCount", "Confluency")],
        "081122_Drug_Stability.xlsx": [
            ("Plate1_CellCount_w", "Plate1_Confluency"),
            ("Plate2_CellCount_w", "Plate2_Confluency"),
            ("Plate3_CellCount", "Plate3_Confluency"),
        ],
    }
    with zipfile.ZipFile(archive) as z:
        for name, sheets in pairs.items():
            book = openpyxl.load_workbook(
                io.BytesIO(z.read("Data_toupload/Fig4_5/" + name)),
                read_only=True,
                data_only=True,
            )
            try:
                for n, a in sheets:
                    if n not in book.sheetnames or a not in book.sheetnames:
                        continue
                    count = series(book[n].values, "count")
                    area = series(book[a].values, "area")
                    if not (count["vessel"] or area["vessel"]):
                        count["vessel"] = area["vessel"] = name + "/" + n
                    rows.extend(
                        matched_windows(count, area, "Gutu-U2OS", "U2OS", excluded)
                    )
            finally:
                book.close()
    provenance[archive.name] = hashlib.sha256(archive.read_bytes()).hexdigest()
    if not rows or len(
        {(r["study"], r["vessel"], r["well"], r["start"]) for r in rows}
    ) != len(rows):
        raise ValueError("Missing or repeated source measurement")
    with (history / "matched_german_history.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    receipt = {
        "rows": len(rows),
        "physical_experiments": sorted({(r["study"], r["date"]) for r in rows}),
        "study_counts": dict(Counter(r["study"] for r in rows)),
        "exclusions": sorted(excluded),
        "source_sha256": provenance,
        "output_sha256": hashlib.sha256(
            (history / "matched_german_history.csv").read_bytes()
        ).hexdigest(),
    }
    (history / "matched_german_history.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )
    return receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("history", type=Path)
    cli.add_argument("previous", type=Path)
    args = cli.parse_args()
    print(original_sources(args.history, args.previous)["study_counts"])
