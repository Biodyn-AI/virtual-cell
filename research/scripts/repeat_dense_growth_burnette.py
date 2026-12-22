"""Publish five early per-well clocks from four date-stamped human cardiomyocyte screens."""

import argparse
import csv
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

EARLY = {0, 12, 24, 36, 48}


def physical_role(screen, source_plate, well, mapping):
    if (source_plate, well) in mapping:
        return "single", mapping[source_plate, well]
    if screen > 1 and well in {letter + "2" for letter in "ABCDEFGH"}:
        return "control", 0
    return None


def design(stage):
    import xlrd

    metadata = stage / "source_metadata"
    catalogue = xlrd.open_workbook(
        next(metadata.glob("*MOESM2*.xls")), on_demand=True
    ).sheet_by_index(0)
    # Do not ingest the manual death and division columns in the screen-note book.
    notes = xlrd.open_workbook(next(metadata.glob("*MOESM3*.xls")), on_demand=True)
    drugs = {}
    for i in range(1, catalogue.nrows):
        identifier = int(catalogue.cell_value(i, 1))
        drugs[identifier] = (
            catalogue.cell_value(i, 6),
            str(catalogue.cell_value(i, 2)),
        )
    if len(drugs) != 429:
        raise ValueError("429 unique catalogue IDs required")
    maps = []
    for screen in range(1, 5):
        sheet = notes.sheet_by_name(f"Screen{screen}")
        mapping = {}
        for i in range(1, sheet.nrows):
            key = (
                int(sheet.cell_value(i, 4 if screen == 1 else 2)),
                sheet.cell_value(i, 3 if screen == 1 else 0),
            )
            identifier = int(sheet.cell_value(i, 1))
            if key in mapping or identifier not in drugs:
                raise ValueError("Repeated or ambiguous well")
            mapping[key] = identifier
        if set(mapping.values()) != set(drugs):
            raise ValueError("Inconsistent original plate map")
        maps.append(mapping)
    return drugs, maps


def original(stage, hours):
    drugs, maps = design(stage)
    raw = next((stage / "source_sealed").glob("*MOESM4*.xlsx"))
    records = {}
    with zipfile.ZipFile(raw) as z:
        strings = [
            "".join(v.itertext()) for v in ET.fromstring(z.read("xl/sharedStrings.xml"))
        ]
        for screen, mapping in enumerate(maps, start=1):
            plate = 0
            active = {}
            with z.open(f"xl/worksheets/sheet{screen + 1}.xml") as sheet:
                for _, row in ET.iterparse(sheet, events=("end",)):
                    if not row.tag.endswith("}row"):
                        continue
                    cells = {
                        re.sub(r"\d", "", c.attrib["r"]): c for c in row.findall("{*}c")
                    }
                    first = cells.get("A")
                    clock = cells.get("B")
                    if first is None or clock is None:
                        row.clear()
                        continue

                    def string(c):
                        return (
                            strings[int(c.findtext("{*}v"))]
                            if c.get("t") == "s"
                            else None
                        )

                    if string(first) == "Date Time" and string(clock) == "Elapsed":
                        plate += 1
                        active = {}
                        for col, c in cells.items():
                            well = string(c)
                            if well and re.fullmatch(r"[A-P]\d{1,2}", well):
                                role = physical_role(screen, plate, well, mapping)
                                if role is None:
                                    raise ValueError(
                                        f"Unmapped recorded physical well {screen}/{plate}/{well}"
                                    )
                                active[col] = (well, role)
                        row.clear()
                        continue
                    # Require an actual acquisition row. Ignore all end-normalized fold
                    # formulas and Excel summary regions before reading a numerical count.
                    if string(clock) is not None or not active:
                        row.clear()
                        continue
                    t = clock.findtext("{*}v")
                    if t is None or not t.isdigit() or int(t) not in hours:
                        row.clear()
                        continue
                    date = first.findtext("{*}v")
                    if (
                        first.get("t") == "s"
                        or date is None
                        or not 40000 < float(date) < 50000
                    ):
                        row.clear()
                        continue
                    h = int(t)
                    # The Excel serial is an instrument-local date without a recorded zone.
                    dt = datetime(1899, 12, 30) + timedelta(days=float(date), hours=-h)  # noqa: DTZ001
                    for col, (well, (arm, identifier)) in active.items():
                        key = screen, plate, well
                        drug, catalogue = (
                            drugs[identifier] if identifier else ("DMSO", "DMSO")
                        )
                        rec = records.setdefault(
                            key,
                            {
                                "site": "Vanderbilt-Burnette",
                                "plate": f"screen{screen}-plate{plate}",
                                "line": "hiPSC-derived cardiomyocytes",
                                "drug": drug,
                                "dose": 10.0 if identifier else 0.0,
                                "well": well,
                                "acquisition": f"screen{screen}",
                                "cohort": "Burnette cardiomyocyte screens",
                                "background": "marker protocol 1-2"
                                if screen <= 2
                                else "marker protocol 3-4",
                                "condition": catalogue,
                                "measurement_scale": "original fluorescent nuclear objects per well reading",
                                "replicate_type": "separately dated physical screen",
                                "fields": "source well summary",
                                "source_id": raw.name,
                                "arm": arm,
                                "compound_id": identifier,
                                "native_start": dt.strftime("%Y-%m-%d %H:%M"),
                            },
                        )
                        if f"count{h}" in rec:
                            raise ValueError("Duplicate physical well clock")
                        c = cells.get(col)
                        value = c.findtext("{*}v") if c is not None else None
                        if c is not None and c.get("t") in ("s", "e"):
                            raise ValueError("Unexpected original outcome encoding")
                        rec[f"count{h}"] = float(value) if value is not None else None
                    row.clear()
            if plate != 2:
                raise ValueError("Expected two physical draw plates per screen")
    return list(records.values())


def persist(stage):
    raw = original(stage, EARLY)
    for r in raw:
        for h in sorted(EARLY):
            r.setdefault(f"count{h}", None)
    base = [k for k in raw[0] if not k.startswith("count")]
    for name, hours in (
        ("early_five_clocks.csv", sorted(EARLY)),
        ("early_nuclear_counts.csv", [24, 48]),
    ):
        with (stage / name).open("w", newline="") as stream:
            w = csv.DictWriter(
                stream,
                fieldnames=base + [f"count{h}" for h in hours],
                extrasaction="ignore",
            )
            w.writeheader()
            w.writerows(raw)
    counts = {}
    for screen in range(1, 5):
        rows = [r for r in raw if r["acquisition"] == f"screen{screen}"]
        counts[str(screen)] = {
            "start": rows[0]["native_start"],
            "all": len(rows),
            "treated": sum(r["arm"] == "single" for r in rows),
            "controls": sum(r["arm"] == "control" for r in rows),
            "available": {
                h: sum(r[f"count{h}"] is not None for r in rows) for h in sorted(EARLY)
            },
            "all_five": sum(
                all(r[f"count{h}"] is not None for h in EARLY) for r in rows
            ),
        }
    supports = {}
    for back in {r["background"] for r in raw}:
        ids = Counter(
            r["compound_id"]
            for r in raw
            if r["background"] == back
            and r["arm"] == "single"
            and all(r[f"count{h}"] is not None for h in EARLY)
        )
        supports[back] = dict(Counter(ids.values()))
    out = {
        "physical_design": counts,
        "agents_by_number_of_marker_matched_repetitions": supports,
    }
    (stage / "early_clock_audit.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(out, indent=2, sort_keys=True))


def register(stage):
    paths = [
        *sorted((stage / "source_metadata").glob("*")),
        *sorted((stage / "source_sealed").glob("*")),
        stage / "early_five_clocks.csv",
        stage / "early_nuclear_counts.csv",
        stage / "early_clock_audit.json",
    ]
    files = {}
    for path in paths:
        files[str(path.relative_to(stage))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    roster = json.loads((stage / "early_clock_audit.json").read_text())
    plan = {
        "family": 23,
        "site": "Vanderbilt-Burnette",
        "source": "https://doi.org/10.1038/s41598-019-52467-0",
        "units": "original per-well fluorescent nuclear object count after 10 µM treatment or DMSO",
        "prediction_hours": [0, 12, 24, 36, 48],
        "target_hours": [72],
        "primary": {
            "screens": [3, 4],
            "agents": 429,
            "treated_wells": 784,
            "dmso_wells": 31,
            "repeat_matched_agents": 355,
            "repeat_matched_wells": 710,
            "single_acquisition_agents": 74,
        },
        "supplemental": {
            "screen2": "Earlier marker, single controlled acquisition, 355 treated wells and 16 original DMSO wells.",
            "screen1": "Earlier marker, 300 treated wells without original raw DMSO histories. Evaluate only in the common control-free field.",
        },
        "enrollment": "All positive-dose wells with both required clocks in the registered cohort; "
        "preserve all five original early measurements. Two physical source plates within a dated acquisition "
        "contain different drug blocks. Source records one treated well per drug and acquisition. "
        "Do not pool same-drug histories across marker protocols. Preserve DMSO within each plate.",
        "endpoint": "Total fluorescent nuclear objects. Fluorescent dead-cell debris may be counted. "
        "Segmentation, nuclear multiplicity and field coverage limit interpretation as viable cell number. "
        "Original source normalized to average controls for some figures; registered count task uses the raw acquisitions.",
        "laboratory": "Department of Cell and Developmental Biology, Vanderbilt University, Neininger and Burnette. "
        "These are distinct cardiomyocyte acquisitions. Other historical drug screens have used the same university.",
        "registry": roster,
        "files": files,
    }
    text = json.dumps(plan, indent=2, sort_keys=True) + "\n"
    dest = stage / "frozen_Burnette_source_registry.json"
    if dest.exists() and dest.read_text() != text:
        raise ValueError("Existing registration differs")
    dest.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--register", action="store_true")
    args = parser.parse_args()
    if args.register:
        register(args.stage)
    else:
        persist(args.stage)
