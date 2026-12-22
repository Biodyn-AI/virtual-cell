"""Reconstruct original timed nuclear counts after a rucaparib pulse in human PEO1 cells."""

import argparse
import csv
import hashlib
import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

HOURS = (0, 12, 24, 36, 48)
STATES = ("vehicle", "total", "low", "high")


def london_keys(replicate, column):
    state = STATES[column // 3]
    technical = column % 3 + 1
    return {
        "site": "London-PARP",
        "plate": f"biorep{replicate}",
        "line": "PEO1",
        "drug": "DMSO" if state == "vehicle" else "rucaparib",
        "dose": 0.0 if state == "vehicle" else 8.5,
        "state": state,
        "well": f"{state}-technical{technical}",
        "acquisition": f"biorep{replicate}",
        "physical_plate_address": "not supplied",
        "original_replicate": replicate,
        "technical": technical,
        "cohort": "PEO1 after 2 h pulse and wash",
        "background": "PEO1 complete re-culture medium after washing and sorting",
        "condition": {
            "vehicle": "Nuc dye DMSO",
            "total": "Nuc dye Ruc",
            "low": "Nuc dye Ruc L",
            "high": "Nuc dye Ruc H",
        }[state],
        "arm": "control" if state == "vehicle" else "single",
        "measurement_scale": "nuclear count on original imaging scale, summary per technical well",
        "replicate_type": "separately numbered biological experiment, one of three technical readings per state",
        "fields": "field aggregation unspecified",
    }


def original(stage, hours):
    archive = next((stage / "source_sealed").glob("*MOESM6*.xlsx"))
    records = {}
    with zipfile.ZipFile(archive) as workbook:
        strings = [
            "".join(n.itertext())
            for n in ET.fromstring(workbook.read("xl/sharedStrings.xml"))
        ]
        book = ET.fromstring(workbook.read("xl/workbook.xml"))
        sheet = book.findall(".//{*}sheet")[25]
        if sheet.get("name") != "Fig. 5g":
            raise ValueError("Expected Fig. 5g workbook")
        replicate = None
        with workbook.open("xl/worksheets/sheet26.xml") as stream:
            for _, row in ET.iterparse(stream, events=("end",)):
                if not row.tag.endswith("}row"):
                    continue
                rn = row.get("r")
                cells = {c.get("r")[: -len(rn)]: c for c in row.findall("{*}c")}

                def value(col, context=cells):
                    c = context.get(col)
                    if c is None:
                        return None
                    v = c.findtext("{*}v")
                    if c.get("t") == "s":
                        return strings[int(v)]
                    return v

                if rn == "3":
                    labels = [
                        str(value(c)).replace("\xa0", " ").strip() for c in "ACFIL"
                    ]
                    if labels != [
                        "Biological replicate",
                        "Nuc dye DMSO",
                        "Nuc dye Ruc",
                        "Nuc dye Ruc L",
                        "Nuc dye Ruc H",
                    ]:
                        raise ValueError(f"Unknown treatment layout {labels}")
                run = value("A")
                if run in ("1", "2", "3"):
                    replicate = run
                clock = value("B")
                if replicate is None or clock not in {str(h) for h in hours}:
                    row.clear()
                    continue
                for j, col in enumerate("CDEFGHIJKLMN"):
                    rec = records.setdefault((replicate, j), london_keys(replicate, j))
                    key = "count" + clock
                    if key in rec:
                        raise ValueError("Duplicate physical clock")
                    measure = value(col)
                    rec[key] = None if measure is None else float(measure)
                row.clear()
    if len(records) != 36:
        raise ValueError(
            "Three biological and three technical replicates per state required"
        )
    if any(f"count{h}" not in r for r in records.values() for h in hours):
        raise ValueError("Missing physical clock")
    return list(records.values())


def persist(stage):
    rows = original(stage, HOURS)
    keys = [key for key in rows[0] if not key.startswith("count")]
    for name, hours in (
        ("early_nuclear_counts.csv", (24, 48)),
        ("early_five_clocks.csv", HOURS),
    ):
        with (stage / name).open("w", newline="") as stream:
            w = csv.DictWriter(
                stream,
                fieldnames=keys + [f"count{h}" for h in hours],
                extrasaction="ignore",
            )
            w.writeheader()
            w.writerows(rows)
    files = [
        *sorted((stage / "source_sealed").glob("*")),
        *sorted((stage / "source_metadata").glob("*")),
        stage / "early_nuclear_counts.csv",
        stage / "early_five_clocks.csv",
    ]
    registry = {
        "family": 23,
        "site": "London-PARP",
        "source": "https://doi.org/10.1038/s41467-026-70558-1",
        "laboratory": "MRC Laboratory of Medical Sciences / Imperial College London. Source-specific PEO1 experiments and absent from previous project growth acquisitions.",
        "eligibility": "All three source biological repeats, including both repeats outside the example illustrated by Fig. 5g. Three technical readings per drug/sort state, one shared matched DMSO state per experiment.",
        "clock": "Time from post-sort re-culture in complete medium following 2-hour pulse and wash. Continuous drug exposure is absent from the count time series.",
        "dose": "8.5 µM rucaparib during pulse, PEO1 IC50 from the original Supplementary Fig. 5b. Zero during re-culture.",
        "state": "Total treated population and the separately sorted top/bottom 20% rucaparib fluorescence gates; record vehicle separately. Do not mix same-dose states or invent state-specific DMSO wells.",
        "readout": "Fig. 5g axis reads Nuclear count. Original values often decimal-valued per technical summary. The workbook provides three separate technical columns for each state at each time. No retained field coordinates, physical well addresses, documented number of fields or direct seeding-normalization denominator. Keep raw count values and original per-well scale.",
        "quantitative_support": {
            "biological_experiments": 3,
            "technical_wells_per_state_per_experiment": 3,
            "treated_states": 3,
            "primary_treated_experiment_states": 9,
            "unique_drugs": 1,
            "dmso_experiment_states": 3,
            "well_trajectories": 36,
            "early_hours": list(HOURS),
            "target_hour": 72,
        },
        "files": {
            str(p.relative_to(stage)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
        },
    }
    dest = stage / "frozen_London_source_registry.json"
    payload = json.dumps(registry, indent=2, sort_keys=True) + "\n"
    if dest.exists() and dest.read_text() != payload:
        raise ValueError("Existing registration differs")
    dest.write_text(payload)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    persist(p.parse_args().stage)
