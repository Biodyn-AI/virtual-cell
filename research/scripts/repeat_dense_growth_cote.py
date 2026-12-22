"""Read registered early original Côte d'Azur melanoma field counts from Fig. 2C."""

import argparse
import csv
import hashlib
import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

HOURS = (0, 12, 24, 36, 48)
TREATMENTS = (
    ("Vehicle", "control", "vehicle", 0),
    ("BRAFi", "single", "vemurafenib", 5),
    ("BRAFi + MEKi", "combination", "vemurafenib + trametinib", 2),
)


def nuclear_count(value):
    """Preserve the authors' unexplained trailing asterisk separately."""
    if value is None:
        return None, False
    if not re.fullmatch(r"[0-9]+\*?", value):
        raise ValueError(f"Unrecognized source count encoding {value!r}")
    return int(value.rstrip("*")), value.endswith("*")


def original(stage, hours):
    archive = next((stage / "source_sealed").glob("*002.zip"))
    rows = []
    with zipfile.ZipFile(archive) as outer:
        inner_name = "Source_data_Figure_2/Sources_data_Figure_2C.xlsx"
        inner = outer.read(inner_name)
    with zipfile.ZipFile(io.BytesIO(inner)) as workbook:
        strings = [
            "".join(el.itertext())
            for el in ET.fromstring(workbook.read("xl/sharedStrings.xml"))
        ]
        for sheet, substrate in enumerate(("Plastic", "Coll1", "FRC"), start=1):
            # Conditions begin at Excel columns B, AH and BN. The original workbook
            # merges these titles above 32 sequential, individually unlabeled entries.
            records = []
            for label, arm, drug, dose in TREATMENTS:
                for column in range(1, 33):
                    records.append(
                        {
                            "site": "CoteAzur-DDR",
                            "plate": f"Fig2C-{substrate}",
                            "line": "1205Lu",
                            "drug": drug,
                            "dose": dose,
                            "second_dose_uM": 0.01 if arm == "combination" else "",
                            "well": f"{label}/column{column:02d}",
                            "acquisition": "Fig2C-representative",
                            "cohort": "single representative melanoma experiment",
                            "background": substrate,
                            "condition": label,
                            "arm": arm,
                            "fields": "source field column; well identity unknown",
                            "measurement_scale": "NucLight red nuclear objects per field",
                            "replicate_type": "anonymous field series, source well and experiment assignment unavailable",
                        }
                    )
            root = ET.fromstring(workbook.read(f"xl/worksheets/sheet{sheet}.xml"))
            for row in root.findall(".//{*}row"):
                cells = row.findall("{*}c")
                if not cells or cells[0].get("t") == "s":
                    continue
                t = cells[0].findtext("{*}v")
                if t is None or t not in {str(h) for h in hours}:
                    continue
                if len(cells) != 97:
                    raise ValueError("Incomplete original treatment blocks")
                for c, rec in zip(cells[1:], records, strict=True):
                    value = c.findtext("{*}v")
                    original = strings[int(value)] if c.get("t") == "s" else value
                    rec[f"count{t}"], rec[f"star{t}"] = nuclear_count(original)
            if any(f"count{h}" not in row for row in records for h in hours):
                raise ValueError("Missing sheet clock")
            rows.extend(records)
    return rows, archive, inner_name, inner


def project(stage):
    rows, archive, inner_name, inner = original(stage, HOURS)
    common = [k for k in rows[0] if not k.startswith(("count", "star"))]
    for name, hours in (
        ("early_nuclear_counts.csv", (24, 48)),
        ("early_five_clocks.csv", HOURS),
    ):
        with (stage / name).open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=common
                + [f"{prefix}{h}" for prefix in ("count", "star") for h in hours],
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(rows)
    files = [
        archive,
        *sorted((stage / "source_metadata").glob("*")),
        stage / "early_nuclear_counts.csv",
        stage / "early_five_clocks.csv",
    ]
    registry = {
        "family": 23,
        "status": "prespecified single-acquisition sensitivity",
        "source": "https://doi.org/10.15252/emmm.201911814",
        "original_member": inner_name,
        "member_sha256": hashlib.sha256(inner).hexdigest(),
        "early_clocks": list(HOURS),
        "target_clock": 72,
        "agents": "5 µM vemurafenib and matched vehicle. Report 2 µM vemurafenib plus 0.01 µM trametinib separately.",
        "groups": "1205Lu melanoma cells on plastic, collagen I or fibroblast-derived FRC extracellular matrix. Three matched single-agent groups, three vehicle groups, three combination groups.",
        "independence": "Fig. 2C local time series from a representative experiment. Methods describe triplicate wells, four fields per well. Workbook deposits 32 anonymous field columns per condition without well, plate or experiment identifiers. Forecast the condition mean; columns do not supply 32 independent experiments.",
        "source_annotation": "Trailing asterisks have no documented explanation in the workbook. Preserve numeric values and flags. Repeat condition-mean summaries omitting flagged values, without modifying forecasts.",
        "field_series": len(rows),
        "series_early_with_asterisk": sum(
            any(r[f"star{h}"] for h in HOURS) for r in rows
        ),
        "files": {
            str(p.relative_to(stage)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
        },
    }
    dest = stage / "frozen_CoteAzur_source_registry.json"
    payload = json.dumps(registry, indent=2, sort_keys=True) + "\n"
    if dest.exists() and dest.read_text() != payload:
        raise ValueError("Existing registration differs")
    dest.write_text(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    project(parser.parse_args().stage)
