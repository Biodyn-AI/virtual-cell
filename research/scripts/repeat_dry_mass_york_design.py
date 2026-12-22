"""Read only treatment labels and cell identifiers from the original figure-source workbook."""

import argparse
import csv
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

SHEETS = {
    4: ("231_Docetaxel", 30.0),
    7: ("MCF7_Docetaxel", 1.0),
    8: ("231_Doxorubicin", 1.0),
    17: ("231_Docetaxel", None),
    18: ("MCF7_Docetaxel", None),
    19: ("231_Doxorubicin", None),
}


def concentration(label, binary_positive):
    if label.casefold() in {"untreated", "control"}:
        return 0.0
    if label.casefold() == "treated" and binary_positive is not None:
        return binary_positive
    measure = re.fullmatch(r"([0-9.]+)\s*(nM|[uμµ]M)", label)
    if not measure:
        raise ValueError(f"Unknown source concentration label {label!r}")
    return float(measure[1]) * (0.001 if measure[2] == "nM" else 1.0)


def extracted_labels(workbook):
    labels = defaultdict(dict)
    with zipfile.ZipFile(workbook) as archive:
        strings = [
            "".join(node.itertext())
            for node in ET.fromstring(archive.read("xl/sharedStrings.xml"))
        ]
        for sheet, (panel, binary_positive) in SHEETS.items():
            member = f"xl/worksheets/sheet{sheet}.xml"
            # Every source row begins with a class label in A, followed by its
            # original cell identifier in B. Ignore computed features in C onward.
            with archive.open(member) as stream:
                pending = b""
                while chunk := stream.read(1024 * 1024):
                    pending += chunk
                    blocks = pending.split(b"</row>")
                    pending = blocks.pop()
                    for block in blocks:
                        a = re.search(
                            rb'<c r="A([0-9]+)"[^>]* t="s"[^>]*><v>(\d+)</v>', block
                        )
                        b = re.search(
                            rb'<c r="B([0-9]+)"[^>]* t="s"[^>]*><v>(\d+)</v>', block
                        )
                        if not a or not b or a[1] == b"1":
                            continue
                        label, cell = strings[int(a[2])], strings[int(b[2])]
                        key = re.search(r"^(\d{4})(?:\d{4})?_(?:AL_)?([A-H]\d+)_", cell)
                        if key is None:
                            raise ValueError(f"Unrecognized cell identifier {cell!r}")
                        dose = concentration(label, binary_positive)
                        claims = labels[panel, "".join(key.groups())]
                        if claims and dose not in claims:
                            raise ValueError(
                                f"Inconsistent source dose {panel} {cell} {claims} {dose}"
                            )
                        claims.setdefault(dose, set()).add(sheet)
    return labels


def write_map(workbook, expected_roster, output):
    labels = extracted_labels(workbook)
    pairs = sorted(
        (panel, Path(member).stem)
        for panel, _, _, member, *_ in json.loads(expected_roster.read_text())
    )
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["panel", "well_label", "arm", "drug", "dose_uM", "evidence"],
        )
        writer.writeheader()
        for pair in pairs:
            panel, well = pair
            drug = panel.split("_")[-1].lower()
            claims = labels.get(pair)
            if claims:
                dose, sheets = next(iter(claims.items()))
                arm = "untreated" if dose == 0 else "treated"
                evidence = "source_workbook_A_B_sheets_" + "_".join(
                    str(i) for i in sorted(sheets)
                )
            else:
                arm, dose, evidence = "unknown", "", "archive_panel_known_no_cell_label"
            writer.writerow(
                {
                    "panel": panel,
                    "well_label": well,
                    "arm": arm,
                    "drug": "none" if dose == 0 else drug if arm == "treated" else "",
                    "dose_uM": dose,
                    "evidence": evidence,
                }
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("expected_roster", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_map(args.workbook, args.expected_roster, args.output)
