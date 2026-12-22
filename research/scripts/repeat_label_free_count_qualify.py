"""Apply the THP1 authors' published well exclusions without using held measurements."""

import argparse
import json
import re
from pathlib import Path

from repeat_label_free_count_issue import digest, protected_json

BLANK = {"A1", "A12", "H1", "H12"}
ARTIFACT = {"A2", "A8", "B8", "B12", "E10", "E11", "E12", "F11", "F12", "H11"}


def well_role(field):
    m = re.fullmatch(r"([A-H])0?([1-9]|1[0-2])", field)
    if not m:
        raise ValueError(f"Invalid physical well {field}")
    key = m[1] + m[2]
    if key in BLANK:
        return "blank"
    return "artifact" if key in ARTIFACT else "seeded"


def qualify(roster):
    rows = [r for r in roster if r["site"] == "Wageningen"]
    if len(rows) != 96 or len({r["field"] for r in rows}) != 96:
        raise ValueError("Expected every physical well exactly once")
    selected = [r for r in rows if well_role(r["field"]) == "seeded"]
    return {
        "eligible": [r["field"] for r in selected],
        "eligible_calibration": [
            r["field"] for r in selected if r["role"] == "calibration"
        ],
        "eligible_held": [r["field"] for r in selected if r["role"] == "held"],
        "excluded": {
            r["field"]: well_role(r["field"])
            for r in rows
            if well_role(r["field"]) != "seeded"
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("original_notebook", type=Path)
    a = p.parse_args()
    roster = a.stage / "source_roster.json"
    original = a.original_notebook.read_text()
    section = original.split(
        "#filter out the background wells and wells with imaging artifacts"
    )[1].split("summarize(")[0]
    listed = set(re.findall(r'"([A-H]\d\d)"', section))
    if len(listed) != 14 or any(well_role(w) == "seeded" for w in listed):
        raise ValueError("Physical exclusions do not match author source")
    selection = qualify(json.loads(roster.read_text()))
    protected_json(
        a.stage / "wageningen_source_qualification.json",
        dict(
            selection,
            registry_sha256=digest(roster),
            codebook_sha256=digest(a.original_notebook),
            source="THP1 label-free figure 4 native well list",
            role="one-plate assay sensitivity",
        ),
    )
