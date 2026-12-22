"""Recover raw Pittsburgh fibroblast wells from physically truncated published acquisitions."""

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET
from repeat_dry_mass_score import immutable
from repeat_fibroblast_respiration_columbia import stage_cycles
from repeat_fibroblast_respiration_data import (
    date_roles,
    response_rows,
    sha,
    write_table,
)
from repeat_fibroblast_respiration_native import measured_rates


def identity(group):
    m = re.fullmatch(r"(\d+)\s*(.*)", group.strip())
    if not m:
        raise ValueError("Unresolved original fibroblast donor")
    return "FB" + m[1], m[2].strip() or "standard"


def project(root, stage):
    source = root / "pittsburgh"
    site = root / "transfer" / "Pittsburgh"
    site.mkdir(parents=True, exist_ok=True)
    records = json.loads((source / "registration.json").read_text())
    calendar = {}
    stages = {}
    paths = {}
    ids = {}
    for entry in records:
        raw = source / entry["filename"]
        if sha(raw) != entry["sha256"]:
            raise ValueError("Different deposited instrument file")
        doc = ET.fromstring(gzip.decompress(raw.read_bytes()))
        day = doc.findtext("LastRunOn")[:10].replace("-", "")
        barcode = doc.findtext("PlateBarcode")
        instr = [
            r
            for r in doc.findall("Protocol/*")
            if r.tag in ("InjectionInstruction", "MeasurementInstruction")
            and r.findtext("IsEnabled") != "false"
        ]
        steps = [r.findtext("InstructionName", "") for r in instr]
        counts = [int(r.findtext("LoopCount", "0")) for r in instr]
        protocol = stage_cycles(steps, counts)
        if protocol is None:
            raise ValueError("Incompatible original Pittsburgh procedure")
        key = day + "/" + barcode
        if key in paths:
            raise ValueError("Duplicate original plate")
        paths[key] = raw
        calendar[key] = day
        stages[key] = protocol
        ids[key] = entry["sha256"]
    roles = date_roles(calendar.values())
    if len(roles) != 6 or sum(v == "calibration" for v in roles.values()) != 2:
        raise ValueError("Different independent source schedule")
    csv_rows = []
    labels = []
    methods = {}
    if stage == "held":
        receipt = json.loads((root / "pittsburgh_seal.json").read_text())
        primary = root.parent / "2026-12-07-repeat-fibroblast-respiration"
        if (
            sha(site / "issued_forecasts.npz") != receipt["bank_sha256"]
            or sha(primary / "joint_seal.json") != receipt["primary_joint_sha256"]
            or sha(site / "source_registry.json") != receipt["source_registry_sha256"]
            or sha(root / "wave_concordance.json") != receipt["raw_concordance_sha256"]
            or sha(root / "wave_concordance_corrected.json")
            != receipt["saved_reference_review_sha256"]
        ):
            raise ValueError("The third-site receipt or original validation changed")
    for plate, raw in sorted(paths.items()):
        role = roles[calendar[plate]]
        base, after = stages[plate]
        body = raw.read_bytes()
        reduced, meta = measured_rates(body, base[-1])
        methods[plate] = meta
        if not reduced:
            continue
        wells = defaultdict(dict)
        for r in reduced:
            if r["cycle"] in base:
                wells[r["well"]][r["cycle"]] = r
        queries = []
        for well, by in sorted(wells.items()):
            if set(by) != set(base):
                continue
            groups = {r["culture"] for r in by.values()}
            if len(groups) != 1:
                raise ValueError("A physical well changed culture")
            group = groups.pop()
            donor, condition = identity(group)
            key = "Pittsburgh/" + plate + "/" + well
            out = {
                "well_id": key,
                "lab": "Pittsburgh",
                "plate": plate,
                "date": calendar[plate],
                "well": well,
                "donor": donor,
                "donor_resolved": True,
                "culture": group,
                "condition": condition,
                "role": role,
            }
            out.update({"basal" + str(i): by[k]["ocr"] for i, k in enumerate(base)})
            out.update({"minute" + str(i): by[k]["minute"] for i, k in enumerate(base)})
            csv_rows.append(out)
            queries.append(key)
        if role == ("held" if stage == "held" else "calibration"):
            later, _ = measured_rates(body, after[-1])
            found = defaultdict(dict)
            for r in later:
                if r["cycle"] in after:
                    found["Pittsburgh/" + plate + "/" + r["well"]][r["cycle"]] = r[
                        "ocr"
                    ]
            labels.extend(response_rows(found, queries, after, with_cycles=True))
    if stage == "early":
        write_table(site / "early.csv", csv_rows)
        write_table(site / "calibration_cycles.csv", labels)
        ordinary = [
            {k: v for k, v in row.items() if not k.startswith("cycle")}
            for row in labels
        ]
        write_table(site / "calibration.csv", ordinary)
        immutable(
            site / "source_registry.json",
            {
                "publisher_files": ids,
                "dates": roles,
                "physical_cycles": stages,
                "native_reader": methods,
                "early_sha256": sha(site / "early.csv"),
                "calibration_sha256": sha(site / "calibration.csv"),
                "calibration_cycles_sha256": sha(site / "calibration_cycles.csv"),
                "calibration_wells": len(labels),
                "held_early_wells": sum(x["role"] == "held" for x in csv_rows),
            },
        )
    else:
        write_table(site / "held.csv", labels)
        immutable(
            site / "truth.json",
            {
                "joint_sha256": sha(root / "pittsburgh_seal.json"),
                "held_sha256": sha(site / "held.csv"),
            },
        )
    print(stage, len(csv_rows), len(labels), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=("early", "held"))
    a = p.parse_args()
    project(a.root, a.stage)
