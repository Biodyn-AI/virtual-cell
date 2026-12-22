"""Issue six prefix readings and separate physical uncoupler response measurements."""

import argparse
import csv
import gzip
import io
import json
import math
import re
import statistics
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path
from repeat_dry_mass_score import immutable
from repeat_fibroblast_respiration_columbia import (
    contents,
    shared_strings,
    sheet_paths,
    table_rows,
    stage_cycles,
)
from repeat_fibroblast_respiration_data import sha, verify_joint, write_table
from repeat_fibroblast_respiration_injection import port_contents


def capacity_cycles(labels, counts):
    stages = stage_cycles(labels, counts)
    if stages is None:
        return None
    phases = [
        (re.sub(r"[^a-z]", "", label.lower()), n)
        for label, n in zip(labels, counts, strict=True)
        if n > 0
    ]
    start = 1 if phases[0][0] == "initialmeasurement" else 0
    if (
        len(phases) < start + 3
        or phases[start + 2][0] != "fccp"
        or phases[start + 2][1] < 3
    ):
        return None
    first = 1 + sum(n for _, n in phases[: start + 2])
    return stages[1], (first, first + 1, first + 2)


def save_reading(found, well, cycle, number):
    if cycle in found[well]:
        raise ValueError("Duplicate physical well/cycle")
    if number not in ("", "NA", "NaN", "nan"):
        found[well][cycle] = float(number)
    else:
        found[well][cycle] = float("nan")


def munich_cycles(rows, roles, stage):
    found = defaultdict(dict)
    for row in rows:
        well = "Munich/" + row["plate_id"] + "/" + row["well"]
        if well not in roles:
            continue
        interval, treatment, cycle = row["Interval"], row["Treat"], int(row["time"])
        prefix = (
            stage == "early"
            and (interval, treatment) == ("Int2", "OLIGOMYCIN")
            and cycle in (4, 5, 6)
        )
        target = (
            roles[well] == ("held" if stage == "held" else "calibration")
            and (interval, treatment) == ("Int3", "FCCP")
            and cycle in (7, 8, 9)
        )
        if prefix or target:
            save_reading(found, well, cycle, row["OCR"])
    return found


def wave_cycles(book, plate, roles, stage, leak, stimulated):
    found = defaultdict(dict)
    strings = shared_strings(book)
    for row, cells in table_rows(book, sheet_paths(book)["Rate"]):
        if row == 1:
            header = {contents(v, strings): k for k, v in cells.items()}
            if not {"OCR", "Well", "Measurement"} <= set(header):
                raise ValueError("Unsupported Wave rate sheet")
            continue

        def value(key):
            return contents(cells.get(header[key]), strings).strip()

        n = value("Measurement")
        if not n:
            continue
        cycle = int(float(n))
        if cycle not in (*leak, *stimulated):
            continue
        well = "Columbia/" + plate + "/" + value("Well")
        if well not in roles:
            continue
        prefix = stage == "early" and cycle in leak
        target = (
            roles[well] == ("held" if stage == "held" else "calibration")
            and cycle in stimulated
        )
        if prefix or target:
            save_reading(found, well, cycle, value("OCR"))
    return found


def injection_groups(native):
    doc = ET.fromstring(gzip.decompress(native))
    rows = []
    for step in doc.findall("Protocol/InjectionInstruction"):
        if step.findtext("IsEnabled") == "false":
            continue
        label = re.sub(r"[^a-z]", "", step.findtext("InstructionName", "").lower())
        if label not in ("oligo", "oligomycin", "oligomycina", "fccp"):
            continue
        ports = {v.text for v in step.findall("AssociatedPorts/PortLocations")}
        central = doc.find("AssayStrategies/InjectionStrategy")
        rows.append(
            {
                "stage": label,
                "ports": sorted(ports),
                "plate": port_contents(central, ports) if central is not None else [],
                "groups": {
                    g.findtext("GroupName", ""): port_contents(g, ports)
                    for g in doc.findall("Groups/WellGroup")
                    if g.findtext("IsBackground") != "true"
                },
            }
        )
        if label == "fccp":
            break
    return rows


def challenge_evidence(sources, culture):
    """Prefer the physical culture's port assignment when both levels are available."""
    levels = []
    for experiment in sources:
        for expected in ("oligo", "fccp"):
            matches = [s for s in experiment if s["stage"].startswith(expected)]
            if not matches:
                levels.append("stage")
                continue
            for entry in matches:
                local = entry["groups"].get(culture, [])
                contents = local or entry["plate"]
                observed = {
                    v["ReagentName"].strip().casefold()
                    for v in contents
                    if v["ReagentName"].strip()
                }
                if observed and not all(s.startswith(expected) for s in observed):
                    return "conflicting_reagent"
                levels.append(
                    "culture"
                    if local and observed
                    else "plate" if observed else "stage"
                )
    if not levels or "stage" in levels:
        return "named_stages_only"
    return "includes_plate_strategy" if "plate" in levels else "both_culture_ports"


def project(root, primary, site, stage):
    # The preceding endpoint supplies the new input and has its own independent freeze.
    earlier = verify_joint(primary)
    proof = verify_joint(root) if stage == "held" else None
    out = root / site
    out.mkdir(parents=True, exist_ok=True)
    physical = primary / site / "early.csv"
    if stage == "held":
        registered = json.loads((out / "source_registry.json").read_text())
        if sha(out / "early.csv") != registered["early_sha256"]:
            raise ValueError("Different receiving cohort")
        physical = out / "early.csv"
    with physical.open() as stream:
        roster = list(csv.DictReader(stream))
    roles = {
        r["well_id"]: r["role"] for r in roster if r["role"] in ("held", "calibration")
    }
    clocks = {}
    evidence = {}
    audit = {}
    original = json.loads((primary / site / "source_registry.json").read_text())
    if site == "Munich":
        f = primary / "source/Munich/pone.0199938.s004.txt"
        if sha(f) != json.loads((f.parent / "raw_sha256.json").read_text())[f.name]:
            raise ValueError("Original Munich source changed")
        with f.open() as stream:
            found = munich_cycles(csv.DictReader(stream, delimiter="\t"), roles, stage)
        clocks = {r["plate"]: ((4, 5, 6), (7, 8, 9)) for r in roster}
    else:
        f = primary / "source/Columbia/Seahorse_bioenergetics_raw_data.zip"
        if sha(f) != original["original_sha256"]:
            raise ValueError("Original Columbia source changed")
        found = {}
        with zipfile.ZipFile(f) as raw:
            for plate, v in original["matched_plates"].items():
                config = v["config"]
                clock = capacity_cycles(config["protocol"], config["cycles"])
                if clock is None:
                    continue
                clocks[plate] = clock
                if stage == "early":
                    evidence[plate] = [
                        injection_groups(raw.read(n)) for n in v["originals"]
                    ]
                with zipfile.ZipFile(io.BytesIO(raw.read(v["export"]))) as book:
                    found.update(wave_cycles(book, plate, roles, stage, *clock))
    early = []
    targets = []
    for row in roster:
        ident = row["well_id"]
        plate = row["plate"]
        if ident not in roles or plate not in clocks:
            continue
        leak, target = clocks[plate]
        readings = found.get(ident, {})
        if stage == "early":
            vals = [readings.get(n, float("nan")) for n in leak]
            if not all(map(math.isfinite, vals)):
                continue
            level = (
                challenge_evidence(evidence[plate], row["culture"])
                if site == "Columbia"
                else "published_well_treatment"
            )
            early.append(
                {
                    **row,
                    "challenge_evidence": level,
                    **{"leak" + str(i): v for i, v in enumerate(vals)},
                }
            )
        if roles[ident] != ("held" if stage == "held" else "calibration"):
            continue
        vals = [readings.get(n, float("nan")) for n in target]
        complete = all(map(math.isfinite, vals))
        targets.append(
            {
                "well_id": ident,
                "response": statistics.median(vals) if complete else float("nan"),
                "peak": max(vals) if complete else float("nan"),
                "measured": sum(map(math.isfinite, vals)),
                **{"cycle" + str(i): v for i, v in enumerate(vals)},
            }
        )
    if stage == "early":
        write_table(out / "early.csv", early)
        write_table(out / "calibration.csv", targets)
        if site == "Columbia":
            immutable(out / "injection_metadata.json", evidence)
        audit = {
            "prior_joint_sha256": earlier,
            "source_sha256": sha(f),
            "prior_source_registry_sha256": sha(
                primary / site / "source_registry.json"
            ),
            "clocks": clocks,
            "early_sha256": sha(out / "early.csv"),
            "calibration_sha256": sha(out / "calibration.csv"),
            "enrolled": len(early),
            "held": sum(r["role"] == "held" for r in early),
        }
        if site == "Columbia":
            audit["injection_metadata_sha256"] = sha(out / "injection_metadata.json")
        immutable(out / "source_registry.json", audit)
    else:
        write_table(out / "held.csv", targets)
        immutable(
            out / "truth.json",
            {"joint_sha256": proof, "held_sha256": sha(out / "held.csv")},
        )
    print(site, stage, len(early), len(targets), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("primary", type=Path)
    p.add_argument("site", choices=("Munich", "Columbia"))
    p.add_argument("stage", choices=("early", "held"))
    a = p.parse_args()
    project(a.root, a.primary, a.site, a.stage)
