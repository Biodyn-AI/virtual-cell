"""Read original Columbia Wave metadata and only the permitted well-level response cells."""

import argparse
import datetime as dt
import gzip
import io
import json
import math
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

from pancrispr_glioma_pilot_data import (
    contents,
    shared_strings,
    sheet_paths,
    table_rows,
)
from repeat_fibroblast_respiration_data import (
    date_roles,
    response_rows,
    sha,
    verify_joint,
    write_table,
)


def donors(text):
    found = set()
    for match in re.finditer(r"h\s*fb\s*[-_#]?\s*(\d+(?:\s*[,/]\s*\d+)*)", text, re.I):
        found.update("hFB" + n for n in re.findall(r"\d+", match.group(1)))
    return sorted(found)


def donor_name(group, assay):
    identities = donors(group) or donors(assay)
    return identities[0] if len(identities) == 1 else ""


def stage_cycles(labels, counts):
    phases = [
        (re.sub(r"[^a-z]", "", label.lower()), n)
        for label, n in zip(labels, counts, strict=True)
        if n > 0
    ]
    offset = 0
    if phases and phases[0][0] == "initialmeasurement":
        offset = phases[0][1]
        phases = phases[1:]
    if len(phases) < 2 or phases[0][0] not in (
        "baseline",
        "basal",
        "baselinerespiration",
        "basalrespiration",
    ):
        return None
    if (
        phases[1][0] not in ("oligo", "oligomycin", "oligomycina")
        or min(phases[0][1], phases[1][1]) < 3
    ):
        return None
    count = offset + phases[0][1]
    return (count - 2, count - 1, count), (count + 1, count + 2, count + 3)


def protected_dates(roles, exposed):
    return {
        date: ("previously_opened" if role == "held" and date in exposed else role)
        for date, role in roles.items()
    }


def configuration(book):
    sheets = sheet_paths(book)
    if "Rate" not in sheets or "Assay Configuration" not in sheets:
        return None
    strings = shared_strings(book)
    entries = []
    for _, cells in table_rows(book, sheets["Assay Configuration"]):
        entries.append({k: contents(v, strings).strip() for k, v in cells.items()})
    decl = {}
    for i, rec in enumerate(entries):
        labels = {v: k for k, v in rec.items() if v}
        for field in (
            "Assay Name",
            "Last Run",
            "Plate Barcode",
            "Instrument Serial",
            "Background Correction",
        ):
            if field in labels:
                decl[field] = rec.get(labels[field] + 1, "")
        if "Protocol Summary" in labels:
            hdr = entries[i + 1]
            idx = sorted(k for k in hdr if hdr[k])
            loops = next(
                (
                    v
                    for v in entries[i + 2 : i + 12]
                    if any(str(x).lower().startswith("cycles:") for x in v.values())
                ),
                {},
            )
            label = [hdr[k] for k in idx]
            count = [
                (
                    int(loops[k].split(":")[1].strip())
                    if loops.get(k, "").lower().startswith("cycles:")
                    else 0
                )
                for k in idx
            ]
            decl["protocol"] = label
            decl["cycles"] = count
            decl["stages"] = stage_cycles(label, count)
    if not decl.get("Assay Name") or not decl.get("Last Run") or "stages" not in decl:
        raise ValueError("Missing original Wave acquisition metadata")
    raw_time = decl["Last Run"]
    for fmt in (
        "%m/%d/%Y %I:%M %p",
        "%m/%d/%Y %H:%M",
        "%m/%d/%Y %I:%M:%S %p",
        "%m/%d/%Y",
    ):
        try:
            decl["date"] = dt.datetime.strptime(raw_time, fmt).strftime("%Y%m%d")
            break
        except ValueError:
            continue
    if "date" not in decl:
        raise ValueError("Unrecognized documented acquisition time " + raw_time)
    return decl


def raw_inventory(z):
    native = {}
    exports = {}
    for nm in z.namelist():
        if nm.startswith("__MACOSX/") or "/._" in nm:
            continue
        if nm.lower().endswith(".asyr"):
            r = ET.fromstring(gzip.decompress(z.read(nm)))
            steps = [
                v
                for v in r.findall("Protocol/*")
                if v.tag in ("MeasurementInstruction", "InjectionInstruction")
                and v.findtext("IsEnabled") != "false"
            ]
            labels = [v.findtext("InstructionName", "") for v in steps]
            counts = [int(v.findtext("LoopCount", "0")) for v in steps]
            native[nm] = {
                "assay": r.findtext("Name"),
                "run": r.findtext("LastRunOn"),
                "plate_barcode": r.findtext("PlateBarcode"),
                "protocol": labels,
                "cycles": counts,
                "stages": stage_cycles(labels, counts),
                "groups": [
                    x.findtext("GroupName") for x in r.findall("Groups/WellGroup")
                ],
            }
        if nm.lower().endswith(".xlsx"):
            with zipfile.ZipFile(io.BytesIO(z.read(nm))) as workbook:
                info = configuration(workbook)
            if info is not None:
                exports[nm] = info
    return native, exports


def project(root, stage):
    source = root / "source/Columbia"
    out = root / "Columbia"
    out.mkdir(exist_ok=True)
    file = source / "Seahorse_bioenergetics_raw_data.zip"
    if sha(file) != json.loads((source / "raw_sha256.json").read_text())[file.name]:
        raise ValueError("Source archive changed")
    token = verify_joint(root) if stage == "held" else None
    with zipfile.ZipFile(file) as repo:
        native, exports = raw_inventory(repo)
        dates = {v["date"] for v in exports.values() if v["stages"]}
        dates.update(
            v["run"][:10].replace("-", "") for v in native.values() if v["stages"]
        )
        roles = protected_dates(
            date_roles(dates),
            set(json.loads((out / "exposed_calibration_dates.json").read_text())),
        )
        evidence = {}
        source_files = {}
        plates = {}
        roster = []
        targets = []
        unknown = 0
        for member, x in sorted(exports.items()):
            if not x["stages"]:
                continue
            base, future = map(tuple, x["stages"])
            date = x["date"]
            role = roles[date]
            if role == "previously_opened":
                continue
            name = x["Assay Name"]
            barcode = x.get("Plate Barcode") or name
            plate = date + "/" + barcode
            if plate in plates:
                raise ValueError(
                    "Two Wave exports report the same physical plate: "
                    + repr((plates[plate], member))
                )
            plates[plate] = member
            same = [
                nm
                for nm, d in native.items()
                if d["run"][:10].replace("-", "") == date
                and (
                    (d["plate_barcode"] and d["plate_barcode"] == barcode)
                    or d["assay"].casefold() == name.casefold()
                )
            ]
            if same and not all(
                tuple(map(tuple, native[nm]["stages"] or [])) == (base, future)
                for nm in same
            ):
                raise ValueError("Native protocol and Wave export disagree")
            source_files[plate] = {"export": member, "originals": same, "config": x}
            rates = defaultdict(dict)
            late = defaultdict(dict)
            wells = {}
            with zipfile.ZipFile(io.BytesIO(repo.read(member))) as book:
                strings = shared_strings(book)
                sheet = sheet_paths(book)["Rate"]
                header = {}
                for row, cells in table_rows(book, sheet):
                    if row == 1:
                        header = {contents(v, strings): k for k, v in cells.items()}
                        if (
                            not {"Measurement", "Well", "Group", "Time", "OCR"}
                            <= header.keys()
                        ):
                            raise ValueError("Changed Wave rate columns")
                        continue

                    def val(k):
                        return contents(cells.get(header[k]), strings).strip()

                    cycle = val("Measurement")
                    if not cycle:
                        continue
                    cycle = int(float(cycle))
                    if cycle not in base and not (
                        cycle in future
                        and role == ("held" if stage == "held" else "calibration")
                    ):
                        continue
                    well = val("Well")
                    group = val("Group")
                    if not group or group.lower() in (
                        "background",
                        "unassigned",
                        "unassigned well",
                        "unselected well",
                    ):
                        continue
                    ident = "Columbia/" + plate + "/" + well
                    try:
                        value = float(val("OCR"))
                    except ValueError:
                        if val("OCR") not in ("", "NA", "N/A", "#N/A", "NaN"):
                            raise
                        value = float("nan")
                    if cycle in base:
                        if cycle in rates[ident]:
                            raise ValueError("Duplicate basal observation")
                        rates[ident][cycle] = (value, float(val("Time")))
                        if ident in wells and wells[ident] != (well, group):
                            raise ValueError("Physical well changed identity")
                        wells[ident] = (well, group)
                    else:
                        if cycle in late[ident]:
                            raise ValueError("Duplicate response")
                        late[ident][cycle] = value
            ids = []
            for ident, v in sorted(rates.items()):
                if not all(j in v and math.isfinite(v[j][0]) for j in base):
                    continue
                well, group = wells[ident]
                donor = donor_name(group, name)
                unknown += not bool(donor)
                record = {
                    "well_id": ident,
                    "lab": "Columbia",
                    "plate": plate,
                    "date": date,
                    "well": well,
                    "donor": donor or "unresolved/" + plate + "/" + group,
                    "donor_resolved": bool(donor),
                    "culture": group,
                    "condition": group,
                    "role": role,
                }
                record.update({"basal" + str(j): v[k][0] for j, k in enumerate(base)})
                record.update({"minute" + str(j): v[k][1] for j, k in enumerate(base)})
                roster.append(record)
                if role == ("held" if stage == "held" else "calibration"):
                    ids.append(ident)
            targets.extend(
                response_rows(late, ids, future, stage == "calibration_cycles")
            )
        evidence = {
            "all_native_acquisitions": native,
            "wave_exports": exports,
            "matched_plates": source_files,
            "dates": roles,
            "missing_explicit_donor_id": unknown,
            "original_sha256": sha(file),
            "available_early_wells": len(roster),
        }
    if stage == "early":
        write_table(out / "early.csv", roster)
        write_table(out / "calibration.csv", targets)
        evidence.update(
            {
                "early_sha256": sha(out / "early.csv"),
                "calibration_sha256": sha(out / "calibration.csv"),
            }
        )
        (out / "source_registry.json").write_text(
            json.dumps(evidence, indent=2, sort_keys=True) + "\n"
        )
    elif stage == "calibration_cycles":
        write_table(out / "calibration_cycles.csv", targets)
    else:
        write_table(out / "held.csv", targets)
        (out / "truth.json").write_text(
            json.dumps({"joint_sha256": token, "held_sha256": sha(out / "held.csv")})
            + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=("early", "held", "calibration_cycles"))
    a = p.parse_args()
    project(a.root, a.stage)
