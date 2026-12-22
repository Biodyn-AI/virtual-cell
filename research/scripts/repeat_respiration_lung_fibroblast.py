"""Read the matched USC native plate and unnormalized Wave export at approved cycles."""

import argparse
from collections import defaultdict
from datetime import datetime
import json
import re
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd
from pancrispr_glioma_pilot_data import (
    contents,
    shared_strings,
    sheet_paths,
    table_rows,
)
from repeat_dry_mass_score import immutable
from repeat_fibroblast_respiration_columbia import stage_cycles
from repeat_fibroblast_respiration_data import (
    date_roles,
    response_rows,
    sha,
    write_table,
)


def culture_identity(label):
    if label.casefold() in {"", "background", "unassigned"}:
        return None
    match = re.fullmatch(r"(IMR90|WI38)_(U6|Alu)_(?:Rep)?(\d+)", label)
    if not match:
        raise ValueError(f"Unknown culture on the original plate: {label}")
    line, arm, replicate = match.groups()
    return line, arm, f"{line}_{arm}_Rep{replicate}"


def observations(rows, allowed):
    found = {}
    for cycle, well, label, read_value in rows:
        # The callable keeps the oxygen value inaccessible on all other cycles.
        if cycle not in allowed or culture_identity(label) is None:
            continue
        culture, rates = found.setdefault(well, (label, {}))
        if culture != label or cycle in rates:
            raise ValueError(f"Duplicate measurement or culture mismatch for {well}")
        rates[cycle] = read_value()
    return found


def rate_rows(book):
    strings = shared_strings(book)
    rows = table_rows(book, sheet_paths(book)["Rate"])
    _, first = next(rows)
    header = {contents(v, strings): k for k, v in first.items()}
    for _, cells in rows:
        cycle = contents(cells.get(header["Measurement"]), strings).strip()
        if not cycle:
            continue

        def value(c=cells.get(header["OCR"])):
            raw = contents(c, strings).strip()
            return np.nan if raw in ("", "NA", "N/A", "#N/A", "NaN") else float(raw)

        yield (
            int(float(cycle)),
            contents(cells.get(header["Well"]), strings),
            contents(cells.get(header["Group"]), strings),
            value,
        )


def metadata(native, book):
    with zipfile.ZipFile(native) as archive:
        root = ET.fromstring(archive.read("__ASSAYDATA__"))
    steps = [
        e
        for e in root.findall("Protocol/*")
        if e.tag in ("MeasurementInstruction", "InjectionInstruction")
        and e.findtext("IsEnabled") != "false"
    ]
    labels = [e.findtext("InstructionName") for e in steps]
    cycles = [int(e.findtext("LoopCount")) for e in steps]
    day = datetime.fromisoformat(root.findtext("LastRunOn")).strftime("%Y%m%d")
    barcode = root.findtext("Plate/Barcode")
    with zipfile.ZipFile(book) as z:
        sheets = sheet_paths(z)
        if not {"Assay Configuration", "Rate", "Normalized Rate"} <= set(sheets):
            raise ValueError(
                "The vendor export lacks distinct raw and normalized tables"
            )
        strings = shared_strings(z)
        entries = [
            {k: contents(v, strings).strip() for k, v in c.items()}
            for _, c in table_rows(z, sheets["Assay Configuration"])
        ]

    def following(label):
        values = [
            row.get(k + 1, "") for row in entries for k, v in row.items() if v == label
        ]
        if len(values) != 1:
            raise ValueError("Conflicting exported metadata for " + label)
        return values[0]

    where = next(
        i for i, row in enumerate(entries) if "Protocol Summary" in row.values()
    )
    heads = entries[where + 1]
    loop_row = next(
        row
        for row in entries[where + 2 : where + 12]
        if any(v.startswith("Cycles:") for v in row.values())
    )
    steps_wave = [
        (heads[k], int(loop_row[k].split(":")[1]))
        for k in sorted(heads)
        if loop_row.get(k, "").startswith("Cycles:")
    ]
    exported_day = datetime.strptime(following("Last Run"), "%Y-%m-%d %H:%M").strftime(
        "%Y%m%d"
    )
    if (
        steps_wave != list(zip(labels, cycles))
        or following("Plate Barcode") != barcode
        or day != exported_day
    ):
        raise ValueError("Original acquisition and Wave export disagree")
    base, after = stage_cycles(labels, cycles)
    return barcode, day, base, after, following("Plate Validity")


def usc_responses(measured, ids, cycles):
    """The USC transfer registers a two-of-three median for intermittent missing readings."""
    rows = response_rows(measured, ids, cycles, with_cycles=True)
    for row in rows:
        if row["measured_cycles"] == 2:
            row["response"] = row["available_cycle_median"]
    return rows


def source_tables(root, stage):
    site = root / "local" / "USC"
    site.mkdir(exist_ok=True, parents=True)
    physical = json.loads((root / "source_receipt.json").read_text())
    for name, record in physical["files"].items():
        if sha(root / "source" / name) != record["sha256"]:
            raise ValueError("Deposited original changed: " + name)
    if stage == "held":
        seal = json.loads((root / "usc_seal.json").read_text())
        if sha(site / "source_registry.json") != seal["local_registry_sha256"]:
            raise ValueError("Physical registry changed")
        for path, digest in seal["banks"].items():
            if sha(root / path) != digest:
                raise ValueError("Changed forecasts")
    roster, targets, plates = [], [], {}
    for native in sorted((root / "source").glob("*.xflr")):
        workbook = native.with_suffix(".xlsx")
        barcode, day, base, after, validity = metadata(native, workbook)
        plates[barcode] = dict(
            day=day, base=base, after=after, validity=validity, workbook=workbook.name
        )
    roles = date_roles(p["day"] for p in plates.values())
    for plate, record in plates.items():
        day = record["day"]
        role = roles[day]
        if stage == "held" and role != "held":
            continue
        base, after = record["base"], record["after"]
        read_late = role == ("held" if stage == "held" else "calibration")
        allowed = set(base) | (set(after) if read_late else set())
        with zipfile.ZipFile(root / "source" / record["workbook"]) as workbook:
            wells = observations(rate_rows(workbook), allowed)
        measured = {}
        ids = []
        for well, (label, rates) in sorted(wells.items()):
            if not all(np.isfinite(rates.get(k, np.nan)) for k in base):
                continue
            line, arm, culture = culture_identity(label)
            key = f"USC/{plate}/{well}"
            roster.append(
                dict(
                    well_id=key,
                    lab="USC",
                    plate=plate,
                    date=day,
                    well=well,
                    donor=line,
                    donor_resolved=True,
                    culture=culture,
                    condition=arm,
                    role=role,
                    **{f"basal{j}": rates[k] for j, k in enumerate(base)},
                )
            )
            if read_late:
                ids.append(key)
                measured[key] = rates
        targets.extend(usc_responses(measured, ids, after))
    if stage == "held":
        path = site / "held.csv"
        write_table(path, targets)
        immutable(
            site / "truth.json",
            dict(joint_sha256=sha(root / "usc_seal.json"), held_sha256=sha(path)),
        )
        return
    write_table(site / "early.csv", roster)
    write_table(site / "calibration_cycles.csv", targets)
    write_table(
        site / "calibration.csv",
        [{k: v for k, v in r.items() if not k.startswith("cycle")} for r in targets],
    )
    immutable(
        site / "source_registry.json",
        dict(
            plates=plates,
            dates=roles,
            rows=len(roster),
            calibration=len(targets),
            source_sha256=sha(root / "source_receipt.json"),
            early_sha256=sha(site / "early.csv"),
            calibration_sha256=sha(site / "calibration.csv"),
            cycles_sha256=sha(site / "calibration_cycles.csv"),
        ),
    )


def augmented_history(root, primary):
    folder = root / "augmented" / "USC"
    folder.mkdir(exist_ok=True, parents=True)
    banks = defaultdict(list)
    for site, path in [(s, primary / s) for s in ("Munich", "Columbia")] + [
        ("USC", root / "local" / "USC")
    ]:
        early = pd.read_csv(
            path / "early.csv",
            dtype={"date": str, "donor": str},
            float_precision="round_trip",
        )
        if site != "USC":
            early = early[early.role.eq("calibration")].copy()
        for column in ("donor", "culture", "condition", "plate"):
            early[column] = site + "/" + early[column].astype(str)
        banks["early"].append(early)
        permitted = set(early.loc[early.role.eq("calibration"), "well_id"])
        for name in ("calibration", "calibration_cycles"):
            known = pd.read_csv(path / (name + ".csv"), float_precision="round_trip")
            if set(known.well_id) != permitted:
                raise ValueError("Incomplete historical roster at " + site)
            banks[name].append(known)
    for name, panels in banks.items():
        frame = pd.concat(panels, ignore_index=True)
        if frame.well_id.duplicated().any():
            raise ValueError("Duplicate physical well")
        frame.to_csv(folder / (name + ".csv"), index=False)
    return {name: sum(map(len, rows)) for name, rows in banks.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=("early", "held", "augment"))
    p.add_argument("--primary", type=Path)
    a = p.parse_args()
    if a.stage == "augment":
        print(augmented_history(a.root, a.primary))
    else:
        source_tables(a.root, a.stage)
