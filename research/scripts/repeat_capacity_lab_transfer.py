"""Transfer a masked respiratory capacity forecast to two outcome-free laboratories."""

import gzip
import json
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd

from repeat_dry_mass_score import immutable
from repeat_fibroblast_respiration_data import response_rows, sha, write_table
from repeat_fibroblast_respiration_native import measured_rates
from repeat_fibroblast_respiration_score import inputs
from repeat_respiration_lung_fibroblast import observations, rate_rows
from repeat_respiratory_capacity_data import (
    capacity_cycles,
    challenge_evidence,
    injection_groups,
)


SITES = ("Pittsburgh", "USC")
SOURCES = {
    "Pittsburgh": (
        "2026-12-07-repeat-respiration-native-source",
        "transfer",
        "pittsburgh_seal.json",
    ),
    "USC": ("2026-12-07-repeat-respiration-imr90", "local", "usc_seal.json"),
}
CAPACITY = "2026-12-07-repeat-respiratory-capacity"


def verify_transfer(root):
    seal = json.loads((root / "joint_seal.json").read_text())
    if set(seal["banks"]) != set(SITES):
        raise ValueError("Both receiving laboratories must be frozen")
    for path, digest in seal["files"].items():
        if sha(root / path) != digest:
            raise ValueError("Changed transfer source or fitted model: " + path)
    for site, digest in seal["banks"].items():
        if sha(root / site / "issued.npz") != digest:
            raise ValueError("Changed receiving forecast: " + site)
    return sha(root / "joint_seal.json")


def namespaced(frame):
    frame = frame.copy()
    for key in ("donor", "plate"):
        frame[key] = frame.lab + "/" + frame[key]
    return frame


def history_rows(roster, labels):
    candidate = roster.loc[roster.role.eq("calibration")]
    if labels.well_id.duplicated().any() or not set(labels.well_id) <= set(
        candidate.well_id
    ):
        raise ValueError("Unexpected held or duplicate training label")
    accepted = candidate.loc[~candidate.challenge_evidence.eq("conflicting_reagent")]
    return namespaced(accepted), labels[labels.well_id.isin(accepted.well_id)].copy()


def join_prefix(roster, cycles):
    if set(cycles.well_id) != set(roster.well_id):
        raise ValueError("Earlier phase does not cover the original well roster")
    names = {f"cycle{i}": f"leak{i}" for i in range(3)}
    prefix = roster.merge(
        cycles[["well_id", *names]].rename(columns=names),
        on="well_id",
        validate="one_to_one",
    )
    required = [*names.values(), *(f"basal{i}" for i in range(3))]
    return prefix.loc[np.isfinite(prefix[required]).all(axis=1)].assign(role="held")


def original_plates(source, site):
    if site == "Pittsburgh":
        folder = source / "pittsburgh"
        files = {
            r["filename"]: r["sha256"]
            for r in json.loads((folder / "registration.json").read_text())
        }
    else:
        folder = source / "source"
        files = {
            k: v["sha256"]
            for k, v in json.loads((source / "source_receipt.json").read_text())[
                "files"
            ].items()
        }
    records = {}
    for name, digest in files.items():
        path = folder / name
        if path.suffix not in (".xflr", ".asyr"):
            continue
        if sha(path) != digest:
            raise ValueError("Different native acquisition: " + name)
        if site == "USC":
            with zipfile.ZipFile(path) as archive:
                body = archive.read("__ASSAYDATA__")
            workbook = path.with_suffix(".xlsx")
            if sha(workbook) != files[workbook.name]:
                raise ValueError("Changed USC vendor workbook")
            native = gzip.compress(body, mtime=0)
        else:
            native = path.read_bytes()
            body = gzip.decompress(native)
        doc = ET.fromstring(body)
        steps = [
            v
            for v in doc.findall("Protocol/*")
            if v.tag in ("MeasurementInstruction", "InjectionInstruction")
            and v.findtext("IsEnabled") != "false"
        ]
        phases = capacity_cycles(
            [v.findtext("InstructionName") for v in steps],
            [int(v.findtext("LoopCount")) for v in steps],
        )
        if phases != ((4, 5, 6), (7, 8, 9)):
            raise ValueError("Different original six-cycle protocol")
        date = doc.findtext("LastRunOn")[:10].replace("-", "")
        plate = (
            doc.findtext("Plate/Barcode")
            if site == "USC"
            else date + "/" + doc.findtext("PlateBarcode")
        )
        if plate in records:
            raise ValueError("Duplicate original physical plate")
        records[plate] = {
            "native": name,
            "native_sha256": digest,
            "date": date,
            "injections": injection_groups(native),
        }
        if site == "USC":
            records[plate].update(
                workbook=workbook.name, workbook_sha256=files[workbook.name]
            )
    return folder, records


def registry_group_label(culture, native_groups):
    """Resolve the two vendor spellings of an enrolled USC culture."""
    if culture in native_groups:
        return culture
    label, separator, replicate = culture.rpartition("_Rep")
    if separator and replicate.isdigit() and f"{label}_{replicate}" in native_groups:
        return f"{label}_{replicate}"
    # Plate-level injection evidence is still available for an unlisted group.
    return culture


def transfer_prefix(root, site):
    key, arm, earlier = SOURCES[site]
    source = root.parent / key
    folder = source / arm / site
    seal = json.loads((source / earlier).read_text())
    original = json.loads((folder / "source_registry.json").read_text())
    stamp = json.loads((folder / "truth.json").read_text())
    if (
        sha(folder / "source_registry.json")
        != seal["local_registry_sha256" if site == "USC" else "source_registry_sha256"]
        or stamp["joint_sha256"] != sha(source / earlier)
        or stamp["held_sha256"] != sha(folder / "held.csv")
        or original["early_sha256"] != sha(folder / "early.csv")
        or original.get("cycles_sha256", original.get("calibration_cycles_sha256"))
        != sha(folder / "calibration_cycles.csv")
    ):
        raise ValueError("Changed earlier oxygen-phase release")
    roster = inputs(source / arm, site)
    prior = [
        pd.read_csv(folder / n, float_precision="round_trip")
        for n in ("calibration_cycles.csv", "held.csv")
    ]
    panel = join_prefix(roster, pd.concat(prior, ignore_index=True))
    _, plates = original_plates(source, site)
    if set(roster.plate) != set(plates):
        raise ValueError("Physical plate roster differs")
    evidence = {}
    for plate, culture in (
        panel[["plate", "culture"]].drop_duplicates().itertuples(index=False)
    ):
        injections = plates[plate]["injections"]
        original_groups = {g for row in injections for g in row["groups"]}
        label = registry_group_label(culture, original_groups) if site == "USC" else culture
        evidence[plate, culture] = challenge_evidence([injections], label)
    panel["challenge_evidence"] = [evidence[k] for k in zip(panel.plate, panel.culture)]
    out = root / site
    out.mkdir(exist_ok=True, parents=True)
    panel.to_csv(out / "early.csv", index=False)
    immutable(
        out / "source_registry.json",
        {
            "parent_joint": sha(source / earlier),
            "parent_registry": sha(folder / "source_registry.json"),
            "early_sha256": sha(out / "early.csv"),
            "original_roster": len(roster),
            "six_readings": len(panel),
            "plates": plates,
            "earlier_phase_release": sha(folder / "truth.json"),
        },
    )
    return panel


def training_panel(root):
    earlier = root.parent / CAPACITY
    histories, labels, provenance = [], [], {}
    for site in ("Munich", "Columbia"):
        folder = earlier / site
        registry = json.loads((folder / "source_registry.json").read_text())
        if (
            sha(folder / "early.csv") != registry["early_sha256"]
            or sha(folder / "calibration.csv") != registry["calibration_sha256"]
        ):
            raise ValueError("Changed historical study")
        rows, values = history_rows(
            inputs(earlier, site),
            pd.read_csv(folder / "calibration.csv", float_precision="round_trip"),
        )
        histories.append(rows)
        labels.append(values)
        provenance[site] = sha(folder / "source_registry.json")
    receiving = []
    for site in SITES:
        registry = json.loads((root / site / "source_registry.json").read_text())
        if sha(root / site / "early.csv") != registry["early_sha256"]:
            raise ValueError("Changed receiving roster")
        receiving.append(namespaced(inputs(root, site)))
        provenance[site] = sha(root / site / "source_registry.json")
    train = pd.concat(histories, ignore_index=True)
    test = pd.concat(receiving, ignore_index=True)
    if train.date.max() >= test.date.min() or set(train.donor) & set(test.donor):
        raise ValueError("Unresolved overlap of historical and receiving experiments")
    roster = pd.concat([train, test], ignore_index=True)
    if roster.well_id.duplicated().any():
        raise ValueError("Duplicate physical well")
    folder = root / "Pooled"
    folder.mkdir(exist_ok=True)
    roster.to_csv(folder / "early.csv", index=False)
    pd.concat(labels, ignore_index=True).to_csv(folder / "calibration.csv", index=False)
    immutable(
        folder / "source_registry.json",
        {
            "registries": provenance,
            "historical": len(train),
            "receiving": len(test),
            "early_sha256": sha(folder / "early.csv"),
            "calibration_sha256": sha(folder / "calibration.csv"),
        },
    )


def release(root, site):
    joint = verify_transfer(root)
    source = root.parent / SOURCES[site][0]
    raw, plates = original_plates(source, site)
    snapshot = json.loads((root / site / "source_registry.json").read_text())
    if plates != snapshot["plates"]:
        raise ValueError("Original physical protocols changed")
    roster = inputs(root, site)
    outcomes = []
    for plate, group in roster.groupby("plate", sort=True):
        record = plates[plate]
        if site == "Pittsburgh":
            rates, _ = measured_rates((raw / record["native"]).read_bytes(), 9)
            measured = {}
            for row in rates:
                if row["cycle"] in (7, 8, 9):
                    by = measured.setdefault(row["well"], {})
                    if row["cycle"] in by:
                        raise ValueError("Duplicate physical observation")
                    by[row["cycle"]] = row["ocr"]
        else:
            with zipfile.ZipFile(raw / record["workbook"]) as workbook:
                observed = observations(rate_rows(workbook), {7, 8, 9})
            measured = {well: values for well, (_, values) in observed.items()}
        matches = {r.well_id: measured.get(r.well, {}) for r in group.itertuples()}
        outcomes.extend(
            response_rows(matches, group.well_id, (7, 8, 9), with_cycles=True)
        )
    path = root / site / "held.csv"
    write_table(path, outcomes)
    immutable(
        path.parent / "truth.json", {"joint_sha256": joint, "held_sha256": sha(path)}
    )
