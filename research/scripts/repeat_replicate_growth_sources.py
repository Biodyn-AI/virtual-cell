"""Preserve original physical replicates for masked two-clock nuclear count forecasts."""

import argparse
import csv
import hashlib
import json
import re
import struct
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path

import numpy as np
from scipy.io import loadmat

SCHEDULE = (24, 48)
DRUGS = ("CAS285986", "Gefitinib", "NT157", "SB203580")
ORIGINAL_DRUGS = {
    "JNKi": "JNK-IN-8",
    "RAFi": "PLX4032",
    "PKCi": "RO-31-7549",
    "BETi": "CPI203",
    "mTORi": "Temsirolimus",
    "SRCi": "CAS 179248-59-0",
    "STAT3i": "Stattic",
    "AKTi": "AKT1/2i",
    "MEKi": "PD-0325901",
}
GROUP_KEYS = ("site", "plate", "line", "drug", "dose")


def physical(
    site,
    plate,
    line,
    drug,
    dose,
    well,
    acquisition,
    cohort,
    background,
    condition,
    scale,
    replication,
    fields,
    source_id,
    arm="single",
):
    return {
        "site": site,
        "plate": plate,
        "line": line,
        "drug": drug,
        "dose": dose,
        "well": well,
        "acquisition": acquisition,
        "cohort": cohort,
        "background": background,
        "condition": condition,
        "measurement_scale": scale,
        "replicate_type": replication,
        "fields": fields,
        "source_id": source_id,
        "arm": arm,
    }


def read_penn(stage, clocks):
    layout_path = stage / "source_metadata/Harmange_PlateLayout.csv"
    with layout_path.open() as stream:
        layout = list(csv.reader(stream))
    with (stage / "source_sealed/Harmange_GreenNuc.txt").open() as stream:
        for line in stream:
            if line.startswith("Date Time\tElapsed\t"):
                wells = line.rstrip().split("\t")[2:]
                break
        else:
            raise ValueError("Missing authenticated IncuCyte headers")
        for line in stream:
            bits = line.rstrip("\r\n").split("\t", 2)
            if len(bits) != 3 or float(bits[1]) not in clocks:
                continue
            hour = int(float(bits[1]))
            for well, entry in zip(wells, bits[2].split("\t"), strict=True):
                condition = layout[ord(well[0]) - 65][int(well[1:]) - 1]
                if condition.startswith("control"):
                    drug, dose, arm = "Control", 0.0, "control"
                elif condition.startswith(("PI3Ki_", "TGFBRi_")):
                    label, amount = condition.split("_")
                    drug = {"PI3Ki": "Pictilisib", "TGFBRi": "LY2109761"}[label]
                    dose, arm = float(amount), "single"
                else:
                    # Other labels comprise a growth-factor exposure and a fixed combination, outside these dose grids.
                    continue
                meta = physical(
                    "Penn",
                    "WM989-20210820",
                    "WM989",
                    drug,
                    dose,
                    well,
                    "20210820",
                    "Shaffer dose screen",
                    "WM989 dose plate",
                    condition,
                    "nuclear objects per image",
                    "distinct wells on one acquisition",
                    "source well mean",
                    "Harmange_GreenNuc.txt",
                    arm,
                )
                yield meta, hour, float(entry) if entry else None


def mat_elements(block):
    """Traverse MATLAB v5 tags without decoding unrelated numerical payloads."""
    i = 0
    while i + 8 <= len(block):
        tag, n = struct.unpack_from("<II", block, i)
        if tag >> 16:
            yield tag & 0xFFFF, block[i + 4 : i + 4 + (tag >> 16)]
            i += 8
        else:
            yield tag, block[i + 8 : i + 8 + n]
            i += 8 + (n if tag == 15 else 8 * ((n + 7) // 8))


def mat_counts(path, clocks):
    buf = path.read_bytes()
    if buf[126:128] != b"IM":
        raise ValueError("Unsupported source MAT byte order")
    clocks_by_row = {}
    counts = {}

    def one(block, location):
        fields = iter(mat_elements(block))
        cls = next(fields)[1][0]
        dim = next(fields)[1]
        shape = struct.unpack("<" + "i" * (len(dim) // 4), dim)
        name = bytes(next(fields)[1]).decode().strip("\0")
        loc = location or name
        if cls == 2:
            width = struct.unpack("<i", next(fields)[1])[0]
            raw = bytes(next(fields)[1])
            keys = [
                raw[i : i + width].split(b"\0")[0].decode()
                for i in range(0, len(raw), width)
            ]
            for key, (tag, child) in zip(keys, fields, strict=True):
                if tag != 14:
                    raise ValueError("Unexpected MATLAB struct encoding")
                one(child, f"{loc}/{key}")
        elif loc.endswith("/time") or re.fullmatch(
            r"data_count/rep[123]/cell_growth/mean", loc
        ):
            typ, data = next(fields)
            dt = {
                9: "<f8",
                7: "<f4",
                5: "<i4",
                6: "<u4",
                1: "i1",
                2: "u1",
                3: "<i2",
                4: "<u2",
            }[typ]
            array = np.frombuffer(data, dtype=dt).reshape(shape, order="F")
            if loc.endswith("/time"):
                clocks_by_row.update(
                    {int(h): i for i, h in enumerate(array.ravel()) if h in clocks}
                )
            else:
                if set(clocks_by_row) != set(clocks):
                    raise ValueError("Incomplete registered drug-addition clock")
                # Only selected rows are indexed. Technical deviations and separate apoptosis arrays are never read.
                counts[loc.split("/")[1]] = {
                    h: array[i, :].copy() for h, i in clocks_by_row.items()
                }

    for tag, payload in mat_elements(memoryview(buf)[128:]):
        if tag == 15:
            for t, block in mat_elements(memoryview(zlib.decompress(payload))):
                if t == 14:
                    one(block, "")
        elif tag == 14:
            one(payload, "")
    if set(counts) != {"rep1", "rep2", "rep3"}:
        raise ValueError("Expected three physical biological replicates")
    return counts


def read_original(stage, clocks):
    metadata = stage / "source_metadata"
    labels = loadmat(metadata / "Nyman_conc_list_of_drugs.mat", simplify_cells=True)[
        "conc_list_of_drugs"
    ]
    raw = mat_counts(stage / "source_sealed/Nyman_data_count.mat", clocks)
    for rep, times in raw.items():
        for hour, values in times.items():
            for i, (label, n) in enumerate(zip(labels, values, strict=True), start=1):
                if label == "DMSO":
                    drug, dose, arm = "DMSO", 0.0, "control"
                elif parts := re.fullmatch(r"(\w+) ([.\d]+) nM", label):
                    drug, dose, arm = (
                        ORIGINAL_DRUGS[parts[1]],
                        float(parts[2]) / 1000,
                        "single",
                    )
                else:
                    continue
                meta = physical(
                    "Nyman",
                    "A2058-original",
                    "A2058",
                    drug,
                    dose,
                    f"condition-{i}",
                    f"original-{rep}",
                    "Nyman original",
                    "A2058 original DMSO",
                    str(label),
                    "mean RFP nuclear object count across sampled images",
                    "original biological experiment",
                    "four positions per well",
                    "Nyman_data_count.mat",
                    arm,
                )
                yield meta, hour, float(n) if np.isfinite(n) else None


def read_validation(stage, clocks):
    path = stage / "source_sealed/Nyman_pertmel_melteddata.xlsx"
    with zipfile.ZipFile(path) as workbook:
        strings = (
            [
                "".join(s.itertext())
                for s in ET.fromstring(workbook.read("xl/sharedStrings.xml"))
            ]
            if "xl/sharedStrings.xml" in workbook.namelist()
            else []
        )
        with workbook.open("xl/worksheets/sheet1.xml") as source:
            for _, row in ET.iterparse(source, events=("end",)):
                if not row.tag.endswith("}row"):
                    continue
                cells = {re.sub(r"\d", "", c.get("r", "")): c for c in row}

                def value(col, cells=cells):
                    c = cells.get(col)
                    if c is None:
                        return None
                    if c.get("t") == "inlineStr":
                        return "".join(c.find("{*}is").itertext())
                    v = c.findtext("{*}v")
                    return strings[int(v)] if c.get("t") == "s" else v

                clock = value("B")
                if not clock or clock == "elapsed" or float(clock) not in clocks:
                    row.clear()
                    continue
                hour = int(float(clock))
                plate, well = value("E"), value("D")
                amounts = [float(value(k) or 0.0) for k in "FGHI"]
                if any(float(value(k) or 0.0) for k in "JK"):
                    raise ValueError("Unresolved solvent factor")
                positive = [i for i, x in enumerate(amounts) if x > 0]
                if len(positive) > 1:
                    row.clear()
                    continue
                drug, dose = (
                    (DRUGS[positive[0]], amounts[positive[0]])
                    if positive
                    else ("No drug", 0.0)
                )
                count = value("C")
                meta = physical(
                    "Nyman",
                    "A2058-validation-" + plate,
                    "A2058",
                    drug,
                    dose,
                    well,
                    "validation-" + plate,
                    "Nyman validation",
                    "A2058 validation",
                    drug,
                    "published non-normalized nuclear count per well",
                    "distinct wells within original validation plate",
                    "source well measurement",
                    "Nyman_pertmel_melteddata.xlsx",
                    "single" if positive else "control",
                )
                row.clear()
                yield meta, hour, (
                    float(count) if count not in (None, "", "NA", "NaN") else None
                )


def make_records(iterable, clocks):
    physical_rows = {}
    for meta, h, count in iterable:
        key = meta["site"], meta["plate"], meta["acquisition"], meta["well"]
        row = physical_rows.setdefault(key, dict(meta))
        if f"count{h}" in row or not all(row[k] == v for k, v in meta.items()):
            raise ValueError(f"Duplicated or reassigned physical sample {key}")
        if count is not None and (not np.isfinite(count) or count < 0):
            raise ValueError(f"Invalid original count {key}")
        row[f"count{h}"] = count
    for row in physical_rows.values():
        for h in clocks:
            row.setdefault(f"count{h}", None)
        yield row


def streams(stage, clocks):
    yield from read_penn(stage, clocks)
    yield from read_original(stage, clocks)
    yield from read_validation(stage, clocks)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def emit_early(stage):
    rows = [
        r
        for r in make_records(streams(stage, SCHEDULE), SCHEDULE)
        if all(r[f"count{h}"] is not None for h in SCHEDULE)
    ]
    write_csv(stage / "early_nuclear_counts.csv", rows)
    print("Physical histories", len(rows), sha(stage / "early_nuclear_counts.csv"))


def registry(stage):
    with (stage / "early_nuclear_counts.csv").open() as stream:
        obs = list(csv.DictReader(stream))
    enrolled = {}
    for cohort in sorted({v["cohort"] for v in obs}):
        rows = [v for v in obs if v["cohort"] == cohort]
        treated = [v for v in rows if float(v["dose"]) > 0]
        enrolled[cohort] = {
            "physical_rows": len(rows),
            "treated": len(treated),
            "positive_groups": len({group_key(v) for v in treated}),
            "drugs": sorted({v["drug"] for v in treated}),
            "acquisitions": sorted({v["acquisition"] for v in rows}),
        }
    files = [
        stage / "frozen_acquisition_plan.md",
        *sorted((stage / "source_sealed").glob("*")),
        *sorted((stage / "source_metadata").glob("*")),
    ]
    value = {
        "family": 21,
        "early_sha256": sha(stage / "early_nuclear_counts.csv"),
        "cohorts": enrolled,
        "public_sources": {
            "Penn": "doi:10.1038/s41467-023-41811-8; public Drive file IDs in Harmange_Incucyte_catalogue.json",
            "Nyman": "doi:10.1371/journal.pcbi.1007909; public GitLab revision a2f6c1494b9bb58856e99f0c0f8cc65d9c4650d7",
        },
        "combination_design": {
            "Nyman original": "36 drug-pair conditions per biological run",
            "Nyman validation": "98 two-active-agent wells per plate × 6 original plates",
            "Penn": "three DabTram wells on the dose plate",
        },
        "pinned_files": {str(p.relative_to(stage)): sha(p) for p in files},
    }
    dest = stage / "frozen_source_registry.json"
    serial = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    if dest.exists() and dest.read_text() != serial:
        raise ValueError("Frozen workflow or source changed")
    dest.write_text(serial)
    print("Registry", sha(dest))


def group_key(row):
    return tuple(str(row[k]) for k in GROUP_KEYS[:-1]) + (float(row["dose"]),)


def gate(stage, run, early):
    seal = json.loads((run / "f21_joint_numeric_seal.json").read_text())
    for name, key in [
        ("early_nuclear_counts.csv", "early_sha256"),
        ("frozen_source_registry.json", "source_registry_sha256"),
    ]:
        if sha(stage / name) != seal[key]:
            raise ValueError(f"{name} changed after forecast")
    for name, h in seal["files"].items():
        path = (run / name).resolve()
        if not path.is_relative_to(run.resolve()) or sha(path) != h:
            raise ValueError(f"Unverified forecast asset {name}")
    forecast = seal["forecast"]
    if forecast not in seal["files"]:
        raise ValueError("Point forecasts are not pinned")
    with np.load(run / forecast, allow_pickle=False) as z:
        names = z["names"].tolist()
        v = z["values"]
        keys = [
            group_key(dict(zip(GROUP_KEYS, terms, strict=True)))
            for terms in zip(*(z[k] for k in GROUP_KEYS), strict=True)
        ]
        if (
            len(names) < 2
            or len(set(names)) != len(names)
            or seal["nominee"] not in names
            or len(set(keys)) != len(keys)
            or v.shape != (len(names), len(keys))
            or not np.isfinite(v).all()
        ):
            raise ValueError("Empty, duplicate, or incomplete primary forecasts")
    roster = set(keys)
    expected = {group_key(v) for v in early}
    if (
        {k[0] for k in expected} != {"Penn", "Nyman"}
        or {k for k in roster if k[-1] > 0} != {k for k in expected if k[-1] > 0}
        or roster - expected
    ):
        raise ValueError("Registered two-lab positive group roster changed")
    files = json.loads((stage / "frozen_source_registry.json").read_text())[
        "pinned_files"
    ]
    for name, h in files.items():
        if sha(stage / name) != h:
            raise ValueError(f"Original source {name} has changed")
    return seal


def release(stage, run):
    with (stage / "early_nuclear_counts.csv").open() as src:
        early = list(csv.DictReader(src))
    seal = gate(stage, run, early)
    late = list(make_records(streams(stage, {72}), [72]))

    def identity(r):
        return r["site"], r["plate"], r["acquisition"], r["well"]

    reports = {identity(r): r for r in late}
    for row in early:
        candidate = reports.get(identity(row))
        if candidate is not None and (
            group_key(row) != group_key(candidate)
            or row["condition"] != candidate["condition"]
        ):
            raise ValueError("Original well changed treatment between clocks")
        n = candidate["count72"] if candidate is not None else None
        row.update(
            count72=n,
            target_status=(
                "complete" if n is not None else "missing original physical count"
            ),
        )
    write_csv(stage / "late_nuclear_counts.csv", early)
    receipt = {
        "nominee": seal["nominee"],
        "joint_forecast_sha256": sha(run / "f21_joint_numeric_seal.json"),
        "early": sha(stage / "early_nuclear_counts.csv"),
        "late": sha(stage / "late_nuclear_counts.csv"),
        "rows": len(early),
        "available": sum(r["count72"] is not None for r in early),
    }
    (stage / "f21_physical_release.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--register", action="store_true")
    modes.add_argument("--release", type=Path)
    opts = p.parse_args()
    if opts.release:
        release(opts.stage, opts.release)
    elif opts.register:
        registry(opts.stage)
    else:
        emit_early(opts.stage)
