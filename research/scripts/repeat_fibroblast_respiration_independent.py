"""Independently recover original late cycles and all forecast errors using streamed source bytes."""

import csv
import hashlib
import io
import json
import re
import statistics
import sys
import tarfile
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import PurePosixPath
import numpy as np


def grouped_loss(errors, metadata):
    plates = defaultdict(list)
    for i, r in enumerate(metadata):
        plates[r["date"], r["donor"], r["plate"]].append(i)
    donors = defaultdict(list)
    for (date, donor, plate), idx in plates.items():
        donors[date, donor].append(errors[idx].mean(0))
    dates = defaultdict(list)
    for (date, donor), values in donors.items():
        dates[date].append(np.mean(values, axis=0))
    return np.mean([np.mean(values, axis=0) for values in dates.values()], axis=0)


def sheet_rates(source, registered):
    with zipfile.ZipFile(io.BytesIO(source)) as z:
        ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            strings = ET.fromstring(z.read("xl/sharedStrings.xml"))
            shared = ["".join(n.text or "" for n in s.iter(ns + "t")) for s in strings]
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        tab = next(s for s in wb.iter(ns + "sheet") if s.attrib["name"] == "Rate")
        ident = next(v for k, v in tab.attrib.items() if k.endswith("}id"))
        rel = next(
            r
            for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
            if r.attrib["Id"] == ident
        )
        dest = rel.attrib["Target"].lstrip("/")
        if not dest.startswith("xl/"):
            dest = str(PurePosixPath("xl") / dest)
        header = {}
        with z.open(dest) as stream:
            for _, row in ET.iterparse(stream, events=("end",)):
                if row.tag != ns + "row":
                    continue
                vals = {}
                for c in row.findall(ns + "c"):
                    col = re.match("[A-Z]+", c.attrib["r"])[0]
                    val = c.findtext(ns + "v", "")
                    if c.get("t") == "s":
                        val = shared[int(val)] if val else ""
                    if c.get("t") == "inlineStr":
                        val = "".join(n.text or "" for n in c.iter(ns + "t"))
                    vals[col] = val
                if not header:
                    header = {val: col for col, val in vals.items()}
                    if not {"Measurement", "Well", "OCR"} <= header.keys():
                        raise ValueError("Original rate-sheet header differs")
                else:
                    index = vals.get(header["Measurement"], "")
                    well = vals.get(header["Well"], "")
                    if index and well in registered:
                        yield well, int(float(index)), vals.get(header["OCR"], "")
                row.clear()


def collect_source(site, raw, registry, cells, cycles):
    if site == "Munich":
        for row in csv.DictReader(io.StringIO(raw.decode()), delimiter="\t"):
            ident = "Munich/" + row["plate_id"] + "/" + row["well"]
            if (
                ident in cells
                and row["Interval"] == "Int2"
                and row["Treat"] == "OLIGOMYCIN"
            ):
                k = int(row["time"])
                if k in (4, 5, 6):
                    record(cycles, ident, k, row["OCR"])
    else:
        plate = registry["plate"]
        selected = {v["well"] for v in cells.values() if v["plate"] == plate}
        late = set(registry["cycles"])
        for well, k, v in sheet_rates(raw, selected):
            if k in late:
                record(cycles, "Columbia/" + plate + "/" + well, k, v)


def record(cycles, key, k, value):
    if k in cycles[key]:
        raise ValueError("Duplicate original reading")
    try:
        cycles[key][k] = float(value)
    except ValueError:
        if value not in ("", "NA", "N/A", "#N/A", "NaN"):
            raise
        cycles[key][k] = float("nan")


def main():
    reads = {}
    cycles = defaultdict(dict)
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as t:
        for member in t:
            content = t.extractfile(member).read()
            if member.name == "release.json":
                manifest = json.loads(content)
                site = manifest["site"]
            elif member.name == "roster.csv":
                cells = {
                    r["well_id"]: r
                    for r in csv.DictReader(io.StringIO(content.decode()))
                    if r["role"] == "held"
                }
            elif member.name == "predictions.npz":
                if hashlib.sha256(content).hexdigest() != manifest["bank_hash"]:
                    raise ValueError("Changed sealed bank")
                with np.load(io.BytesIO(content)) as z:
                    ids = z["ids"].tolist()
                    names = z["names"].tolist()
                    values = z["values"]
                if set(ids) != set(cells):
                    raise ValueError("Independent source admission differs")
            else:
                r = manifest["source"][member.name]
                if hashlib.sha256(content).hexdigest() != r["sha256"]:
                    raise ValueError("Changed original acquisition")
                collect_source(site, content, r, cells, cycles)
                reads[member.name] = r["sha256"]
    if set(reads) != set(manifest["source"]):
        raise ValueError("Missing physical source")
    truth = []
    for ident in ids:
        v = list(cycles[ident].values())
        truth.append(
            statistics.median(v) if len(v) == 3 and np.isfinite(v).all() else np.nan
        )
    truth = np.array(truth)
    valid = np.isfinite(truth)
    errors = abs(values[valid] - truth[valid, None])
    loss = grouped_loss(errors, [cells[k] for k, keep in zip(ids, valid) if keep])
    print(
        json.dumps(
            {
                "site": site,
                "joint_sha256": manifest["joint_sha256"],
                "sources": reads,
                "measured": int(valid.sum()),
                "issued": len(ids),
                "mae": dict(zip(names, loss.tolist())),
                "all_well_truth": {
                    k: float(x) if ok else None for k, x, ok in zip(ids, truth, valid)
                },
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
