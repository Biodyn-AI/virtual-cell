"""Independently recover original chemical observations from worksheet XML after issue."""

import argparse
import io
import json
import posixpath
import string
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_erythrocyte_storage_source import digest


def xlsx_cells(content, sheet, addresses):
    """Resolve the actual workbook relationship and decode exclusively requested cell values."""
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        element = next(
            k for k in workbook.findall(".//{*}sheet") if k.get("name") == sheet
        )
        rel_id = next(v for k, v in element.attrib.items() if k.endswith("}id"))
        links = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        rel = next(k for k in links if k.get("Id") == rel_id).get("Target")
        target = (
            rel[1:]
            if rel.startswith("/")
            else posixpath.normpath(posixpath.join("xl", rel))
        )
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = [
                "".join(t.text or "" for t in s.iterfind(".//{*}t"))
                for s in root.findall("{*}si")
            ]
        values = {}
        with archive.open(target) as worksheet:
            for _, cell in ET.iterparse(worksheet, events=["end"]):
                if cell.tag.rpartition("}")[2] != "c":
                    continue
                addr = cell.get("r")
                if addr in addresses:
                    text = cell.findtext("{*}v")
                    if cell.get("t") == "inlineStr":
                        values[addr] = "".join(
                            x.text or "" for x in cell.findall(".//{*}t")
                        )
                    elif text is not None:
                        values[addr] = (
                            shared[int(text)] if cell.get("t") == "s" else float(text)
                        )
                cell.clear()
    return values


def native_values(source):
    raw = (source / "native/Krakow.xlsx").read_bytes()
    out = {}
    cols = list(string.ascii_uppercase[1:13])
    # Determine the donor identity in each physical column before reading its measures.
    for analyte in ("Glucose", "Lactate"):
        for sex, header in [("Men", 3), ("Women", 23)]:
            wanted = {
                c + str(i)
                for c in cols
                for i in [header, *range(header + 1, header + 7)]
            }
            z = xlsx_cells(raw, analyte, wanted)
            for c in cols:
                key = f"Krakow/{sex}/{int(z[c + str(header)])}"
                group = out.setdefault(key, {})
                for k in range(3):
                    pairs = [z.get(c + str(header + 1 + 2 * k + i)) for i in (0, 1)]
                    obs = [v for v in pairs if v is not None]
                    name = analyte.lower() + str(k + 1)
                    group[name] = float(np.mean(obs)) if obs else np.nan
                    group[name + "_raw"] = pairs
    raw = (source / "native/Reykjavik.xlsx").read_bytes()
    native_rows = [k + j for k in (3, 11, 19) for j in (0, 3, 5)]
    values = xlsx_cells(
        raw,
        "assay",
        {c + str(i) for c in ("B", "Q", "T") for i in (1, 2, *native_rows)},
    )
    if (
        values["Q1"] != "D-glucose (exo)"
        or values["T1"] != "L-lactate (exo)"
        or values["Q2"] != "mM"
        or values["T2"] != "mM"
    ):
        raise ValueError("Chemistry headers changed")
    for j, start in enumerate((3, 11, 19), 1):
        bag = out.setdefault(f"Iceland/bag-{j}", {})
        for k, off in enumerate((0, 3, 5), 1):
            if values["B" + str(start + off)] != [0.0, 7.0417, 14.0417][k - 1]:
                raise ValueError("Different native clock")
            for name, col in [("glucose", "Q"), ("lactate", "T")]:
                val = values.get(col + str(start + off))
                bag[f"{name}{k}"] = val if val is not None else np.nan
                bag[f"{name}{k}_raw"] = [val]
    return out


def review(source, model, auth):
    gate = model / "f51_joint_numeric_seal.json"
    if digest(gate) != auth:
        raise ValueError("Native review gate mismatch")
    issue = json.loads(gate.read_text())
    released = json.loads((source / "held_receipt.json").read_text())
    if released["joint_sha256"] != auth or released["held_sha256"] != digest(
        source / "held.csv"
    ):
        raise ValueError("Missing signed physical release")
    for name, val in issue["files"].items():
        if digest(model / name) != val:
            raise ValueError("Different frozen model " + name)
    if issue["early_sha256"] != digest(source / "early.csv") or issue[
        "source_registry_sha256"
    ] != digest(source / "source_registry.json"):
        raise ValueError("Changed original enrollment")
    source_registration = json.loads((source / "source_registry.json").read_text())
    for name, val in source_registration["files"].items():
        if digest(source / name) != val:
            raise ValueError("Changed original physical source " + name)
    original = native_values(source)
    early = pd.read_csv(source / "early.csv").set_index("id")
    late = pd.read_csv(source / "held.csv").set_index("id")
    if set(original) != set(early.index) or early.index.tolist() != late.index.tolist():
        raise ValueError("Different donor roster")
    for key, entry in original.items():
        for k, v in entry.items():
            time = int(k.split("_")[0][-1])
            saved = (early if time < 3 else late).loc[key, k]
            if k.endswith("_raw"):
                if json.loads(saved) != v:
                    raise ValueError("Different native repeated readings")
            elif not np.isclose(v, saved, equal_nan=True, atol=1e-12, rtol=0):
                raise ValueError("Different cell concentration")
    score = json.loads((model / "scores.json").read_text())
    if score["seal_sha256"] != auth:
        raise ValueError("Different numerical scoring issue")
    biggest = 0.0
    with np.load(model / issue["forecast"], allow_pickle=False) as b:
        names = b["names"].tolist()
        ids = b["ids"].tolist()
        values = b["values"]
        for reports in score["panels"].values():
            for kind, report in reports.items():
                listed = report["donors"]
                indices = [ids.index(z) for z in listed]
                targets = {
                    "joint": ["glucose", "lactate"],
                    "glucose": ["glucose"],
                    "lactate": ["lactate"],
                }[kind]
                cols = [["glucose", "lactate"].index(t) for t in targets]
                y = np.array([[original[z][t + "3"] for t in targets] for z in listed])
                errs = np.abs(values[:, indices][:, :, cols] - y[None, :, :]).mean(
                    axis=(1, 2)
                )
                published = dict(report["ranking"])
                biggest = max(
                    biggest,
                    max(abs(float(v) - published[n]) for n, v in zip(names, errs)),
                )
    if biggest > 1e-11:
        raise ValueError("Full published paired scores differ")
    return {
        "seal_sha256": auth,
        "held_sha256": released["held_sha256"],
        "original_donors": len(original),
        "methods": len(names),
        "max_published_mean_error": biggest,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("auth")
    print(json.dumps(review(**vars(cli.parse_args())), indent=2))
