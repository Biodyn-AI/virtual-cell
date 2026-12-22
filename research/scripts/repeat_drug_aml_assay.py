"""Read only authorized primary AML dose wells, keeping held centers sealed until scoring."""

import argparse
import csv
import gzip
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from lxml import etree
from repeat_drug_aml_registry import helsinki_sheet, resolve_specimens
from repeat_drug_data import digest, write_json
from repeat_drug_tabicl_data import encode


def allowed_slots(training, truth):
    if truth:
        return [] if training else [2]
    return [0, 1, 2, 3, 4] if training else [0, 1, 3, 4]


def viable_values(values):
    result = []
    for replicas in values:
        numeric = []
        for x in replicas:
            try:
                v = float(x)
            except (TypeError, ValueError):
                continue
            if np.isfinite(v):
                numeric.append(v)
        result.append(float(np.median(numeric)) / 100 if numeric else np.nan)
    return result


def ohsu(folder, registry, truth, values):
    path = next((folder / "source").glob("*raw_inhibitor*.txt"))
    ids = ["dbgap_subject_id", "dbgap_dnaseq_sample", "dbgap_rnaseq_sample"]
    identity = pd.read_csv(
        path, sep="\t", usecols=ids, dtype="string"
    ).drop_duplicates()
    mapping = pd.read_excel(
        next((folder / "source").glob("*sample_mapping.xlsx")), dtype="string"
    )
    lookup = {
        tuple(r[c] if pd.notna(r[c]) else "" for c in ids): r["specimen"]
        for _, r in resolve_specimens(identity, mapping).iterrows()
    }
    wanted = {}
    for i, r in enumerate(registry):
        if r["site"] != "OHSU":
            continue
        key = (
            r["patient"],
            r["specimen"],
            r["source_drug"],
            str(int(r["run_index"])),
            r["inhibitor_panel"],
            str(int(r["plate_num"])),
        )
        for s in allowed_slots(r["training"], truth):
            concentration = r["five_doses_uM"][s]
            physical = (*key, format(concentration, ".7g"))
            if physical in wanted:
                raise ValueError("Duplicate requested OHSU well")
            wanted[physical] = (i, s, concentration)
    with path.open() as stream:
        for record in csv.DictReader(stream, delimiter="\t"):
            barcode = tuple(
                "" if record[c] in ("NA", "NaN", "") else record[c] for c in ids
            )
            physical = (
                record[ids[0]],
                lookup[barcode],
                record["inhibitor"],
                record["run_index"],
                record["inhibitor_panel"],
                record["plate_num"],
                format(float(record["well_concentration"]), ".7g"),
            )
            if physical in wanted:
                i, s, concentration = wanted[physical]
                if not np.isclose(
                    float(record["well_concentration"]),
                    concentration,
                    rtol=1e-8,
                    atol=1e-13,
                ):
                    raise ValueError("Rounded OHSU concentrations collide")
                values[i][s].append(record["normalized_viability"])


def helsinki(folder, registry, truth, values):
    wanted = {
        r["worksheet_row"]: (i, r)
        for i, r in enumerate(registry)
        if r["site"] == "Helsinki" and allowed_slots(r["training"], truth)
    }
    with zipfile.ZipFile(next((folder / "source").glob("7370747*.zip"))) as archive:
        raw = helsinki_sheet(archive, "File_3.2")
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        strings = [
            "".join(t.text or "" for t in s.iter(ns + "t"))
            for s in etree.fromstring(z.read("xl/sharedStrings.xml"))
        ]
        with z.open("xl/worksheets/sheet1.xml") as sheet:
            for _, row in etree.iterparse(sheet, events=("end",), tag=ns + "row"):
                number = int(row.attrib["r"])
                if number in wanted:
                    i, r = wanted[number]
                    cells = {c.attrib["r"].rstrip("0123456789"): c for c in row}
                    for col, key in [("A", "specimen"), ("B", "source_drug")]:
                        if strings[int(cells[col].findtext(ns + "v"))] != r[key]:
                            raise ValueError(
                                "Helsinki worksheet row does not match the roster"
                            )
                    grid = [float(cells[k].findtext(ns + "v")) / 1000 for k in "HIJKL"]
                    if sorted(grid) != r["five_doses_uM"]:
                        raise ValueError("Helsinki concentration mismatch")
                    for s in allowed_slots(r["training"], truth):
                        col = "MNOPQ"[grid.index(r["five_doses_uM"][s])]
                        if col in cells and cells[col].get("t") != "s":
                            values[i][s].append(cells[col].findtext(ns + "v"))
                row.clear()
                while row.getprevious() is not None:
                    del row.getparent()[0]


def prepare(folder, truth=False):
    if not (folder / "selected_procedure.json").exists():
        raise ValueError("Select the method from the historical studies first")
    summary = json.loads((folder / "metadata_summary.json").read_text())
    path = folder / "curve_registry.jsonl.gz"
    if summary["registry_sha256"] != digest(path):
        raise ValueError("Original registry changed")
    if truth:
        seal = json.loads((folder / "forecast_seal.json").read_text())
        if digest(folder / "forecasts.npz") != seal["forecasts"]:
            raise ValueError("Numeric forecasts changed")
    with gzip.open(path, "rt") as f:
        registry = [json.loads(line) for line in f]
    values = [[[] for _ in range(5)] for _ in registry]
    ohsu(folder, registry, truth, values)
    helsinki(folder, registry, truth, values)
    assay = np.array([viable_values(row) for row in values])
    tr = np.array([r["training"] for r in registry], bool)
    if truth:
        with np.load(folder / "native.npz") as native:
            selected = native["registry_index"][~native["training"]]
        if np.isfinite(assay[tr]).any() or np.isfinite(assay[:, [0, 1, 3, 4]]).any():
            raise ValueError("Unexpected truth fields")
        np.savez_compressed(
            folder / "truth.npz", actual=assay[selected, 2], registry_index=selected
        )
        return
    if np.isfinite(assay[~tr, 2]).any():
        raise ValueError("Held centers must remain masked")
    obs = assay[:, [0, 1, 3, 4]]
    keep = np.isfinite(obs).all(1) & (~tr | np.isfinite(assay[:, 2]))
    inp = {
        "site": np.array([r["site"] for r in registry]),
        "family": np.array([r["site"] + "/" + r["patient"] for r in registry]),
        "drug": np.array([r["drug"] for r in registry]),
        "training": tr,
        "concentrations_log10": np.log10([r["five_doses_uM"] for r in registry]),
        "neighbors": obs,
        "target_train": assay[:, 2],
        "registry_index": np.arange(len(tr)),
    }
    data = {k: v[keep] for k, v in inp.items()}
    packet = encode(data)
    np.savez_compressed(folder / "native.npz", **data)
    np.savez_compressed(folder / "inputs.npz", **packet)
    write_json(
        folder / "input_seal.json",
        {
            "inputs": digest(folder / "inputs.npz"),
            "native": digest(folder / "native.npz"),
            "registry": digest(path),
            "selected_procedure": digest(folder / "selected_procedure.json"),
            "retained_calibration": int(tr[keep].sum()),
            "retained_evaluation": int((~tr[keep]).sum()),
            "missing_input_or_training_center_by_site": {
                s: int((~keep & (inp["site"] == s)).sum())
                for s in np.unique(inp["site"])
            },
        },
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("folder", type=Path)
    arg.add_argument("--truth", action="store_true")
    opt = arg.parse_args()
    prepare(opt.folder, opt.truth)
