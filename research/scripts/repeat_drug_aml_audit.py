"""Re-join independent raw assay wells by donor/specimen and library code for each common drug."""

import argparse
import gzip
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from lxml import etree
from repeat_drug_data import digest, write_json


def sample(folder, centers):
    with gzip.open(folder / "curve_registry.jsonl.gz", "rt") as stream:
        roster = [json.loads(line) for line in stream]
    truth = {}
    if centers:
        seal = json.loads((folder / "forecast_seal.json").read_text())
        if digest(folder / "forecasts.npz") != seal["forecasts"]:
            raise ValueError("Frozen AML predictions do not match")
        with np.load(folder / "truth.npz") as f:
            truth = dict(zip(f["registry_index"], f["actual"]))
    picked = {}
    with np.load(folder / "native.npz") as f:
        for i in np.flatnonzero(~f["training"]):
            index = int(f["registry_index"][i])
            r = roster[index]
            if centers and not np.isfinite(truth[index]):
                continue
            key = r["site"], r["drug"]
            s = hashlib.sha256(("aml-well-audit/" + r["patient"]).encode()).hexdigest()
            if key in picked and s >= picked[key][0]:
                continue
            obs = f["neighbors"][i]
            expected = dict(zip([0, 1, 3, 4], obs))
            if centers:
                expected[2] = truth[index]
            picked[key] = (s, r, expected)
    return list(picked.values())


def audit(folder, centers):
    selected = sample(folder, centers)
    source = folder / "source"
    observed = {}
    # Build a separate barcode->specimen table rather than using registry worksheet offsets.
    mapping = pd.read_excel(next(source.glob("*sample_mapping.xlsx")), dtype=str)
    dna = (
        mapping.dropna(subset=["dbgap_dnaseq_sample"])
        .set_index("dbgap_dnaseq_sample")
        .labId.to_dict()
    )
    rna = (
        mapping.dropna(subset=["dbgap_rnaseq_sample"])
        .set_index("dbgap_rnaseq_sample")
        .labId.to_dict()
    )
    ohsu = {}
    hel = {}
    for _, r, expected in selected:
        grid = r["five_doses_uM"]
        if r["site"] == "OHSU":
            for j in expected:
                key = (
                    r["patient"],
                    r["specimen"],
                    r["source_drug"],
                    int(r["run_index"]),
                    r["inhibitor_panel"],
                    int(r["plate_num"]),
                    round(np.log10(grid[j]), 7),
                )
                ohsu[key] = (r["site"], r["drug"], j)
        else:
            hel[r["specimen"], r["source_drug"]] = (r, expected)
    cols = [
        "dbgap_subject_id",
        "dbgap_dnaseq_sample",
        "dbgap_rnaseq_sample",
        "inhibitor",
        "run_index",
        "inhibitor_panel",
        "plate_num",
        "well_concentration",
        "normalized_viability",
    ]
    for raw in pd.read_csv(
        next(source.glob("*raw_inhibitor*.txt")),
        sep="\t",
        dtype=str,
        usecols=cols,
        chunksize=60000,
    ):
        for s, d, q, n, r, p, l, c, v in raw[cols].itertuples(index=False, name=None):
            physical = (
                s,
                dna.get(d, rna.get(q)),
                n,
                int(r),
                p,
                int(l),
                round(np.log10(float(c)), 7),
            )
            if physical in ohsu:
                observed.setdefault(ohsu[physical], []).append(float(v) / 100)
    with zipfile.ZipFile(next(source.glob("7370747*.zip"))) as archive:
        raw = archive.read(next(n for n in archive.namelist() if "/File_3.2" in n))
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        strings = [
            "".join(t.text or "" for t in s.iter(ns + "t"))
            for s in etree.fromstring(z.read("xl/sharedStrings.xml"))
        ]
        with z.open("xl/worksheets/sheet1.xml") as sheet:
            for _, row in etree.iterparse(sheet, events=("end",), tag=ns + "row"):
                cells = {c.attrib["r"].rstrip("0123456789"): c for c in row}
                if int(row.attrib["r"]) > 3 and all(
                    k in cells and cells[k].get("t") == "s" for k in "AB"
                ):
                    key = tuple(strings[int(cells[k].findtext(ns + "v"))] for k in "AB")
                    if key in hel:
                        r, expected = hel[key]
                        by_dose = {
                            float(cells[k].findtext(ns + "v")) / 1000: "MNOPQ"[i]
                            for i, k in enumerate("HIJKL")
                        }
                        for j in expected:
                            observed.setdefault(("Helsinki", r["drug"], j), []).append(
                                float(
                                    cells[by_dose[r["five_doses_uM"][j]]].findtext(
                                        ns + "v"
                                    )
                                )
                                / 100
                            )
                row.clear()
                while row.getprevious() is not None:
                    del row.getparent()[0]
    differences = {}
    for _, r, expected in selected:
        for j, value in expected.items():
            raw = np.nanmedian(observed[r["site"], r["drug"], j])
            differences.setdefault(r["site"], []).append(abs(raw - value))
    report = {
        s: {
            "measurements": len(v),
            "chemical_series": len(v) // (5 if centers else 4),
            "max_absolute_difference": float(max(v)),
        }
        for s, v in differences.items()
    }
    for site, entry in report.items():
        if entry["chemical_series"] != 101 or entry["max_absolute_difference"] > 1e-8:
            raise ValueError((site, entry))
    write_json(
        folder / ("full_source_audit.json" if centers else "masked_source_audit.json"),
        report,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--centers", action="store_true")
    opt = p.parse_args()
    audit(opt.folder, opt.centers)
