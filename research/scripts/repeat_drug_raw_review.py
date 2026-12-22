"""Audit all 39 drug identities against original well signals on a deterministic sample."""

import argparse
from collections import defaultdict
import csv
import gzip
import io
from itertools import groupby
import json
from pathlib import Path
import re
import zipfile
import numpy as np
import pandas as pd
from repeat_drug_data import write_json
from repeat_drug_dose_data import canonical
from repeat_drug_dose_replication_data import keys_by_id


def raw_check(root, folder):
    selected = {}
    for stage in ("dose_replication", "dose_expansion"):
        p = folder / stage
        with np.load(p / "inputs.npz") as d, np.load(p / "held.npz") as h:
            q = np.flatnonzero(~d["training"])
            for site in ("CTRPv2", "GDSC2"):
                for key in sorted(set(h["drugs"][h["sites"] == site])):
                    rows = np.flatnonzero((h["sites"] == site) & (h["drugs"] == key))
                    idx = sorted(rows, key=lambda j: h["families"][j])[0]
                    row = q[idx]
                    actual = np.insert(d["neighbors"][row], 2, h["actual"][idx])
                    for c, v in zip(10 ** d["concentrations_log10"][row], actual):
                        selected[site, h["families"][idx], key, format(c, ".6g")] = v
    checked = check_selected_wells(root, folder, selected)
    write_json(folder / "independent_well_audit.json", checked)
    print(json.dumps(checked))


def check_selected_wells(root, folder, selected):
    """Reconstruct only the requested donor, compound and physical dose keys."""
    reg = pd.read_csv(
        root / "source-archives/organoid-fitness-published/depmap24q4/Model.csv",
        dtype=str,
        keep_default_na=False,
    )
    names = defaultdict(set)
    cosmic = defaultdict(set)
    for m in reg.itertuples():
        if m.PatientID and m.ModelType == "Cell Line":
            for n in {m.CellLineName, m.CCLEName.split("_")[0], m.StrippedCellLineName}:
                if n:
                    names[canonical(n)].add(m.PatientID)
            if m.COSMICID:
                cosmic[m.COSMICID].add(m.PatientID)

    def identify(alias, cos=""):
        n = names.get(canonical(alias), set())
        c = cosmic.get(cos, set())
        if c and n and c != n:
            return None
        return next(iter(c | n)) if len(c | n) == 1 else None

    mapped = root / "analyses/2026-12-05-multitask-drug"
    drugs = pd.read_csv(mapped / "source/drug-name-map.csv", dtype=str)
    keys = {r[2] for r in selected}
    vals = defaultdict(list)
    ctr = keys_by_id(drugs, "ctrp2_master_cpd_id", "ctrp2_inchikey", keys)
    with zipfile.ZipFile(mapped / "replication/source/ctrp20.zip") as arc:

        def read(name):
            return csv.DictReader(io.TextIOWrapper(arc.open(name)), delimiter="\t")

        cells = {
            r["master_ccl_id"]: identify(r["ccl_name"])
            for r in read("v20.meta.per_cell_line.txt")
        }
        exs = defaultdict(set)
        for r in read("v20.meta.per_experiment.txt"):
            who = cells.get(r["master_ccl_id"])
            if who and r["snp_fp_status"] == "SNP-matched-reference":
                exs[r["experiment_id"]].add(who)
        exs = {k: next(iter(v)) for k, v in exs.items() if len(v) == 1}
        for r in read("v20.data.per_cpd_well.txt"):
            cid = int(r["master_cpd_id"])
            if cid not in ctr or r["experiment_id"] not in exs:
                continue
            k = (
                "CTRPv2",
                exs[r["experiment_id"]],
                ctr[cid],
                format(float(r["cpd_conc_umol"]), ".6g"),
            )
            if k in selected and r["bsub_value_log2"] not in ("NA", ""):
                vals[k].append(2.0 ** float(r["bsub_value_log2"]))
    sanger = keys_by_id(drugs, "gdsc_drugid", "gdsc_inchikey", keys)
    wanted = {r[1] for r in selected if r[0] == "GDSC2"}
    with gzip.open(
        folder / "dose/source/GDSC2_public_raw_data_25Feb20.csv.gz", "rt"
    ) as f:
        for _, it in groupby(csv.DictReader(f), key=lambda r: r["BARCODE"]):
            first = next(it)
            who = identify(first["CELL_LINE_NAME"], first["COSMIC_ID"])
            if who not in wanted or first["ASSAY"] != "Glo" or first["DURATION"] != "4":
                continue
            plate = [first, *it]
            dmso = [float(r["INTENSITY"]) for r in plate if r["TAG"] == "NC-1"]
            blank = [float(r["INTENSITY"]) for r in plate if r["TAG"] == "B"]
            if min(len(dmso), len(blank)) < 3:
                continue
            low = np.median(blank)
            high = np.median(dmso)
            if high <= low:
                continue
            for r in plate:
                if not re.fullmatch(r"L\d+-D\d+-S", r["TAG"]):
                    continue
                key = sanger.get(int(r["DRUG_ID"]))
                if key:
                    k = ("GDSC2", who, key, format(float(r["CONC"]), ".6g"))
                    if k in selected:
                        vals[k].append((float(r["INTENSITY"]) - low) / (high - low))
    errs = {s: [] for s in ("CTRPv2", "GDSC2")}
    for k, target in selected.items():
        if k not in vals:
            raise ValueError(f"Raw join missing {k}")
        errs[k[0]].append(abs(float(np.mean(vals[k])) - target))
    checked = {
        s: {
            "checked_doses": len(diffs),
            "compounds": len({k[2] for k in selected if k[0] == s}),
            "maximum_absolute_error": max(diffs),
        }
        for s, diffs in errs.items()
    }
    if any(v["maximum_absolute_error"] > 1e-8 for v in checked.values()):
        raise ValueError(checked)
    return checked


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    raw_check(a.root, a.folder)
