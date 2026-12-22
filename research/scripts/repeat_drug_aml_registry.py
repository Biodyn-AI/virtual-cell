"""Resolve patient, specimen, concentration and exact compound metadata without reading assay outcomes."""

import argparse
import hashlib
import io
import json
import math
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
from lxml import etree
from repeat_drug_data import digest, write_json
from repeat_drug_dose_data import five_indices


def resolve_specimens(records, mapping):
    dna, rna = "dbgap_dnaseq_sample", "dbgap_rnaseq_sample"
    subjects = mapping.groupby("dbgap_subject_id").patientId.nunique()
    if subjects.max() != 1:
        raise ValueError("Nonunique dbGaP subject to patient map")
    records = records.copy()
    choices = []
    for col in (dna, rna):
        known = mapping.dropna(subset=[col]).set_index(col)
        if not known.index.is_unique:
            raise ValueError("Duplicate sequencing barcode")
        barcode = records[col]
        subject = barcode.map(known.dbgap_subject_id)
        if ((barcode.notna()) & (subject.fillna("") != records.dbgap_subject_id)).any():
            raise ValueError("Sequencing barcode and source subject disagree")
        choices.append(barcode.map(known.labId))
    a, b = choices
    if (a.notna() & b.notna() & (a != b)).any():
        raise ValueError("DNA and RNA specimen identifiers disagree")
    records["specimen"] = a.fillna(b)
    records["patient"] = records.dbgap_subject_id
    if records.specimen.isna().any():
        raise ValueError("Raw specimen has no unique matching identifier")
    return records


def choose_specimens(frame, drugs):
    take = frame[frame.drug.isin(drugs)].copy()
    counts = take.groupby(["site", "patient", "specimen"]).drug.nunique().reset_index()
    sel = counts.sort_values(
        ["site", "patient", "drug", "specimen"], ascending=[True, True, False, True]
    ).drop_duplicates(["site", "patient"])
    take = take.merge(sel[["site", "patient", "specimen"]], validate="many_to_one")
    calibration = set()
    for site, values in sel.groupby("site"):
        ordered = sorted(
            values.patient.unique(),
            key=lambda p: hashlib.sha256(f"aml-dose-v1/{site}/{p}".encode()).digest(),
        )
        calibration.update((site, p) for p in ordered[: math.ceil(len(ordered) / 5)])
    take["training"] = [(s, p) in calibration for s, p in zip(take.site, take.patient)]
    return take


def helsinki_sheet(z, prefix):
    path = next(k for k in z.namelist() if Path(k).name.startswith(prefix))
    return z.read(path)


def helsinki_columns(raw, allowed):
    # Read only sample, compound and dose cells. XML holds held responses as uninterpreted text.
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        strings = [
            "".join(t.text or "" for t in s.iter(ns + "t"))
            for s in etree.fromstring(z.read("xl/sharedStrings.xml"))
        ]
        with z.open("xl/worksheets/sheet1.xml") as sheet:
            for _, row in etree.iterparse(sheet, events=("end",), tag=ns + "row"):
                number = int(row.attrib["r"])
                if number > 3:
                    cells = {}
                    for cell in row:
                        col = re.match(r"[A-Z]+", cell.attrib["r"]).group()
                        if col not in allowed:
                            continue
                        value = cell.findtext(ns + "v")
                        if value is not None:
                            cells[col] = (
                                strings[int(value)] if cell.get("t") == "s" else value
                            )
                    if len(cells) == len(allowed):
                        yield number, cells
                row.clear()
                while row.getprevious() is not None:
                    del row.getparent()[0]


def key_queries(source):
    raw = pd.read_csv(
        next(source.glob("*raw_inhibitor*.txt")), sep="\t", usecols=["inhibitor"]
    )
    ohsu = {}
    for name in raw.inhibitor.unique():
        # A leading stereochemical sign is part of the name, e.g. (-)-compound.
        pair = re.fullmatch(r"([^()]+?) \(([^()]+)\)", name)
        ohsu[name] = list(pair.groups()) if pair else [name]
    with zipfile.ZipFile(next(source.glob("7370747*.zip"))) as z:
        library = pd.read_excel(io.BytesIO(helsinki_sheet(z, "File_2_")))
        names = {
            (c["B"], c["C"])
            for _, c in helsinki_columns(helsinki_sheet(z, "File_3.2"), "BC")
        }
        sheet = pd.DataFrame(names, columns=["Compound_ID", "Chemical_compound"])
    # Prefer the named intervention. A fallback is permitted only for an unresolved name.
    helsinki = {
        str(r["FIMM batch ID"]): list(
            dict.fromkeys(
                str(r[k]).strip()
                for k in ("Preferred name", "Non-proprietary name", "Res. code")
                if pd.notna(r[k])
            )
        )
        for _, r in library.iterrows()
    }
    for code, rows in sheet.groupby("Compound_ID"):
        if code not in helsinki and rows.Chemical_compound.nunique() == 1:
            helsinki[code] = [rows.Chemical_compound.iloc[0]]
    return ohsu, helsinki


def lookup(source):
    ohsu, hel = key_queries(source)
    names = sorted(
        {n for group in (ohsu, hel) for options in group.values() for n in options}
    )
    store = source / "pubchem_names"
    store.mkdir(exist_ok=True)

    def one(name):
        out = store / (hashlib.sha256(name.encode()).hexdigest() + ".json")
        if out.exists():
            return
        url = (
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
            + quote(name, safe="")
            + "/property/InChIKey/JSON"
        )
        for attempt in range(5):
            try:
                response = requests.get(url, timeout=22)
                if response.status_code == 404:
                    rows = []
                else:
                    response.raise_for_status()
                    rows = response.json()["PropertyTable"]["Properties"]
                write_json(out, {"query": name, "url": url, "properties": rows})
                return
            except (requests.RequestException, KeyError, ValueError):
                time.sleep(2**attempt)
        # Leave transient failures retryable, distinguish them from an explicit no-match.

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(one, names))
    print(
        "All requested names",
        len(names),
        "cached",
        len(list(store.glob("*.json"))),
        flush=True,
    )


def resolved(options, cache):
    for name in options:
        if name not in cache:
            return None
        entries = cache[name]
        if len(entries) > 1:
            return None
        if entries:
            return entries[0]["InChIKey"]
    return None


def ohsu_rows(source):
    identifiers = ["dbgap_subject_id", "dbgap_dnaseq_sample", "dbgap_rnaseq_sample"]
    columns = identifiers + [
        "inhibitor",
        "run_index",
        "inhibitor_panel",
        "plate_num",
        "well_concentration",
        "passed_qc",
    ]
    tab = pd.read_csv(
        next(source.glob("*raw_inhibitor*.txt")),
        sep="\t",
        usecols=columns,
        dtype={k: "string" for k in identifiers},
    )
    if not tab.passed_qc.all():
        raise ValueError("Expected the public QC-passed well release")
    mapping = pd.read_excel(next(source.glob("*sample_mapping.xlsx")), dtype="string")
    raw = tab[identifiers].drop_duplicates()
    barcode = resolve_specimens(raw, mapping)
    study = tab.merge(barcode, on=identifiers, how="left", validate="many_to_one")
    keys = [
        "patient",
        "specimen",
        "inhibitor",
        "run_index",
        "inhibitor_panel",
        "plate_num",
    ]
    run = study.groupby(keys).well_concentration.unique().reset_index()
    run["grid"] = run.well_concentration.apply(
        lambda v: tuple(sorted({x for x in v if x > 0 and np.isfinite(x)}))
    )
    run["size"] = run.grid.map(len)
    complete = run[run["size"] >= 5].sort_values(
        keys[:3] + ["size"] + keys[3:],
        ascending=[True, True, True, False, True, True, True],
    )
    rows = complete.drop_duplicates(keys[:3]).rename(
        columns={"inhibitor": "source_drug"}
    )[keys[:2] + ["source_drug", "grid"] + keys[3:]]
    return rows, {
        "measurement_rows": len(study),
        "people": study.patient.nunique(),
        "specimens": study.specimen.nunique(),
        "repeat_specimen_donors": int(
            (barcode.groupby("patient").specimen.nunique() > 1).sum()
        ),
        "drug_names": study.inhibitor.nunique(),
        "repeat_panel_run_series": len(complete) - len(rows),
    }


def helsinki_rows(source):
    with zipfile.ZipFile(next(source.glob("7370747*.zip"))) as z:
        specimen = pd.read_excel(
            io.BytesIO(helsinki_sheet(z, "File_0_")),
            usecols=["Sample_ID", "Patient_ID", "DSRT"],
        )
        assay = pd.read_excel(
            io.BytesIO(helsinki_sheet(z, "File_4_")),
            usecols=["Sample_ID", "Patient_ID", "Medium"],
        )
        raw = helsinki_sheet(z, "File_3.2")
    rows = []
    for number, cells in helsinki_columns(raw, "ABHIJKL"):
        grid = tuple(float(cells[k]) / 1000 for k in "HIJKL")
        if min(grid) > 0 and len(set(grid)) == 5 and np.isfinite(grid).all():
            rows.append((cells["A"], cells["B"], tuple(sorted(grid)), number))
    table = pd.DataFrame(
        rows, columns=["specimen", "source_drug", "grid", "worksheet_row"]
    )
    patients = specimen[specimen.DSRT == "available"].merge(
        assay.dropna(subset=["Sample_ID"]),
        on="Sample_ID",
        validate="one_to_one",
        suffixes=("_registry", "_assay"),
    )
    if not (patients.Patient_ID_registry == "FPM_" + patients.Patient_ID_assay).all():
        raise ValueError("Helsinki registry and assay patient IDs disagree")
    joined = table.merge(
        patients[["Sample_ID", "Patient_ID_registry", "Medium"]],
        left_on="specimen",
        right_on="Sample_ID",
        validate="many_to_one",
    )
    joined = joined.rename(columns={"Patient_ID_registry": "patient"}).sort_values(
        ["specimen", "source_drug", "grid", "worksheet_row"]
    )
    if joined.duplicated(["specimen", "source_drug"]).any():
        raise ValueError(
            "Multiple Helsinki assay rows require explicit replicate reconciliation"
        )
    return joined, {
        "measurement_series": len(table),
        "people": joined.patient.nunique(),
        "specimens": joined.specimen.nunique(),
        "repeat_specimen_donors": int(
            (patients.groupby("Patient_ID_registry").Sample_ID.nunique() > 1).sum()
        ),
        "excluded_nonpatient_specimens": len(
            set(table.specimen) - set(joined.specimen)
        ),
        "media": patients.Medium.value_counts().to_dict(),
        "drug_names": joined.source_drug.nunique(),
    }


def register(folder, cell_lines):
    source = folder / "source"
    oh_names, he_names = key_queries(source)
    cache = {
        q["query"]: q["properties"]
        for p in (source / "pubchem_names").glob("*.json")
        if (q := json.loads(p.read_text()))
    }
    names = {"OHSU": oh_names, "Helsinki": he_names}
    meta = {
        s: {k: resolved(opts, cache) for k, opts in mapping.items()}
        for s, mapping in names.items()
    }
    codes = {s: set(m.values()) - {None} for s, m in meta.items()}
    common = set.intersection(*codes.values())
    parts, info = [], {}
    for site, reader in (("OHSU", ohsu_rows), ("Helsinki", helsinki_rows)):
        rows, info[site] = reader(source)
        rows["site"] = site
        rows["drug"] = rows.source_drug.map(meta[site])
        # Two source agents resolving to one structure in one lab are not silently pooled.
        duplicated = {
            d for d, n in rows.groupby("drug").source_drug.nunique().items() if n > 1
        }
        common -= duplicated
        info[site]["ambiguous_multiple_library_agents"] = sorted(duplicated)
        info[site]["unique_resolved_structures"] = len(codes[site])
        info[site]["unresolved_names"] = [k for k, v in meta[site].items() if v is None]
        parts.append(rows)
    all_rows = pd.concat(parts, ignore_index=True)
    enough = (
        all_rows[all_rows.drug.isin(common)]
        .groupby(["drug", "site"])
        .patient.nunique()
        .unstack()
    )
    common = set(enough.index[(enough.fillna(0) >= 10).all(axis=1)])
    chosen = choose_specimens(all_rows, common)
    coverage = (
        chosen.groupby(["drug", "site", "training"])
        .patient.nunique()
        .unstack(["site", "training"], fill_value=0)
    )
    drugs = set(coverage.index[(coverage > 0).all(axis=1)])
    chosen = chosen[chosen.drug.isin(drugs)].reset_index(drop=True)
    previous = set()
    for p in ("dose_replication", "dose_expansion", "dose_new_labs"):
        bank = json.loads((cell_lines / p / "cohort.json").read_text())
        previous.update(v for panel in bank.values() for v in panel["drugs"])
    if chosen.duplicated(["site", "patient", "drug"]).any():
        raise ValueError("Duplicate evaluation unit")
    for site, group in chosen.groupby("site"):
        info[site]["registered"] = {}
        for train, g in group.groupby("training"):
            orig = np.concatenate([np.diff(np.log10(v)) for v in g.grid])
            info[site]["registered"]["calibration" if train else "evaluation"] = {
                "patients": g.patient.nunique(),
                "specimens": g.specimen.nunique(),
                "curves": len(g),
                "drugs": g.drug.nunique(),
                "median_adjacent_dose_fold": float(10 ** np.median(orig)),
                "dose_counts": g.grid.map(len).value_counts().to_dict(),
            }
    chosen["five_doses_uM"] = [
        np.array(g)[five_indices(g)].tolist() for g in chosen.grid
    ]
    cols = [
        "site",
        "patient",
        "specimen",
        "source_drug",
        "drug",
        "training",
        "grid",
        "five_doses_uM",
        "worksheet_row",
        "run_index",
        "inhibitor_panel",
        "plate_num",
    ]
    chosen[cols].to_json(
        folder / "curve_registry.jsonl.gz",
        orient="records",
        lines=True,
        compression="gzip",
        double_precision=15,
    )
    write_json(
        folder / "chemistry.json",
        {
            "verified": meta,
            "queried_names": names,
            "common_eligible": sorted(drugs),
            "also_in_prior_cell_line_studies": sorted(previous & drugs),
        },
    )
    write_json(
        folder / "metadata_summary.json",
        {
            "sites": info,
            "eligible_common_drugs": len(drugs),
            "match_earlier_cell_line_studies": len(drugs & previous),
            "registry_sha256": digest(folder / "curve_registry.jsonl.gz"),
            "chemistry_sha256": digest(folder / "chemistry.json"),
            "frozen_plan_sha256": digest(folder / "frozen_plan.md"),
        },
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("stage", choices=["pubchem", "register"])
    arg.add_argument("folder", type=Path)
    arg.add_argument("--cell-lines", type=Path)
    args = arg.parse_args()
    if args.stage == "pubchem":
        lookup(args.folder / "source")
    else:
        register(args.folder, args.cell_lines)
