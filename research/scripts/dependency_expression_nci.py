"""Form a genuinely external NCI-60 cohort using registered cell identities and full chemical keys."""

import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile
import numpy as np
import openpyxl
import pandas as pd
from dependency_expression_data import gene_matrix, unique_features
from superiority_dependency_bridge_study import digest, folders

CLONES = [
    {"M14", "MDAMB435", "MDAMB435S", "MDAN"},
    {"U251", "U251MG", "SNB19"},
    {"OVCAR8", "OVCAR8ADR", "NCIADR", "NCIADRRES"},
    {"DU145", "DU145ATCC", "RC01"},
    {"HCT15", "DLD1"},
    {"A549", "A549ATCC"},
    {"HL60", "HL60TB"},
]


def norm(name):
    return re.sub(r"[^A-Z0-9]", "", str(name).upper())


def workbook(folder):
    with zipfile.ZipFile(folder / "source/DTP_NCI60_ZSCORE.zip") as archive:
        content = archive.read("output/DTP_NCI60_ZSCORE.xlsx")
    return openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)


def as_ids(value):
    tokens = re.split("[;|,]", str(value))
    return {int(float(z)) for z in tokens if re.fullmatch(r"\d+(?:\.0+)?", z.strip())}


def annotate_chemicals(frame, drugs, available):
    candidates = defaultdict(set)
    reverse = defaultdict(set)
    wanted = set(drugs)
    for row in frame.itertuples():
        src = set(str(row.ctrp2_inchikey).split(";"))
        dest = set(str(row.nci_inchikey).split(";"))
        key = str(row.inchikey)
        if (
            src != {key}
            or dest != {key}
            or not re.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]", key)
        ):
            continue
        for ns in as_ids(row.nci_id) & available:
            for d in as_ids(row.ctrp2_master_cpd_id):
                reverse[ns].add(d)
                if d in wanted:
                    candidates[d].add(ns)
    return {
        d: min(ns for ns in ids if len(reverse[ns]) == 1)
        for d, ids in candidates.items()
        if any(len(reverse[ns]) == 1 for ns in ids)
    }


def anchor(prediction, calibration_y, cal, test):
    # A unit change is represented in calibration-set standard deviations for each source prediction.
    med = np.median(prediction[cal], 0)
    scale = np.maximum(np.std(prediction[cal], 0), 1e-8)
    z = (prediction - med) / scale
    finite = np.isfinite(calibration_y)
    y0 = np.nanmedian(calibration_y, axis=0)
    r = np.where(finite, calibration_y - y0, 0.0)
    xx = np.where(finite, z[cal], 0.0)
    cross = (xx * r).sum(0)
    ss = (xx * xx).sum(0)
    pooled = np.clip(cross.sum() / max(ss.sum(), 1e-8), 0, 2)
    slope = np.clip((cross + 8 * pooled) / (ss + 8), 0, 2)
    return y0 + z[test] * slope


def prepare(root, study):
    nci = study / "external/nci"
    w = workbook(nci)
    rows = iter(w["all"].values)
    for row in rows:
        if str(row[0]).startswith("NSC #"):
            break
    labels = [s for s in row if isinstance(s, str) and ":" in s]
    available = set()
    # Read identifiers alone, prior to associating any recipient measurements with the candidates.
    for row in w["all"].iter_rows(min_row=10, max_col=1, values_only=True):
        available |= as_ids(row[0])
    w.close()
    with np.load(study / "inputs.npz") as prev:
        old = dict(prev)
    registry, _, _ = folders(root)
    meta = pd.read_csv(registry / "Model.csv", dtype=str, keep_default_na=False)
    meta = meta[meta.PatientID.ne("") & meta.ModelType.eq("Cell Line")]
    refs = defaultdict(set)
    models = meta.set_index("ModelID")
    for cell in meta.itertuples():
        for label in [
            cell.CellLineName,
            cell.StrippedCellLineName,
            cell.CCLEName.split("_")[0],
        ]:
            if label:
                refs[norm(label)].add(cell.ModelID)
    raw = [label.split(":", 1)[1] for label in labels]
    # Exclude published related families from both source references even if the exact eligible recipient differs.
    exclude = set()
    for label in raw:
        key = norm(label)
        group = next((x for x in CLONES if key in x), {key})
        for alias in group | {key}:
            exclude.update(
                models.loc[mid, "PatientID"] for mid in refs.get(alias, set())
            )
    gf = registry / "CRISPRGeneEffect.csv"
    ef = registry / "OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    g = gene_matrix(gf, unique_features(gf), set(old["pilot"]))
    e = gene_matrix(ef, unique_features(ef), set(old["gene_names"]))
    choices = []
    miss = {}
    for full, label in zip(labels, raw):
        key = norm(label)
        direct = "A549" if key == "A549ATCC" else key
        links = refs.get(direct, set())
        if len(links) != 1:
            miss[full] = "ambiguous name" if links else "no unique registry name"
            continue
        mid = next(iter(links))
        m = models.loc[mid]
        fam = m.PatientID
        if (
            mid not in g.index
            or mid not in e.index
            or not m.OncotreeLineage
            or g.loc[mid].isna().mean() > 0.1
            or e.loc[mid].isna().mean() > 0.1
        ):
            miss[full] = "missing molecular profiles or lineage"
            continue
        group = next((sorted(v)[0] for v in CLONES if key in v), fam)
        choices.append(
            dict(
                sample=full,
                family=fam,
                model=mid,
                group=group,
                tissue=m.OncotreeLineage,
            )
        )
    lines = (
        pd.DataFrame(choices)
        .sort_values(["model", "sample"])
        .drop_duplicates("family")
        .drop_duplicates("group")
        .reset_index(drop=True)
    )
    by_hash = sorted(
        range(len(lines)),
        key=lambda i: hashlib.sha256(
            ("nci60-calibration-v1/" + lines.loc[i, "family"]).encode()
        ).digest(),
    )
    lines["cal"] = False
    lines.loc[by_hash[: len(lines) // 3], "cal"] = True
    mapping = pd.read_csv(
        root / "analyses/2026-12-05-multitask-drug/source/drug-name-map.csv",
        dtype=str,
        keep_default_na=False,
    )
    chemicals = annotate_chemicals(mapping, old["drugs"], available)
    drugs = np.array([i for i in old["drugs"] if i in chemicals])
    nsc = [chemicals[i] for i in drugs]
    hist = old["training"]
    keep = ~np.isin(old["patients"][hist], list(exclude))
    aux = ~np.isin(old["aux_patients"], list(exclude))
    d = {
        k: old[k][hist][keep]
        for k in ["patients", "x", "expression", "tissue", "ids", "bucket", "training"]
    }
    extra = dict(
        patients=lines.family.to_numpy(str),
        x=g.loc[lines.model, old["pilot"]].to_numpy("f4"),
        expression=e.loc[lines.model, old["gene_names"]].to_numpy("f4"),
        tissue=lines.tissue.to_numpy(str),
        ids=lines["sample"].to_numpy(str),
        bucket=np.full(len(lines), 9, int),
        training=np.zeros(len(lines), bool),
    )
    for k, item in extra.items():
        d[k] = np.concatenate((d[k], item))
    for k in ["direct", "drugs", "target_index", "gene_names", "pilot", "chemistry"]:
        d[k] = old[k]
    for k in ["aux_patients", "aux_x", "aux_measured"]:
        d[k] = old[k][aux]
    d["y"] = old["y"][keep]
    d["nci_drugs"] = drugs
    d["nsc"] = np.asarray(nsc)
    d["cal"] = lines.cal.to_numpy()
    if set(lines.family) & (set(old["patients"][hist][keep]) | set(d["aux_patients"])):
        raise ValueError("NCI family leakage")
    np.savez_compressed(nci / "inputs.npz", **d)
    lines.to_csv(nci / "roster.tsv", sep="\t", index=False)
    pd.DataFrame({"CTRP": drugs, "NSC": nsc}).to_csv(
        nci / "compound_map.tsv", sep="\t", index=False
    )
    receipt = dict(
        source_sha256=digest(nci / "source/DTP_NCI60_ZSCORE.zip"),
        source="DTP_NCI60_ZSCORE.xlsx, CellMiner 2.16, 2026-10-28",
        physical_cell_columns=len(labels),
        registered_cells=len(choices),
        unique_families=len(lines),
        tissues=lines.tissue.value_counts().to_dict(),
        cal=len(lines) // 3,
        excluded_source_families=sorted(exclude),
        ctrp_history=int(keep.sum()),
        aux_history=int(aux.sum()),
        eligible_drugs=len(drugs),
        nci_identifiers=len(available),
        unmatched_lines=miss,
    )
    (nci / "cohort.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        {
            k: v
            for k, v in receipt.items()
            if k not in ["excluded_source_families", "unmatched_lines"]
        },
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("study", type=Path)
    a = p.parse_args()
    prepare(a.root, a.study)
