"""Form a donor-separated CTRPv2 expression and genetic dependency experiment."""

import argparse
import csv
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd

from multitask_drug import match_donors
from superiority_dependency_bridge import family_bucket
from superiority_dependency_bridge_study import digest, folders


def assay_sources(root):
    previous = root / "analyses/2026-12-05-multitask-drug"
    return (
        previous / "replication/source/ctrp20.zip",
        previous / "source/drug-name-map.csv",
    )


def unique_features(path):
    head = pd.read_csv(path, nrows=0).columns
    symbols = head.str.split(" (", regex=False).str[0]
    return {
        g: c
        for g, c, repeated in zip(symbols, head, symbols.duplicated(keep=False))
        if not repeated
    }


def gene_matrix(path, columns, selected):
    first = next(iter(columns.values()))
    exact = [columns[k] for k in sorted(selected)]
    m = pd.read_csv(path, usecols=[first, *exact], index_col=0)
    m.columns = [c.split(" (")[0] for c in m.columns]
    if not m.index.is_unique:
        raise ValueError("Non-unique DepMap cell index")
    return m


def treatment_map(mappings):
    # Reject ambiguous canonical identities rather than inferring chemistry from drug names.
    pairs = {}
    for row in mappings.itertuples():
        chem = row.inchikey.split("-")[0]
        if re.fullmatch("[A-Z]{14}", chem):
            for identifier in row.ctrp2_master_cpd_id.split(";"):
                if identifier.isdigit():
                    pairs.setdefault(int(identifier), set()).add(chem)
    return {k: next(iter(v)) for k, v in pairs.items() if len(v) == 1}


def matched_experiments(z):
    e = pd.read_table(z.open("v20.meta.per_experiment.txt"))
    return e[e.snp_fp_status.eq("SNP-matched-reference")][
        ["experiment_id", "master_ccl_id"]
    ].drop_duplicates()


def read_curves(z, selected_rows, drug_ids):
    # Select historical experiment IDs independently of their curve values.
    kept = []
    for frame in pd.read_table(
        z.open("v20.data.curves_post_qc.txt"),
        usecols=["experiment_id", "master_cpd_id", "area_under_curve"],
        chunksize=40000,
    ):
        part = frame[
            frame.experiment_id.isin(selected_rows.index)
            & frame.master_cpd_id.isin(drug_ids)
        ].copy()
        part["cell"] = part.experiment_id.map(selected_rows)
        kept.append(part)
    df = pd.concat(kept)
    return df.pivot_table(
        index="cell", columns="master_cpd_id", values="area_under_curve"
    )


def prepare(root, out):
    dep, _, _ = folders(root)
    gene_file = dep / "CRISPRGeneEffect.csv"
    expr_file = dep / "OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    gene_lookup, expr_lookup = unique_features(gene_file), unique_features(expr_file)
    with np.load(
        root / "analyses/2026-12-06-superiority-dependency/gdsc2_inputs.npz"
    ) as prev:
        pilot = prev["pilot"].tolist()
    source, cross = assay_sources(root)
    chemistry = treatment_map(pd.read_csv(cross, dtype=str, keep_default_na=False))
    designs = json.loads(
        (root / "analyses/2026-12-06-superiority-drug/panel/selection.json").read_text()
    )["selected"]
    banned_ids = {i for panel in designs.values() for i in panel}
    banned_chem = {chemistry[i] for i in banned_ids if i in chemistry}
    meta = pd.read_csv(dep / "Model.csv", keep_default_na=False, dtype=str)
    with zipfile.ZipFile(source) as z:
        ex = matched_experiments(z)
        c = pd.read_table(z.open("v20.meta.per_cell_line.txt")).rename(
            columns={"master_ccl_id": "index_ccl"}
        )
        c = c[c.index_ccl.isin(ex.master_ccl_id)].assign(
            snp_fp_status="SNP-matched-reference"
        )
        rows = pd.read_table(z.open("v20.meta.per_compound.txt")).dropna(
            subset=["gene_symbol_of_protein_target", "target_or_activity_of_compound"]
        )
        rows["chemistry"] = rows.master_cpd_id.map(chemistry)
        rows = rows[
            rows.chemistry.notna()
            & ~rows.master_cpd_id.isin(banned_ids)
            & ~rows.chemistry.isin(banned_chem)
        ]
        rows = rows[
            rows.groupby("chemistry").gene_symbol_of_protein_target.transform("nunique")
            == 1
        ]
        rows = rows[
            rows.gene_symbol_of_protein_target.isin(
                gene_lookup.keys() & expr_lookup.keys()
            )
            & rows.target_or_activity_of_compound.str.contains(
                r"\b(?:inhibitor|antagonist|blocker)\b", case=False, regex=True
            )
        ]
        rows = rows.sort_values("master_cpd_id").drop_duplicates("chemistry")
        genes = set(rows.gene_symbol_of_protein_target)
        g = gene_matrix(gene_file, gene_lookup, genes | set(pilot))
        expr = gene_matrix(expr_file, expr_lookup, genes)
        models = meta[
            meta.PatientID.ne("")
            & meta.OncotreeLineage.ne("")
            & meta.ModelType.eq("Cell Line")
            & meta.ModelID.isin(g.index)
        ].sort_values("ModelID")
        models = models[g.loc[models.ModelID, pilot].notna().mean(1).to_numpy() >= 0.9]
        aux = models[models.PatientID.map(family_bucket) < 4].drop_duplicates(
            "PatientID"
        )
        # Match against the entire registry first so omitting poorly profiled cells cannot resolve an ambiguous name.
        all_eligible = meta[
            meta.PatientID.ne("") & meta.ModelType.eq("Cell Line")
        ].assign(SangerModelID=lambda x: x.ModelID)
        lines = match_donors(all_eligible, c, set(all_eligible.ModelID))
        lines = lines[
            lines.ModelID.isin(models.ModelID) & lines.ModelID.isin(expr.index)
        ]
        lines = lines[
            expr.loc[lines.ModelID, sorted(genes)].notna().mean(1).to_numpy() >= 0.9
        ]
        b = lines.PatientID.map(family_bucket)
        lines = lines[b >= 4].reset_index(drop=True)
        b = lines.PatientID.map(family_bucket).to_numpy()
        hist = b < 8
        selected = (
            ex[ex.master_ccl_id.isin(lines.loc[hist, "index_ccl"])]
            .set_index("experiment_id")
            .master_ccl_id
        )
        y = read_curves(z, selected, rows.master_cpd_id).reindex(
            lines.loc[hist, "index_ccl"]
        )
    h = y.count().ge(40) & y.std().gt(1e-8)
    rows = rows[rows.master_cpd_id.isin(y.columns[h])].reset_index(drop=True)
    symbols = sorted(set(rows.gene_symbol_of_protein_target))
    drugs = rows.master_cpd_id.to_numpy()
    if (
        len(set(lines.PatientID) & set(aux.PatientID))
        or lines.PatientID.duplicated().any()
    ):
        raise ValueError("Donor leakage")
    assert all(family_bucket(p) < 8 for p in lines.loc[hist, "PatientID"])
    inputs = dict(
        x=g.loc[lines.ModelID, pilot].to_numpy("f4"),
        expression=expr.loc[lines.ModelID, symbols].to_numpy("f4"),
        aux_x=g.loc[aux.ModelID, pilot].to_numpy("f4"),
        aux_measured=g.loc[aux.ModelID, symbols].to_numpy("f4"),
        aux_patients=aux.PatientID.to_numpy(str),
        direct=np.array([pilot.index(j) if j in pilot else -1 for j in symbols]),
        y=y[drugs].to_numpy("f4"),
        patients=lines.PatientID.to_numpy(str),
        training=hist,
        bucket=b,
        ids=lines.index_ccl.to_numpy(),
        model_ids=lines.ModelID.to_numpy(str),
        tissue=lines.OncotreeLineage.to_numpy(str),
        drugs=drugs,
        target_index=np.array(
            [symbols.index(i) for i in rows.gene_symbol_of_protein_target]
        ),
        gene_names=np.array(symbols),
        pilot=np.array(pilot),
        chemistry=rows.chemistry.to_numpy(str),
    )
    np.savez_compressed(out / "inputs.npz", **inputs)
    rows.to_csv(out / "drug_annotations.tsv", sep="\t", index=False)
    lines.assign(split=b).to_csv(
        out / "roster.tsv",
        columns=["PatientID", "ModelID", "index_ccl", "OncotreeLineage", "split"],
        sep="\t",
        index=False,
    )
    o = {}
    for assay in ["prism", "gdsc2"]:
        with np.load(
            root
            / ("analyses/2026-12-06-superiority-dependency/" + assay + "_inputs.npz")
        ) as prev:
            old = prev["patients"][~prev["training"]]
            o[assay] = dict(
                held_families_intersection=len(
                    set(old) & set(lines.loc[~hist, "PatientID"])
                ),
                gene_overlap=len(set(prev["gene_names"]) & set(symbols)),
            )
    receipt = dict(
        landmarks=len(pilot),
        target_rnas=len(symbols),
        drugs=len(drugs),
        aux=len(aux),
        history=int(hist.sum()),
        held=[int((b == i).sum()) for i in [8, 9]],
        banned_pilot_ids=len(banned_ids),
        banned_chemistry=len(banned_chem),
        prior_overlap=o,
        source_sha256={
            str(p.relative_to(root)): digest(p)
            for p in (dep / "Model.csv", gene_file, expr_file, source, cross)
        },
    )
    (out / "cohort.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt, flush=True)


def raw_held(root, out):
    with np.load(out / "inputs.npz") as q:
        ids = q["ids"][~q["training"]]
        drugs = q["drugs"]
    source, _ = assay_sources(root)
    with zipfile.ZipFile(source) as z:
        ex = matched_experiments(z)
        selected = (
            ex[ex.master_ccl_id.isin(ids)].set_index("experiment_id").master_ccl_id
        )
        first = (
            read_curves(z, selected, drugs).reindex(index=ids, columns=drugs).to_numpy()
        )
        # Independent reader walks the raw tables using the Python standard library.
        exp = {
            int(row["experiment_id"]): int(row["master_ccl_id"])
            for row in csv.DictReader(
                io.TextIOWrapper(z.open("v20.meta.per_experiment.txt")), delimiter="\t"
            )
            if row["snp_fp_status"] == "SNP-matched-reference"
        }
        a = {v: i for i, v in enumerate(ids)}
        b = {v: i for i, v in enumerate(drugs)}
        sums = np.zeros(first.shape)
        counts = np.zeros(first.shape, int)
        for row in csv.DictReader(
            io.TextIOWrapper(z.open("v20.data.curves_post_qc.txt")), delimiter="\t"
        ):
            i = a.get(exp.get(int(row["experiment_id"])))
            j = b.get(int(row["master_cpd_id"]))
            if i is None or j is None:
                continue
            val = float(row["area_under_curve"])
            if np.isfinite(val):
                sums[i, j] += val
                counts[i, j] += 1
    second = np.divide(sums, counts, out=np.full(first.shape, np.nan), where=counts > 0)
    np.testing.assert_allclose(first, second, rtol=0, atol=2e-10, equal_nan=True)
    return first, float(np.nanmax(abs(second - first)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    prepare(a.root, a.out)
