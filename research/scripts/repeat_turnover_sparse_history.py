"""Recover measured six-hour peptide ratios from previously released development studies."""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_turnover_data import (
    SHEETS,
    fraction,
    gene_name,
    old_ratio,
    refseq_map,
    xml_rows,
)
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def single_parent(reference, mapping):
    entries = str(reference).split(";")
    parents = set()
    for entry in entries:
        found = re.search(r"\|ref\|([^.|]+)(?:\.\d+)?\|", entry)
        if not found or found[1] not in mapping:
            return ""
        parents.add(mapping[found[1]])
    return next(iter(parents)) if len(parents) == 1 else ""


def backbone(form):
    form = str(form or "").strip("_")
    flanks = re.fullmatch(r"[A-Z-]\.(.+)\.[A-Z-]", form)
    if flanks:
        form = flanks[1]
    form = re.sub(r"\([^()]*\)", "", form)
    return form if re.fullmatch("[A-Z]+", form) else ""


def collapse(observations):
    columns = ["gene", "sequence", "physical", "direct"]
    rows = pd.DataFrame(observations, columns=columns)
    rows = rows.loc[rows.sequence != ""].copy()
    unique = rows.groupby("sequence").gene.nunique()
    # Ambiguous parent assignments count as an additional possible gene, even when
    # their own six-hour observation is missing.
    clean = rows.loc[rows.sequence.map(unique).eq(1) & rows.gene.ne("")].dropna()
    clean = clean.groupby(columns[:3], as_index=False).direct.median()
    return {
        col: clean[col].to_numpy(dtype=str if col in columns[:2] else None)
        for col in columns
    }


def source_rows(root, site, path):
    if site == "dalian":
        import xlrd

        parents = refseq_map(root)
        sheet = xlrd.open_workbook(path, on_demand=True).sheet_by_name("S4-Peptide")
        if sheet.row_values(0)[:8] != [
            "Sequence",
            "Reference",
            "Quantification num",
            "0.0 h",
            "RSD",
            "3.0 h",
            "RSD",
            "6.0 h",
        ]:
            raise ValueError("Unexpected Dalian reporter header")
        for r in range(1, sheet.nrows):
            yield (
                single_parent(sheet.cell_value(r, 1), parents),
                backbone(sheet.cell_value(r, 0)),
                0,
                fraction(sheet.cell_value(r, 7)),
            )
    else:
        cols = ["J", "K", "L", "M"]
        rows = xml_rows(path, "pSILAC", ["A", "C"], cols, 0, lambda _: True)
        _, label = next(rows)
        _, header = next(rows)
        if (
            label[0]
            != "Newly-synthesized-to-pre-existing abundance ratio for peptidoforms"
            or header != [f"6h_R{i}_N/P" for i in range(1, 5)]
        ):
            raise ValueError("Unexpected Munich peptidoform reporter header")
        for (form, raw_gene), ratios in rows:
            gene, seq = gene_name(raw_gene), backbone(form)
            for physical, ratio in enumerate(ratios):
                yield gene, seq, physical, old_ratio(ratio)


def project(root, output, site):
    path = root / "source" / ("srep01827-s2.xls" if site == "dalian" else SHEETS[site])
    numeric = collapse(source_rows(root, site, path))
    out = output / f"{site}_early_peptides.npz"
    save_npz(out, numeric)
    with np.load(root / f"{site}_blind.npz") as inputs:
        historical_genes = {str(g).upper() for g in inputs["gene"] if g}
    genes = np.unique(numeric["gene"])
    by_gene = pd.DataFrame(numeric).groupby("gene").sequence.nunique()
    counts = {
        "source": path.name,
        "source_sha256": digest(path),
        "output_sha256": digest(out),
        "observed_rows": len(numeric["gene"]),
        "genes": len(genes),
        "distinct_sequences": len(set(numeric["sequence"])),
        "single_sequence_genes": int((by_gene == 1).sum()),
        "genes_with_historical_protein_input": len(set(genes) & historical_genes),
        "physical_indices": [int(k) for k in np.unique(numeric["physical"])],
    }
    save_json(out.with_suffix(".json"), counts)
    print(site, counts, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("site", choices=["dalian", "munich"])
    args = cli.parse_args()
    project(args.archive, args.output, args.site)
