"""Project only six-hour precursor channels from the Nagoya WT and KO acquisition matrix."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_turnover_6to7_data import role
from repeat_turnover_babraham_dia import unique_backbones
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz

META = [
    "Genes",
    "Protein.Group",
    "Stripped.Sequence",
    "Precursor.Charge",
    "Modified.Sequence",
    "Proteotypic",
]


def early_columns(header):
    cols = {}
    for name in header:
        found = re.search(r"_(WT|KO)_6h_([123])\.raw$", name)
        if found:
            cols[name] = (found[1], int(found[2]))
    if (
        set(cols.values()) != {(state, r) for state in ("WT", "KO") for r in (1, 2, 3)}
        or len(cols) != 6
    ):
        raise ValueError("Incomplete or duplicated six-hour physical roster")
    return cols


def isotope_key(modified, sequence):
    if re.sub(r"\(UniMod:\d+\)", "", modified) != sequence or not (
        "R" in sequence or "K" in sequence
    ):
        return None
    tags = {"K": "(UniMod:259)", "R": "(UniMod:267)"}
    labeled = sum(modified.count(k + t) for k, t in tags.items())
    if labeled != sum(modified.count(t) for t in tags.values()):
        return None
    if labeled == 0:
        return modified, "light"
    if labeled != sequence.count("K") + sequence.count("R"):
        return None
    return modified.replace(tags["K"], "").replace(tags["R"], ""), "heavy"


def channels(rows, samples):
    table = rows[
        rows["Genes"].str.fullmatch(r"[A-Za-z0-9._-]+", na=False)
        & rows["Protein.Group"].str.fullmatch(r"[A-Za-z0-9._-]+", na=False)
        & (rows["Proteotypic"] == 1)
    ].copy()
    isotopes = [
        isotope_key(m, s)
        for m, s in zip(
            table["Modified.Sequence"], table["Stripped.Sequence"], strict=True
        )
    ]
    table["isotope"] = [r[1] if r else None for r in isotopes]
    table["precursor"] = [r[0] if r else None for r in isotopes]
    table["gene"] = table["Genes"].str.upper()
    table["sequence"] = table["Stripped.Sequence"]
    dimensions = ["gene", "sequence", "precursor", "Precursor.Charge", "isotope"]
    matrix = table.groupby(dimensions)[samples].median()
    light, heavy = (
        matrix.xs("light", level="isotope"),
        matrix.xs("heavy", level="isotope"),
    )
    return light, heavy


def paired(rows, samples):
    light, heavy = channels(rows, samples)
    old = light.where(light > 0) / (light.where(light > 0) + heavy.where(heavy > 0))
    return old.replace([np.inf, -np.inf], np.nan).dropna(how="all").reset_index()


def issue(root, fasta):
    path = root / "sealed_matrix/293_pSILAC_report.pr_matrix.tsv"
    expected = json.loads((root / "precursor_source.json").read_text())
    if (
        digest(path) != expected["sha256"]
        or digest(fasta)
        != json.loads(fasta.with_suffix(".json").read_text())["uncompressed_sha256"]
    ):
        raise ValueError("Original matrix or sequence reference changed")
    header = (root / "precursor_header.txt").read_text().strip().split("\t")
    selected = early_columns(header)
    # pandas never decodes cells from other acquisition columns, including 24h.
    rows = pd.read_csv(path, sep="\t", usecols=META + list(selected), low_memory=False)
    measure = paired(rows, list(selected))
    identities = list(
        measure[["gene", "sequence"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )
    whitelist = pd.DataFrame(
        unique_backbones(identities, fasta), columns=["gene", "backbone"]
    )
    whitelist["isobar"] = whitelist.backbone.str.replace("I", "L")
    measure["isobar"] = measure.sequence.str.replace("I", "L")
    valid = measure.merge(
        whitelist.drop_duplicates(), on=["gene", "isobar"], validate="many_to_one"
    )
    summary = {
        "author_matrix": expected["sha256"],
        "fasta_sha256": digest(fasta),
        "panels": {},
    }
    for state in ("WT", "KO"):
        cs = [
            next(k for k, v in selected.items() if v == (state, r)) for r in (1, 2, 3)
        ]
        series = (
            valid.groupby(["gene", "backbone"])[cs]
            .median()
            .stack()
            .rename("old")
            .reset_index()
        )
        series.columns = ["gene", "sequence", "source", "old"]
        series["rep"] = series.source.map(lambda k: selected[k][1])
        peptide = root / (state + "_6h_peptides.npz")
        save_npz(
            peptide,
            {
                k: series[k].to_numpy(dtype=str if k in ("gene", "sequence") else None)
                for k in ("gene", "sequence", "rep", "old")
            },
        )
        group = series.groupby(["gene", "rep"]).old
        n = group.size().unstack().reindex(columns=[1, 2, 3]).fillna(0).astype(int)
        old = (
            group.median()
            .unstack()
            .reindex(index=n.index, columns=n.columns)
            .where(n >= 2)
            .dropna(how="all")
        )
        ids = old.index.to_numpy(str)
        values = old.to_numpy()
        anchor = np.array([role(s) for s in ids], bool)
        out = root / (state + "_blind.npz")
        save_npz(
            out,
            {
                "ids": ids,
                "gene": ids,
                "group": ids,
                "anchor": anchor,
                "early": values,
                "early_backbones": n.loc[ids].to_numpy(),
                "physical": np.array(["1", "2", "3"]),
                "hours": np.repeat(6.0, 3),
                "condition": np.repeat(state, 3),
            },
        )
        summary["panels"][state] = {
            "source_columns": cs,
            "eligible": len(ids),
            "held": int((~anchor).sum()),
            "calibration": int(anchor.sum()),
            "physical_eligible": np.isfinite(values).sum(0).tolist(),
            "paired_backbone_series": len(series),
            "old_fraction_median": np.nanmedian(values, axis=0).tolist(),
            "blind_sha256": digest(out),
            "peptide_sha256": digest(peptide),
        }
    save_json(root / "six_hour_eligibility.json", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("fasta", type=Path)
    args = cli.parse_args()
    issue(args.root, args.fasta)
