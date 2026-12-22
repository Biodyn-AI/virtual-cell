"""Reconstruct six-hour Cambridge isotope fractions from pinned, separate physical acquisitions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_turnover_6to7_data import role
from repeat_turnover_babraham_dia import unique_backbones
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def paired_rows(rows, number):
    channels = [f"Abundance F{number} {label} Sample" for label in ("Light", "Heavy")]
    calls = []
    for label in ("Light", "Heavy"):
        fields = [
            k
            for k in rows
            if k.startswith("Found in Sample in ")
            and k.endswith(f" F{number} {label} Sample")
        ]
        if len(fields) != 1:
            raise ValueError("Physical sample or abundance channel differs")
        calls.append(rows[fields[0]])
    old, new = (pd.to_numeric(rows[c], errors="coerce") for c in channels)
    gene = (
        rows["Master Protein Descriptions"]
        .str.extract(r"\bGN=(\S+)", expand=False)
        .str.upper()
    )
    keep = (
        (rows["Confidence"] == "High")
        & (rows["PSM Ambiguity"] == "Unambiguous")
        & pd.to_numeric(rows["Qvality q-value"], errors="coerce").between(0, 0.01)
        & (rows["Contaminant"].astype(str).str.lower() == "false")
        & (pd.to_numeric(rows["Number of Protein Groups"], errors="coerce") == 1)
        & rows["Master Protein Accessions"].str.fullmatch(r"[A-Za-z0-9-]+", na=False)
        & (rows["Quan Info"].fillna("") == "")
        & gene.notna()
        & calls[0].isin(["High", "Peak Found"])
        & calls[1].isin(["High", "Peak Found"])
        & ((calls[0] == "High") | (calls[1] == "High"))
        & np.isfinite(old)
        & np.isfinite(new)
        & (old > 0)
        & (new > 0)
    )
    return pd.DataFrame(
        {
            "gene": gene[keep],
            "sequence": rows.loc[keep, "Sequence"].str.upper(),
            "old": old[keep] / (old[keep] + new[keep]),
            "light": old[keep],
            "heavy": new[keep],
        }
    )


def early(root, fasta):
    manifest = json.loads((root / "physical_registry.json").read_text())
    checks = {
        name: sha
        for name, _, sha in json.loads((root / "six_hour_sources.json").read_text())
    }
    reference = json.loads(fasta.with_suffix(".json").read_text())
    if digest(fasta) != reference["uncompressed_sha256"]:
        raise ValueError("The fixed reference for isobar ambiguity differs")
    pieces = []
    for condition, numbers in {"untrt": [2, 8, 14], "GC7": [5, 11, 17]}.items():
        for rep, number in enumerate(numbers, 1):
            m = manifest[str(number)]
            if (m["cell_line"], m["trt"], m["time"], m["rep"]) != (
                "A549",
                condition,
                "6",
                str(rep),
            ):
                raise ValueError("Author time, condition or biological series differs")
            source = root / "early" / f"Aris_{number}_PeptideGroups.txt"
            if digest(source) != checks[source.name]:
                raise ValueError("The physical source differs from its pinned Git blob")
            paired = paired_rows(
                pd.read_csv(source, sep="\t", low_memory=False), number
            )
            pieces.append(paired.assign(condition=condition, rep=rep))
    pairs = pd.concat(pieces, ignore_index=True)
    # Search all protein positions only once. The existing matcher canonicalizes
    # I/L equivalents and rejects backbones shared by distinct human genes.
    identities = list(
        pairs[["gene", "sequence"]].drop_duplicates().itertuples(index=False, name=None)
    )
    allowed = pd.DataFrame(
        unique_backbones(identities, fasta), columns=["gene", "canonical"]
    )
    allowed["isobar"] = allowed.canonical.str.replace("I", "L")
    pairs["isobar"] = pairs.sequence.str.replace("I", "L")
    clean = pairs.merge(
        allowed.drop_duplicates(), on=["gene", "isobar"], validate="many_to_one"
    )
    summary = {"sources_sha256": checks, "fasta_sha256": digest(fasta), "panels": {}}
    for state, native in clean.groupby("condition"):
        panel = native.groupby(["rep", "gene", "canonical"], as_index=False)[
            ["old", "light", "heavy"]
        ].median()
        peptide_file = root / (state + "_6h_peptides.npz")
        save_npz(
            peptide_file,
            {
                k: panel[k].to_numpy(dtype=str if k in ("gene", "canonical") else None)
                for k in panel
            },
        )
        measured = panel.groupby(["gene", "rep"]).agg(
            n=("old", "size"), old=("old", "median")
        )
        count = measured.n.unstack().reindex(columns=[1, 2, 3]).fillna(0).astype(int)
        old = (
            measured.old.unstack()
            .reindex(index=count.index, columns=count.columns)
            .where(count >= 2)
        )
        enrolled = old.notna().any(axis=1)
        ids = old.index[enrolled].to_numpy(str)
        values = old.loc[ids].to_numpy()
        blind = root / (state + "_blind.npz")
        anchor = np.array([role(g) for g in ids], bool)
        save_npz(
            blind,
            {
                "ids": ids,
                "gene": ids,
                "group": ids,
                "anchor": anchor,
                "early": values,
                "early_backbones": count.loc[ids].to_numpy(),
                "physical": np.array(["1", "2", "3"]),
                "hours": np.array([6.0, 6.0, 6.0]),
                "condition": np.repeat(state, 3),
            },
        )
        summary["panels"][state] = {
            "eligible": len(ids),
            "held": int((~anchor).sum()),
            "calibration": int(anchor.sum()),
            "physical_eligible": np.isfinite(values).sum(0).tolist(),
            "paired_backbone_series": len(panel),
            "old_fraction_median": np.nanmedian(values, axis=0).tolist(),
            "channels_positive_all": bool(
                (panel.light > 0).all() and (panel.heavy > 0).all()
            ),
            "peptide_sha256": digest(peptide_file),
            "blind_sha256": digest(blind),
        }
    save_json(root / "six_hour_eligibility.json", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("fasta", type=Path)
    args = cli.parse_args()
    early(args.root, args.fasta)
