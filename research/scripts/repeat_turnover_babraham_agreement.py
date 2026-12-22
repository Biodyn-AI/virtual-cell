"""Compare only true six-hour paired-backbone and author-group measurements by physical culture."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json
from scipy.stats import spearmanr


def compare_group(native, groups, series):
    genes, physical = list(groups["gene"]), list(groups["physical"])
    if len(set(genes)) != len(genes) or physical.count(series) != 1:
        raise ValueError("Ambiguous gene or physical culture identity")
    by_gene = {
        gene: float(value)
        for gene, value in zip(
            genes, groups["early"][:, physical.index(series)], strict=True
        )
        if np.isfinite(value)
    }
    old = native["genes"]
    shared = sorted(set(by_gene) & set(old))
    if len(shared) < 3:
        raise ValueError("Insufficient matched measurements for a correlation")
    a = np.array([old[g] for g in shared])
    b = np.array([by_gene[g] for g in shared])
    difference = a - b
    return {
        "native_two_backbone_genes": len(old),
        "group_observed_genes": len(by_gene),
        "matched_genes": len(shared),
        "median_native_old_fraction": float(np.median(a)),
        "median_group_old_fraction": float(np.median(b)),
        "median_signed_native_minus_group": float(np.median(difference)),
        "mean_absolute_difference": float(np.mean(np.abs(difference))),
        "spearman": float(spearmanr(a, b).statistic),
    }


def verify(root, series):
    folder = root / "native_early" / series
    peptides = folder / "native_peptides.json"
    receipt = json.loads((folder / "native_receipt.json").read_text())
    if (
        digest(peptides) != receipt["peptide_sha256"]
        or receipt["hours"] != 6
        or receipt["series"] != series
    ):
        raise ValueError("Unexpected six-hour series or precursor projection")
    native = json.loads(peptides.read_text())
    registration = json.loads((root / "author_group_early_roster.json").read_text())
    rows = native["peptide_ratios"]
    keys = {(g, s) for g, s, _ in rows}
    if len(keys) != len(rows):
        raise ValueError("Duplicated native gene/backbone measurements")
    gene_measurements = {}
    for gene, _, old in rows:
        gene_measurements.setdefault(gene, []).append(old)
    reconstructed = {
        gene: float(np.median(values))
        for gene, values in gene_measurements.items()
        if len(values) >= 2
    }
    if reconstructed != native["genes"]:
        raise ValueError("Independent backbone medians differ from the saved fractions")
    output = {
        "series": series,
        "peptides_sha256": digest(peptides),
        "native_receipt_sha256": digest(folder / "native_receipt.json"),
        "all_paired_backbones": len(keys),
        "genes_with_one_or_more": len(gene_measurements),
        "two_backbone_genes": len(reconstructed),
        "early_physical_comparisons": {},
    }
    for ms in (1, 2):
        path = root / f"author_group_ms{ms}_blind.npz"
        if digest(path) != registration["panels"][str(ms)]["sha256"]:
            raise ValueError("Author-group early source changed")
        with np.load(path) as groups:
            output["early_physical_comparisons"][str(ms)] = compare_group(
                native, groups, series
            ) | {"author_group_sha256": digest(path)}
    save_json(folder / "early_author_agreement.json", output)
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("series", choices=list("ABC"))
    args = cli.parse_args()
    print(json.dumps(verify(args.root, args.series), indent=2))
