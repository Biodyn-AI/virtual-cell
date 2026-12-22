"""Quantify the contribution of peptide choice to six-hour culture repeatability."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def index_peptides(rows):
    peptides = {}
    for gene, sequence, value in rows:
        by_sequence = peptides.setdefault(gene, {})
        if sequence in by_sequence:
            raise ValueError("Duplicate gene/backbone identity")
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid old fraction")
        by_sequence[sequence] = value
    return peptides


def compare(a, b, groups):
    shared = {
        gene: sorted(a[gene].keys() & b[gene].keys()) for gene in a.keys() & b.keys()
    }
    eligible = {gene for gene, peptides in shared.items() if len(peptides) >= 2}
    panel = sorted(eligible.intersection(*[set(group) for group in groups.values()]))
    if len(panel) < 3:
        raise ValueError("Insufficient matched primary-panel genes")
    pairs = {
        "all_native": [
            [np.median(list(culture[g].values())) for culture in (a, b)] for g in panel
        ],
        "matched_native": [
            [np.median([culture[g][s] for s in shared[g]]) for culture in (a, b)]
            for g in panel
        ],
        **{name: [group[g] for g in panel] for name, group in groups.items()},
    }
    estimates = {}
    differences = {}
    for name, values in pairs.items():
        early_a, early_b = np.asarray(values).T
        differences[name] = np.abs(early_b - early_a)
        estimates[name] = {
            "mean_absolute_difference": float(np.mean(differences[name])),
            "median_signed_B_minus_A": float(np.median(early_b - early_a)),
            "spearman": float(spearmanr(early_a, early_b).statistic),
        }
    # Each resampled unit contributes the same gene to both measurement strategies.
    change = differences["all_native"] - differences["matched_native"]
    rng = np.random.default_rng(384702)
    draws = [rng.choice(change, len(change), replace=True).mean() for _ in range(2000)]
    return {
        "cultures": {
            label: {
                "genes_any_backbone": len(culture),
                "genes_two_backbones": sum(len(values) >= 2 for values in culture.values()),
                "gene_backbones": sum(map(len, culture.values())),
            }
            for label, culture in (("A", a), ("B", b))
        },
        "genes_observed_both": len(shared),
        "genes_two_shared_backbones": len(eligible),
        "eligible_same_panel_genes": len(panel),
        "shared_backbones_in_primary_panel": sum(len(shared[g]) for g in panel),
        "available_backbones_in_primary_panel": {
            label: sum(len(culture[g]) for g in panel) for label, culture in (("A", a), ("B", b))
        },
        "estimates": estimates,
        "all_minus_matched_mean_absolute_difference": float(np.mean(change)),
        "paired_95_gene_interval": np.quantile(draws, (0.025, 0.975)).tolist(),
    }


def audit(root):
    sources = {}
    cultures = []
    for label in ("A", "B"):
        folder = root / "native_early" / label
        peptide = folder / "native_peptides.json"
        receipt = json.loads((folder / "native_receipt.json").read_text())
        sources[str(peptide.relative_to(root))] = digest(peptide)
        if (receipt["series"], receipt["hours"], receipt["peptide_sha256"]) != (
            label, 6, sources[str(peptide.relative_to(root))]
        ):
            raise ValueError("Native physical culture, time or checksum differs")
        cultures.append(index_peptides(json.loads(peptide.read_text())["peptide_ratios"]))
    groups = {}
    register = json.loads((root / "author_group_early_roster.json").read_text())
    for ms in ("1", "2"):
        path = root / f"author_group_ms{ms}_blind.npz"
        sources[path.name] = digest(path)
        if sources[path.name] != register["panels"][ms]["sha256"]:
            raise ValueError("Original early author table changed")
        with np.load(path, allow_pickle=False) as table:
            names = table["gene"].tolist()
            physical = table["physical"].tolist()
            if len(set(names)) != len(names) or any(physical.count(x) != 1 for x in "AB"):
                raise ValueError("Ambiguous physical or gene identity")
            early = table["early"][:, [physical.index(x) for x in "AB"]]
            groups["MS" + ms] = {
                name: pair for name, pair in zip(names, early, strict=True)
                if np.isfinite(pair).all()
            }
    return compare(*cultures, groups) | {"sources_sha256": sources}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    save_json(args.root / "native_early/paired_backbone_repeatability.json", audit(args.root))
