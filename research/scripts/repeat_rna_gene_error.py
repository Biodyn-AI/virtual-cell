"""Apply the frozen gene-specific washout correction to a complete earlier-clock site cohort."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np


def gene_error_components(counts, folds, chromosomes, slopes):
    """Return the next exponential anchor, site offset and fitted gene-specific term."""
    counts, folds, chromosomes = map(np.asarray, (counts, folds, chromosomes))
    if (counts.ndim != 3 or counts.shape[1:] != (3, 2) or not len(counts)
            or not np.issubdtype(counts.dtype, np.integer) or (counts < 0).any()
            or (counts[:, :, 0] > counts[:, :, 1]).any() or (counts[:, :, 1] == 0).any()
            or folds.shape != (len(counts),) or chromosomes.shape != folds.shape):
        raise ValueError("Expected complete converted and total counts at zero, two and four hours")
    fractions = (counts[:, :, 0] + .5) / (counts[:, :, 1] + 1.)
    previous, anchor = np.clip(fractions[:, 1:] ** 2 / fractions[:, [0]], 0, 1).T
    depth = counts[:, 2, 1]
    error = counts[:, 2, 0] / depth - previous
    shared = np.empty(len(counts))
    slope = np.empty(len(counts))
    for fold, chromosome in sorted(set(zip(folds, chromosomes))):
        try:
            coefficient = slopes[str(fold)][str(chromosome)]
        except KeyError as exc:
            raise ValueError(f"No calibrated coefficient for fold {fold}, chromosome {chromosome}") from exc
        allowed = (folds != fold) & (chromosomes != chromosome) & (chromosomes != "chrUn")
        if not allowed.any() or not np.isfinite(coefficient):
            raise ValueError("The receiving cohort has insufficient independent earlier measurements")
        target = (folds == fold) & (chromosomes == chromosome)
        shared[target] = np.mean(error[allowed])
        slope[target] = coefficient
    return anchor, shared, slope * (error - shared) * depth / (depth + 20)


def project_forecasts(original, anchor, shared, term):
    """Apply the same level blend, gene blend and additive correction to every column."""
    value, anchor, shared, term = map(np.asarray, (original, anchor, shared, term))
    if (value.ndim != 2 or any(v.shape != (len(value),) for v in (anchor, shared, term))
            or not all(np.isfinite(v).all() for v in (value, anchor, shared, term))
            or np.any((value < 0) | (value > 1))):
        raise ValueError("Expected complete, aligned earlier inputs and bounded native predictions")
    level = np.clip(anchor + shared, 0, 1)
    corrected = np.clip(anchor + shared + term, 0, 1)
    return (value + level[:, None]) / 2, (value + corrected[:, None]) / 2, np.clip(value + term[:, None], 0, 1)


def chromosome_labels(annotation, genes):
    mapping = {g: set() for g in genes}
    with gzip.open(annotation, "rt") as source:
        if not source.readline().startswith("#slamdunk v0.4.3") or "GRCh38_three_prime_utrs.bed" not in source.readline():
            raise ValueError("Expected the original zero-hour gene interval annotation")
        for record in csv.DictReader(source, delimiter="\t"):
            gene = record["Name"].split(".")[0]
            if gene in mapping:
                mapping[gene].add(record["Chromosome"].split("_")[0])
    return np.array([next(iter(mapping[g])) if len(mapping[g]) == 1 else "chrUn" for g in genes])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=Path, required=True, help="Primary site's earlier counts NPZ")
    parser.add_argument("--forecasts", type=Path, required=True, help="Native forecast bank with ids, names and values")
    parser.add_argument("--site", required=True, help="Exact site prefix in the original forecast IDs")
    parser.add_argument("--annotation", type=Path, required=True, help="Original zero-hour, gzipped SLAM-DUNK count table")
    parser.add_argument("--coefficients", type=Path, default=Path(__file__).resolve().parents[1] / "models/rna_gene_error_utrecht.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.counts) as bank:
        use = bank["primary"]
        counts, genes, folds = (bank[key][use] for key in ("counts", "genes", "folds"))
    ids = np.char.add(args.site + "/", genes)
    if len(set(ids)) != len(ids):
        raise ValueError("Expected one site row per enrolled gene")
    with np.load(args.forecasts) as bank:
        positions = dict(zip(bank["ids"], range(len(bank["ids"]))))
        if len(positions) != len(bank["ids"]) or not set(ids) <= positions.keys():
            raise ValueError("Earlier cohort and original forecast identities differ")
        original = bank["values"][[positions[gene] for gene in ids]]
        names = bank["names"].tolist()
    coefficients = json.loads(args.coefficients.read_text())["slopes"]
    chromosome = chromosome_labels(args.annotation, genes)
    anchor, shared, term = gene_error_components(counts, folds, chromosome, coefficients)
    raw = np.column_stack([original, anchor])
    labels = [r + "/" + s for r in ("level_blend", "gene_blend", "add_gene") for s in names + ["two_clock/physical"]]
    values = np.column_stack(project_forecasts(raw, anchor, shared, term))
    # Exclusive creation keeps an earlier independently issued bank intact.
    with args.output.open("xb") as file:
        np.savez_compressed(file, ids=ids, names=labels, values=values, anchor=anchor, shared=shared, gene_term=term)


if __name__ == "__main__":
    main()
