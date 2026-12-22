"""Recover six-hour peptide measurements from registered historical MaxQuant members."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from repeat_turnover_data import gene_name, number
from repeat_turnover_external_data import digest, fields
from repeat_turnover_sparse_source import save_json, save_npz


def positive(raw):
    x = number(raw)
    return x if x > 0 else np.nan


def project_rows(header, rows, requested):
    columns = ["gene", "sequence", "physical", "direct", "old", "new", "envelope"]
    records = {key: [] for key in columns}
    seq, gene, unique, reverse, con = [
        header.index(k)
        for k in [
            "Sequence",
            "Gene names",
            "Unique (Groups)",
            "Reverse",
            "Potential contaminant",
        ]
    ]
    channels = []
    for field in requested:
        _, pair, sample = field.split(" ", 2)
        new, old = pair.split("/")
        channels.append(
            [
                header.index(k)
                for k in [
                    field,
                    f"Intensity {old} {sample}",
                    f"Intensity {new} {sample}",
                ]
            ]
        )
    seen = set()
    for row in rows:
        symbol = gene_name(row[gene])
        if not symbol or row[unique] != "yes" or row[reverse] or row[con]:
            continue
        sequence = row[seq]
        if sequence in seen:
            raise ValueError(f"Duplicate backbone in native peptide table: {sequence}")
        seen.add(sequence)
        for i, targets in enumerate(channels):
            ratio, old, new = [positive(row[j]) for j in targets]
            if not any(np.isfinite([ratio, old, new])):
                continue
            values = [symbol, sequence, i, 1 / (1 + ratio), old, new, old / (old + new)]
            for key, value in zip(columns, values):
                records[key].append(value)
    return {
        k: np.array(
            v, dtype=str if k in columns[:2] else int if k == "physical" else float
        )
        for k, v in records.items()
    }


def project(root, archive, site):
    base = root / "source/historical_acquisition"
    path = base / f"{site}_peptides.txt"
    receipt = json.loads((base / f"{site}_peptides_receipt.json").read_text())
    if receipt["sha256"] != digest(path):
        raise ValueError("Historical peptide member hash mismatch")
    physical, channels = fields(site, 6)
    # MaxQuant evidence-ID fields can exceed the parser default on abundant peptides.
    csv.field_size_limit(32 * 1024**2)
    with path.open() as stream:
        rows = csv.reader(stream, delimiter="\t")
        numeric = project_rows(next(rows), rows, channels)
    out = root / "history" / f"{site}_early_peptides.npz"
    save_npz(out, numeric)
    with np.load(archive / f"{site}_blind.npz") as original:
        original_genes = set(original["gene"])
    direct = np.isfinite(numeric["direct"])
    paired = np.isfinite(numeric["envelope"])
    genes = set(numeric["gene"][direct])
    counts = dict(
        receipt,
        physical=physical,
        channels=channels,
        output_sha256=digest(out),
        source_observations=len(direct),
        direct_observations=int(direct.sum()),
        intensity_ratio_observations=int(paired.sum()),
        direct_genes=len(genes),
        envelope_genes=len(set(numeric["gene"][paired])),
        direct_genes_with_historical_protein_input=len(genes & original_genes),
    )
    save_json(out.with_suffix(".json"), counts)
    print(site, counts, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("site", choices=["swiss", "dundee"])
    args = cli.parse_args()
    project(args.root, args.archive, args.site)
