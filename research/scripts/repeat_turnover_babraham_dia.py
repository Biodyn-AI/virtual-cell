"""Reconstruct early peptide fractions from AlphaDIA identifications and physical isotope pairs."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.SeqIO.FastaIO import SimpleFastaParser
from repeat_turnover_external_data import digest
from repeat_turnover_raw_silac import K8, R10, assign, pairs
from repeat_turnover_sparse_source import save_json

COLUMNS = [
    "raw.name",
    "precursor.sequence",
    "precursor.charge",
    "precursor.mz.library",
    "precursor.rt.observed",
    "precursor.decoy",
    "pg.genes",
    "pg.qval",
    "precursor.qval",
]


def fasta_labels(fasta):
    """Resolve AlphaDIA's UniProt entry names from the exact search database."""
    labels = defaultdict(set)
    with fasta.open() as stream:
        for header, _ in SimpleFastaParser(stream):
            match = re.search(r"\bGN=(\S+)", header)
            if match:
                gene = match[1].upper()
                entry = header.split()[0].split("|")[-1].upper()
                labels[entry].add(gene)
                labels[gene].add(gene)
    return {key: next(iter(genes)) for key, genes in labels.items() if len(genes) == 1}


def identified_psms(report, run, known_genes):
    observed_runs = {Path(name).stem for name in report["raw.name"].astype(str)}
    if observed_runs != {run}:
        raise ValueError("Report includes a different native acquisition")
    rows = []
    for _, sequence, charge, mass, stamp, decoy, gene, pg_q, pr_q in report[
        COLUMNS
    ].itertuples(index=False, name=None):
        gene = str(gene).upper()
        if (
            decoy != 0
            or gene not in known_genes
            or not (0 <= pg_q <= 0.01 and 0 <= pr_q <= 0.01)
        ):
            continue
        if (
            not isinstance(sequence, str)
            or not np.isfinite([charge, mass, stamp]).all()
            or mass <= 0
            or stamp < 0
        ):
            continue
        if charge not in (2, 3, 4):
            continue
        modification = sequence.count("K") * K8 + sequence.count("R") * R10
        if modification > 0:
            rows.append(
                (
                    int(charge),
                    float(mass),
                    float(mass + modification / charge),
                    float(stamp),
                    gene,
                    sequence,
                )
            )
    return rows


def unique_backbones(rows, fasta):
    """Reject backbones that can originate in another reviewed gene, including I/L isobars."""
    spelling = {}
    for row in rows:
        peptide = row[-1]
        isobar = peptide.replace("I", "L")
        spelling[isobar] = min(spelling.get(isobar, peptide), peptide)
    if not spelling:
        return []
    # Retrieve candidate backbones by their short prefix, then check their full
    # sequence at that position. Search all protein positions, including mature
    # N termini and matches through alternative cleavage sites.
    width = min(6, min(map(len, spelling)))
    prefixes = defaultdict(list)
    for isobar in spelling:
        prefixes[isobar[:width]].append(isobar)
    memberships = defaultdict(set)
    with fasta.open() as stream:
        for header, sequence in SimpleFastaParser(stream):
            match = re.search(r"\bGN=(\S+)", header)
            gene = match[1].upper() if match else "@" + header.split()[0]
            sequence = sequence.replace("I", "L")
            for i in range(len(sequence) - width + 1):
                for candidate in prefixes.get(sequence[i : i + width], ()):
                    if sequence.startswith(candidate, i):
                        memberships[candidate].add(gene)
    unique = []
    for row in rows:
        isobar = row[-1].replace("I", "L")
        if memberships[isobar] == {row[-2]}:
            # One observed representative per mass-indistinguishable backbone
            # prevents I/L spelling from increasing the enrollment count.
            unique.append((*row[:-1], spelling[isobar]))
    return unique


def project(root, series):
    source = root / "source"
    plan = json.loads((root / "registration.json").read_text())
    name = plan["physical_runs"]["6"][series]
    raw = source / name
    if (
        raw.stat().st_size != plan["raw"][name]["bytes"]
        or digest(raw) != raw.with_name(name + ".sha256").read_text().strip()
    ):
        raise ValueError("Unverified original early DIA file")
    folder = root / "native_early" / series
    report = folder / "identification/precursors.parquet"
    peaks = folder / "isotopes.consensusXML"
    fasta = source / "UP000005640_reviewed.fasta"
    fasta_hash = json.loads((source / "UP000005640_reviewed.json").read_text())[
        "uncompressed_sha256"
    ]
    if digest(fasta) != fasta_hash:
        raise ValueError("Search database changed")
    labels = fasta_labels(fasta)
    precursors = pd.read_parquet(report, columns=COLUMNS)
    precursors["pg.genes"] = precursors["pg.genes"].str.upper().map(labels)
    psms = identified_psms(precursors, raw.stem, set(labels.values()))
    identified = len(psms)
    psms = unique_backbones(psms, fasta)
    found = assign(pairs(peaks), psms, old_is_heavy=False, retain_peptides=True)
    save_json(folder / "native_peptides.json", found)
    save_json(
        folder / "native_receipt.json",
        {
            "raw": name,
            "hours": 6,
            "series": series,
            "source_sha256": digest(raw),
            "native_peptide_rows": len(found["peptide_ratios"]),
            "two_backbone_genes": len(found["genes"]),
            "qc_passed_precursors": len(psms),
            "q_passed_single_gene_precursors_before_backbone_uniqueness": identified,
            "report_rows": len(precursors),
            "fasta_sha256": fasta_hash,
            "alpha_report_sha256": digest(report),
            "openms_pairs_sha256": digest(peaks),
            "peptide_sha256": digest(folder / "native_peptides.json"),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("series", choices=list("ABC"))
    args = cli.parse_args()
    project(args.root, args.series)
