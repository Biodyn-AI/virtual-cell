"""Reproduce the published zero-flank sequence baselines on the historical Munich peptide data."""

import argparse
import hashlib
import importlib.util
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from Bio.SeqIO.FastaIO import SimpleFastaParser
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz

AMINO = "ACDEFGHIKLMNPQRSTVWY"
UPSTREAM = "7ebcbd9254b71ee1862b677fddf2065843680c8a"


def amino_features(sequences):
    rows = []
    for sequence in sequences:
        if not sequence or not set(sequence) <= set(AMINO):
            raise ValueError(f"Unknown amino acid in peptide {sequence}")
        rows.append([sequence.count(residue) / len(sequence) for residue in AMINO])
    return np.asarray(rows, dtype=np.float32)


def verify_git_blob(path, expected):
    content = path.read_bytes()
    actual = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
    if actual != expected:
        raise ValueError("Upstream code does not match the pinned commit")


def select_history(targets, reference):
    # The published code retrieves the first reported parent. Exclude ambiguous
    # historical assignments and variants that cannot be located in the pinned
    # reference, so a held gene cannot reappear in another historical gene fold.
    mapped = defaultdict(list)
    for seq, identities, loss, new24, new6 in targets[
        [
            "Cleaned_Peptidoform",
            "UniProt IDs",
            "Label loss_24h",
            "TurnoverRate_24h",
            "TurnoverRate_6h",
        ]
    ].itertuples(index=False, name=None):
        keys = str(identities).split(";")
        if (
            not seq
            or not set(seq) <= set(AMINO)
            or not np.isfinite([loss, new24, new6]).all()
        ):
            continue
        # The deposit often lists every isoform of the same accession. Require
        # a known parent for every accession and a real peptide match in the
        # reviewed primary sequence. True isoform-only sequences stay unresolved.
        parents = [reference.get(re.sub(r"-[0-9]+$", "", k.strip())) for k in keys]
        if any(p is None for p in parents) or seq not in parents[0][1]:
            continue
        for gene in {g for g, _ in parents}:
            mapped[seq].append(
                (gene, float(loss), 1.0 - float(new24), 1.0 - float(new6))
            )
    sequences, genes, metrics = [], [], []
    for seq, rows in sorted(mapped.items()):
        assigned = {row[0] for row in rows}
        if len(assigned) == 1:
            sequences.append(seq)
            genes.append(assigned.pop())
            metrics.append(np.mean([row[1:] for row in rows], axis=0))
    loss, old24, old6 = np.array(metrics).reshape(-1, 3).T
    return {
        "sequence": np.array(sequences),
        "gene": np.array(genes),
        "loss24": loss,
        "old24": old24,
        "old6": old6,
    }


def prepare(root, fasta):
    record = json.loads((root / "code_tree.json").read_text())
    if record["sha"] != UPSTREAM:
        raise ValueError("Unexpected published software revision")
    target = "scripts/preprocess_data.py"
    source = root / target
    verify_git_blob(
        source, next(x["sha"] for x in record["tree"] if x["path"] == target)
    )
    directory = root / "history"
    csv = directory / "pSILAC_TMT.csv"
    transport = json.loads((directory / "historical_transport.json").read_text())
    if digest(csv) != transport["csv_sha256"] or transport["sheet"] != "pSILAC-TMT":
        raise ValueError("Historical peptide training archive differs")
    registry = json.loads(fasta.with_suffix(".json").read_text())
    if digest(fasta) != registry["uncompressed_sha256"]:
        raise ValueError("Curated reference sequence archive changed")
    # Call the authors' actual target aggregation and clipping, using only
    # historical full-time measurements as the published training set.
    spec = importlib.util.spec_from_file_location("published_ptp_preprocess", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reader = module.PrepareTarget(str(csv))
    targets = reader.data_normalize(reader.summarize_peptide())
    reference = {}
    with fasta.open() as stream:
        for header, sequence in SimpleFastaParser(stream):
            gene = re.search(r"\bGN=(\S+)", header)
            if gene:
                reference[header.split("|")[1]] = (gene[1].upper(), sequence)
    arrays = select_history(targets, reference)
    out = directory / "peptide_reference.npz"
    save_npz(out, arrays)
    save_json(
        out.with_suffix(".json"),
        {
            "upstream_commit": UPSTREAM,
            "upstream_preprocessing_sha256": digest(source),
            "historical_csv_sha256": digest(csv),
            "reviewed_fasta_sha256": digest(fasta),
            "published_complete_peptide_protein_rows": len(targets),
            "mapped_distinct_backbones": len(arrays["sequence"]),
            "mapped_distinct_genes": len(set(arrays["gene"])),
            "training_targets_sha256": digest(out),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("fasta", type=Path)
    args = cli.parse_args()
    prepare(args.root, args.fasta)
