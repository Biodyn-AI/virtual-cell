"""Export both full Carrera gene matrices with the original sample and reference identities."""
import argparse
import csv
import gzip
import io
import json
from pathlib import Path

from quantify_gupta_full_libraries import checksum
from score_gupta_rna_stock import RUNS, TITLES, aggregate_transcripts


def save_gene_matrix(destination, accessions, matrix):
    if any(len(values) != len(accessions) for values in matrix.values()):
        raise ValueError("Gene matrix has missing sample columns")
    partial = destination.with_suffix(".gz.partial")
    # repr of a float round-trips to the double produced by the registered aggregator.
    # Setting mtime and filename makes the same inputs yield the same gzip identity.
    with partial.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed:
        with io.TextIOWrapper(compressed, newline="") as text:
            writer = csv.writer(text, delimiter="\t", lineterminator="\n")
            writer.writerow(["ensembl_gene_id", *accessions])
            for gene in sorted(matrix):
                writer.writerow([gene, *matrix[gene]])
    partial.replace(destination)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    args = cli.parse_args()
    work = args.work.resolve()
    counts, abundance, records = aggregate_transcripts(work, work / "quant")
    exported = {}
    for name, matrix in [("estimated_fragment_counts", counts), ("transcript_summed_TPM", abundance)]:
        filename = name + ".tsv.gz"
        save_gene_matrix(work / filename, RUNS, matrix)
        exported[filename] = checksum(work / filename)
    metadata = dict(study="E-MTAB-9881", genes=len(counts), accessions=RUNS, titles=TITLES,
                    table_sha256=exported, index_metadata_sha256=checksum(work / "index.json"),
                    library_abundance_sha256={run: records[run]["abundance_sha256"] for run in RUNS})
    (work / "gene-matrix-manifest.json").write_text(json.dumps(metadata, sort_keys=True, indent=2) + "\n")
    print(metadata, flush=True)


if __name__ == "__main__":
    main()
