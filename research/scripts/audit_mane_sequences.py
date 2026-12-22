#!/usr/bin/env python3
"""Acquire bounded official MANE reference facts with explicitly local receipts."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path
import platform
import re
import resource
import shutil
import sys
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vhcell.sequence_composition import DigestingReader, ensembl_gene_ids, sequence_summary
from vhcell.signaling import PINNED_ASSETS, SPARCED_COMMIT

RELEASE = "1.5"
BASE = "https://ftp.ncbi.nlm.nih.gov/refseq/MANE/MANE_human/release_1.5/"
PREFIX = "MANE.GRCh38.v1.5."
FILES = {
    "summary.txt.gz": {"bytes": 1115288, "role": "summary"},
    "refseq_rna.fna.gz": {"bytes": 22401437, "provider": "RefSeq", "kind": "rna", "summary_column": "RefSeq_nuc"},
    "refseq_protein.faa.gz": {"bytes": 7180983, "provider": "RefSeq", "kind": "protein", "summary_column": "RefSeq_prot"},
    "ensembl_rna.fna.gz": {"bytes": 23100298, "provider": "Ensembl", "kind": "rna", "summary_column": "Ensembl_nuc"},
    "ensembl_protein.faa.gz": {"bytes": 7966056, "provider": "Ensembl", "kind": "protein", "summary_column": "Ensembl_prot"},
}


def check_receipt(observed: dict, expected: dict | None) -> bool:
    """Compare to our own previous receipt, never call it publisher verification."""
    if expected is None:
        return False
    if any(observed[key] != expected[key] for key in ["url", "bytes", "md5", "sha256"]):
        raise ValueError("Fresh stream differs from the pinned local acquisition receipt.")
    return True


def select_summary(text, needed_cores: set[str]) -> tuple[list[dict], int]:
    reader = csv.DictReader(text, delimiter="\t")
    required = {"Ensembl_Gene", "symbol", "RefSeq_nuc", "RefSeq_prot", "Ensembl_nuc", "Ensembl_prot", "MANE_status"}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError("Unrecognized official MANE summary schema.")
    rows, count = [], 0
    for index, row in enumerate(reader):
        count += 1
        identities = ensembl_gene_ids(row["Ensembl_Gene"])
        if needed_cores.intersection(identity["stable_core"] for identity in identities):
            rows.append({**row, "summary_record_index": index, "ensembl_gene_ids": identities})
    return rows, count


def fasta_accession(header: str, provider: str, kind: str) -> str:
    token = header.split()[0]
    pattern = (r"(?:^|\|)((?:NM|NR)_\d+\.\d+)(?:\||$)" if kind == "rna" else
               r"(?:^|\|)((?:NP|XP)_\d+\.\d+)(?:\||$)") if provider == "RefSeq" else (
               r"^(ENST\d{11}\.\d+)$" if kind == "rna" else r"^(ENSP\d{11}\.\d+)$")
    match = re.search(pattern, token)
    if match is None:
        raise ValueError(f"Unrecognized versioned {provider} {kind} FASTA accession: {token}")
    return match.group(1)


def select_fasta(text, wanted: set[str], provider: str, kind: str) -> tuple[list[dict], int]:
    """Accumulate only needed complete records while reading the entire stream."""
    records, count, accession, header, pieces = [], 0, None, None, []
    def finish():
        if accession in wanted:
            symbols = "".join(pieces)
            composition = sequence_summary(symbols, kind)
            record = {"accession": accession, "provider": provider, "kind": kind,
                      "header": header, "composition": composition}
            if kind == "rna":
                record["rna_U_comparison_sha256"] = hashlib.sha256(symbols.upper().replace("T", "U").encode()).hexdigest()
            records.append(record)
    for line in text:
        if line.startswith(">"):
            finish()
            header = line[1:].strip()
            accession = fasta_accession(header, provider, kind)
            pieces = []
            count += 1
        elif line.strip():
            if accession is None:
                raise ValueError("FASTA sequence precedes its accession header.")
            if accession in wanted:
                pieces.append("".join(line.split()))
    finish()
    return records, count


def map_gene(gene: dict, rows: list[dict]) -> dict:
    cores = {identity["stable_core"] for identity in gene["ensembl_gene_ids"]}
    candidates = [row for row in rows if cores.intersection(identity["stable_core"] for identity in row["ensembl_gene_ids"])]
    if gene["gene"] == "CDH1":
        status = "quarantined_CDH1_FZR1_identity_conflict"
    elif gene["gene"] == "EGFRvIII":
        status = "variant_not_resolved_by_reference_MANE"
    elif any(row["symbol"] != gene["gene"] for row in candidates):
        status = "exact_id_symbol_conflict_requires_review"
    elif candidates:
        status = "MANE_reference_candidates_SPARCED_isoform_unresolved"
    else:
        status = "not_found_in_mane_v1_5"
    return {**gene, "status": status, "summary_candidates": [row["summary_record_index"] for row in candidates],
            "isoform_match_to_SPARCED_established": False,
            "annotation_version_match_to_SPARCED_established": False}


def load_source_genes(cache: Path):
    texts, receipts = {}, []
    for relative in ["input_files/Species.txt", "input_files/OmicsData.txt"]:
        content = (cache / relative).read_bytes()
        size, blob = PINNED_ASSETS[relative]
        actual = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
        if len(content) != size or actual != blob:
            raise ValueError("Pinned SPARCED source identity mismatch.")
        texts[relative] = content.decode()
        receipts.append({"source_path": relative, "bytes": len(content), "git_blob_sha1": actual,
                         "sha256": hashlib.sha256(content).hexdigest()})
    species = {row[0]: row for row in csv.reader(texts["input_files/Species.txt"].splitlines(), delimiter="\t") if row}
    genes = [{"gene": row["gene"], "source_mrna_id": "m_" + row["gene"],
              "ensembl_gene_ids": ensembl_gene_ids("\t".join(species["m_" + row["gene"]][3:]))}
             for row in csv.DictReader(texts["input_files/OmicsData.txt"].splitlines(), delimiter="\t")]
    if len(genes) != 141:
        raise ValueError("Expected 141 pinned SPARCED source gene entries.")
    return genes, receipts


def stream_file(suffix: str, callback, expected: dict | None, deadline: float):
    url, size = BASE + PREFIX + suffix, FILES[suffix]["bytes"]
    request = urllib.request.Request(url, headers={"Accept-Encoding": "identity", "Cache-Control": "no-cache"})
    with urllib.request.urlopen(request, timeout=30) as response:
        if int(response.headers.get("Content-Length", size)) != size:
            raise ValueError("Official file size changed; review source revision before acquisition.")
        digesting = DigestingReader(response, size, deadline - time.monotonic())
        with io.TextIOWrapper(gzip.GzipFile(fileobj=io.BufferedReader(digesting, buffer_size=65536)), encoding="utf-8", newline="") as text:
            provisional = callback(text)
        receipt = {"url": url, "bytes": digesting.bytes_read, "md5": digesting.md5.hexdigest(),
                   "sha256": digesting.sha256.hexdigest(), "last_modified": response.headers.get("Last-Modified"),
                   "publisher_checksum_available": False, "hash_origin": "Our fresh full compressed-byte HTTPS acquisition receipt"}
    if receipt["bytes"] != size:
        raise ValueError("Compressed stream did not reach its complete declared byte count.")
    receipt["matches_prior_local_receipt"] = check_receipt(receipt, expected)
    receipt["parsed_outputs_accepted_after_receipt_sealed"] = True
    return provisional, receipt


def paired_comparison(row: dict, sequence_records: dict, kind: str) -> dict:
    suffix = "rna.fna.gz" if kind == "rna" else "protein.faa.gz"
    columns = ["RefSeq_nuc", "Ensembl_nuc"] if kind == "rna" else ["RefSeq_prot", "Ensembl_prot"]
    matched = [[record for record in sequence_records[provider + "_" + suffix] if record["accession"] == row[column]]
               for provider, column in zip(["refseq", "ensembl"], columns)]
    if any(len(records) != 1 for records in matched):
        return {"kind": kind, "status": "missing_or_multiple_exact_accessions", "record_counts": [len(records) for records in matched]}
    field = "rna_U_comparison_sha256" if kind == "rna" else None
    hashes = [records[0][field] if field else records[0]["composition"]["sha256_normalized"] for records in matched]
    return {"kind": kind, "status": "identical_reference_pair" if hashes[0] == hashes[1] else "reference_pair_discrepancy",
            "accessions": [row[column] for column in columns], "sequence_sha256_compared": hashes,
            "comparison_normalization": "T→U for nucleotide alphabet comparison only" if kind == "rna" else "Uppercase amino-acid symbols"}


def compare_psim(psim: dict, summary_rows: list[dict], sequence_records: dict) -> list[dict]:
    comparisons = []
    for archived in psim["selected_archive_rows"]:
        cores = {identity["stable_core"] for identity in archived["ensembl_gene_ids"]}
        for mane in summary_rows:
            if not cores.intersection(identity["stable_core"] for identity in mane["ensembl_gene_ids"]):
                continue
            entry = {"PSIM_record_index": archived["source_record_index"], "MANE_summary_record_index": mane["summary_record_index"],
                     "gene_symbols": archived["gene_symbols"], "MANE_status": mane["MANE_status"],
                     "PSIM_Ensembl_nuc": archived["identifiers_and_source_metadata"]["ENST_ID"],
                     "MANE_Ensembl_nuc": mane["Ensembl_nuc"], "PSIM_Ensembl_prot": archived["identifiers_and_source_metadata"]["ENSP_ID"],
                     "MANE_Ensembl_prot": mane["Ensembl_prot"], "sequence_comparison": {}}
            for kind, psim_field, suffix, accession_field in [
                ("rna", "MRNA_SEQ", "refseq_rna.fna.gz", "RefSeq_nuc"),
                ("protein", "PROTEIN_SEQ", "refseq_protein.faa.gz", "RefSeq_prot")]:
                exact = [record for record in sequence_records[suffix] if record["accession"] == mane[accession_field]]
                original = archived["sequences"][psim_field]
                if len(exact) != 1 or original["sha256_normalized"] is None:
                    entry["sequence_comparison"][kind] = {"status": "not_comparable_missing_or_multiple_records"}
                    continue
                if kind == "rna" and original["canonical_base_counts"].get("T", 0) != 0:
                    entry["sequence_comparison"][kind] = {"status": "PSIM_mixed_alphabet_requires_raw_sequence_not_retained"}
                    continue
                current_hash = exact[0]["rna_U_comparison_sha256"] if kind == "rna" else exact[0]["composition"]["sha256_normalized"]
                entry["sequence_comparison"][kind] = {"status": "identical_sequence" if original["sha256_normalized"] == current_hash else "different_reference_sequence",
                    "PSIM_length": original["length"], "MANE_length": exact[0]["composition"]["length"],
                    "PSIM_sequence_sha256": original["sha256_normalized"], "MANE_sequence_sha256_compared": current_hash}
            comparisons.append(entry)
    return comparisons


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/sparced"))
    parser.add_argument("--psim", type=Path, default=Path("results/expression_sequence_audit.json"))
    parser.add_argument("--output", type=Path, default=Path("results/mane_sequence_audit.json"))
    parser.add_argument("--receipts", type=Path, default=Path("results/mane_source_receipts.json"))
    parser.add_argument("--fresh-authoritative-acquisition", action="store_true")
    args = parser.parse_args()
    started, deadline = time.monotonic(), time.monotonic() + 600
    project = Path(__file__).resolve().parents[1]
    project_bytes = sum(path.stat().st_size for path in project.rglob("*") if path.is_file())
    free_disk = shutil.disk_usage(project).free
    planned_bytes = sum(item["bytes"] for item in FILES.values())
    if project_bytes > 1024 ** 3 or free_disk < 1024 ** 3 or planned_bytes + 1115288 > 128 * 1024 ** 2:
        raise RuntimeError("Project/free-disk/network acquisition guard failed.")
    if args.fresh_authoritative_acquisition:
        if args.receipts.exists():
            raise ValueError("Fresh acquisition must not overwrite a previous sealed receipt file.")
        expected = {}
    else:
        expected = json.loads(args.receipts.read_text())["files"]
        if set(expected) != set(FILES):
            raise ValueError("Complete pinned local receipts required; use explicit fresh acquisition for the initial run.")
    metadata = {}
    for name, url in {"README": "https://ftp.ncbi.nlm.nih.gov/refseq/MANE/README.txt",
                      "versions": BASE + "README_versions.txt", "release_listing": BASE}.items():
        with urllib.request.urlopen(url, timeout=30) as response:
            content = response.read(256 * 1024 + 1)
        if len(content) > 256 * 1024:
            raise ValueError("Official metadata exceeds its bounded read budget.")
        metadata[name] = {"url": url, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest(), "text": content.decode()}
    if "MANE Version\t1.5" not in metadata["versions"]["text"] or "Ensembl Release\t116" not in metadata["versions"]["text"]:
        raise ValueError("Official release metadata changed; no automatic source upgrade.")
    genes, source_receipts = load_source_genes(args.cache)
    cores = {identity["stable_core"] for gene in genes for identity in gene["ensembl_gene_ids"]}
    receipts = {}
    (rows, all_rows), receipts["summary.txt.gz"] = stream_file("summary.txt.gz", lambda text: select_summary(text, cores), expected.get("summary.txt.gz"), deadline)
    if not rows:
        raise ValueError("No stable-ENSG summary candidates found; check schema before acquiring FASTAs.")
    sequence_records, fasta_totals = {}, {}
    for suffix, specification in FILES.items():
        if suffix == "summary.txt.gz":
            continue
        wanted = {row[specification["summary_column"]] for row in rows if row[specification["summary_column"]] not in {"", "-"}}
        print(f"Streaming {suffix}, {len(wanted)} needed versioned accessions; no full FASTA retained", flush=True)
        (sequence_records[suffix], fasta_totals[suffix]), receipts[suffix] = stream_file(suffix,
            lambda text, wanted=wanted, specification=specification: select_fasta(text, wanted, specification["provider"], specification["kind"]),
            expected.get(suffix), deadline)
    paired = [{"summary_record_index": row["summary_record_index"], "symbol": row["symbol"],
               "MANE_status": row["MANE_status"], "rna": paired_comparison(row, sequence_records, "rna"),
               "protein": paired_comparison(row, sequence_records, "protein")} for row in rows]
    mappings = [map_gene(gene, rows) for gene in genes]
    psim_bytes = args.psim.read_bytes()
    psim = json.loads(psim_bytes)
    if psim["stream_integrity"]["md5"] != "2e78fce18ae4b840a5fbda95e4e7fac6":
        raise ValueError("Comparison requires the preserved PSIM source namespace.")
    comparisons = compare_psim(psim, rows, sequence_records)
    elapsed = time.monotonic() - started
    if elapsed > 600:
        raise TimeoutError("MANE acquisition/extraction exceeded 600 seconds.")
    receipt_document = {"release": RELEASE, "publisher_checksum_available": False,
        "receipt_origin": "Our own complete compressed-byte fresh HTTPS acquisition; not publisher checksum verification.", "files": receipts}
    report = {"schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(), "source_namespace": "official_MANE_v1_5_reference_candidates",
        "release": RELEASE, "source_metadata": metadata, "compressed_source_receipts": receipts,
        "publisher_checksum_available": False,
        "integrity_scope": "First run seals our authoritative HTTPS acquisition receipts. Subsequent runs require exact size/MD5/SHA256/URL matches to those local receipts; these are not publisher-verified hashes.",
        "data_policy": {"url": "https://www.ncbi.nlm.nih.gov/home/about/policies/", "dataset_specific_SPDX_license_found": None,
            "summary": "NCBI places no additional restrictions on molecular data use/distribution, but retains its notice that submitters may assert rights; no blanket CC0 license inferred."},
        "citation": "Morales et al., Nature 2022, DOI 10.1038/s41586-022-04558-8; NCBI/EMBL-EBI MANE v1.5.",
        "SPARCED_commit": SPARCED_COMMIT, "SPARCED_source_receipts": source_receipts,
        "matching_policy": "Only exact source Ensembl stable-gene cores select summary rows. Every MANE Select/Plus Clinical candidate and versioned accession retained; no SPARCED isoform inferred.",
        "gene_entries": mappings, "selected_summary_rows": rows, "selected_fasta_records": sequence_records,
        "paired_RefSeq_Ensembl_comparisons": paired,
        "PSIM_comparison": {"source_report_sha256": hashlib.sha256(psim_bytes).hexdigest(), "original_PSIM_ledger_modified": False, "comparisons": comparisons},
        "summary": {"SPARCED_entries": len(genes), "mapping_status_counts": dict(Counter(row["status"] for row in mappings)),
            "MANE_summary_records_streamed": all_rows, "selected_summary_rows": len(rows), "selected_MANE_status_counts": dict(Counter(row["MANE_status"] for row in rows)),
            "FASTA_total_records_streamed": fasta_totals, "selected_FASTA_record_counts": {key: len(value) for key, value in sequence_records.items()},
            "pair_comparison_status_counts": dict(Counter(item[kind]["status"] for item in paired for kind in ["rna", "protein"])),
            "isoform_matches_to_SPARCED_established": 0, "PSIM_comparison_records": len(comparisons)},
        "scientific_limits": {"pre_mRNA_sequence_supplied": False, "CDS_inferred": False, "codon_composition_inferred": False,
            "physical_flux_or_ATP_cost_assigned": False, "RNA_protein_quantity_normalization_resolved": False,
            "full_FASTAs_or_sequences_retained": False, "cell_context_isoform_expression_established": False},
        "runtime_seconds": elapsed, "peak_rss_platform_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "resources": {"project_bytes_before": project_bytes, "free_disk_bytes_before": free_disk,
            "compressed_input_bytes_this_run": planned_bytes, "earlier_summary_preflight_bytes": 1115288,
            "compressed_total_including_preflight": planned_bytes + 1115288, "input_network_cap_bytes": 128 * 1024 ** 2},
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "new_dependencies": []},
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "passed_complete_source_acquisition_and_fact_extraction": True}
    payload, receipt_payload = [json.dumps(item, indent=2, allow_nan=False) + "\n" for item in [report, receipt_document]]
    if len(payload.encode()) + len(receipt_payload.encode()) > 10 * 1024 ** 2:
        raise RuntimeError("Retained MANE fact/receipt output exceeds 10 MiB.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.fresh_authoritative_acquisition:
        args.receipts.parent.mkdir(parents=True, exist_ok=True)
        args.receipts.write_text(receipt_payload)
    args.output.write_text(payload)
    print(json.dumps({"output": str(args.output), "retained_bytes": len(payload.encode()) + len(receipt_payload.encode()),
                      "runtime_seconds": elapsed, **report["summary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
