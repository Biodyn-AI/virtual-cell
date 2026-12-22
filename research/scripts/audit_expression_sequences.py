#!/usr/bin/env python3
"""Stream archived humanME sequence facts for SPARCED source gene entries."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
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
from vhcell.sequence_composition import DigestingReader, ensembl_gene_ids, mapping_summary, sequence_summary
from vhcell.signaling import PINNED_ASSETS, SPARCED_COMMIT

RECORD_ID = 20453308
FILE_BYTES = 116672837
FILE_MD5 = "2e78fce18ae4b840a5fbda95e4e7fac6"
CSV_URL = "https://zenodo.org/records/20453308/files/recon2_2_only_psim.csv?download=1"
SEQUENCE_FIELDS = {"PREMRNA_SEQ": "rna", "MRNA_SEQ": "rna", "PROTEIN_SEQ": "protein"}
EXPECTED_FIELDS = ["", "HGNC_ID", "PREMRNA_SEQ", "MRNA_SEQ", "PROTEIN_SEQ", "POLYA_LENGTH", "N_EXONS",
    "TMD", "SP", "DSB", "GPI", "OG", "NG", "ALPHA_M", "ALPHA_P", "PTR", "LOCATION", "Machinery", "Source",
    "Status", "GENE_SYMBOL", "GeneID", "ENSG_ID", "ENST_ID", "ENSP_ID", "REFT_ID", "REFP_ID", "UNIPROT_ID"]
# An explicit quarantined alternative already established in ANNOTATION_ISSUES;
# retaining its reference facts does not relabel or resolve the CDH1 entry.
QUARANTINED_ALTERNATIVE_ENSG = "ENSG00000105325"


def read_source_table(cache: Path, relative: str) -> tuple[str, dict]:
    path = cache / relative
    content = path.read_bytes()
    expected_size, expected_blob = PINNED_ASSETS[relative]
    blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
    if len(content) != expected_size or blob != expected_blob:
        raise ValueError(f"Pinned SPARCED input identity mismatch: {relative}")
    return content.decode(), {"source_path": relative, "path": str(path.resolve()), "bytes": len(content),
        "git_blob_sha1": blob, "sha256": hashlib.sha256(content).hexdigest()}


def source_genes(omics_text: str, species_text: str) -> tuple[list[dict], dict]:
    species = {row[0]: row for row in csv.reader(species_text.splitlines(), delimiter="\t") if row}
    genes, identities = [], defaultdict(list)
    for row in csv.DictReader(omics_text.splitlines(), delimiter="\t"):
        mrna = "m_" + row["gene"]
        annotation = species.get(mrna, [])
        identifiers = ensembl_gene_ids("\t".join(annotation[3:]))
        genes.append({"gene": row["gene"], "source_mrna_id": mrna,
                      "ensembl_gene_ids": identifiers, "source_annotation_fields": annotation[3:],
                      "source_annotation_scope": "Pinned Species.txt input mRNA row; identifiers do not survive into final XML."})
        for identifier in identifiers:
            identities[identifier["stable_core"]].append(row["gene"])
    return genes, {key: value for key, value in identities.items() if len(set(value)) > 1}


def archive_metadata() -> dict:
    url = f"https://zenodo.org/api/records/{RECORD_ID}"
    with urllib.request.urlopen(url, timeout=30) as response:
        content = response.read(1024 * 1024 + 1)
    if len(content) > 1024 * 1024:
        raise ValueError("Archive metadata exceeds its 1 MiB read budget.")
    record = json.loads(content)
    files = [item for item in record["files"] if item["key"] == "recon2_2_only_psim.csv"]
    if record["id"] != RECORD_ID or len(files) != 1 or files[0]["size"] != FILE_BYTES or files[0]["checksum"] != "md5:" + FILE_MD5:
        raise ValueError("Zenodo archive metadata does not match the pinned input identity.")
    metadata = record["metadata"]
    if metadata.get("license", {}).get("id") != "cc-by-4.0" or metadata.get("access_right") != "open":
        raise ValueError("Pinned archive license/access metadata changed; review before reuse.")
    return {"record_id": RECORD_ID, "doi": metadata["doi"], "title": metadata["title"],
            "publication_date": metadata.get("publication_date"), "license": metadata["license"],
            "creators": metadata.get("creators", []),
            "license_url": "https://creativecommons.org/licenses/by/4.0/", "access_right": metadata["access_right"],
            "description": metadata.get("description"), "file": files[0], "metadata_url": url,
            "metadata_response_bytes": len(content), "metadata_response_sha256": hashlib.sha256(content).hexdigest(),
            "attribution": "Hratch Baghdassarian, Human ME-Model Input Data, Zenodo DOI 10.5281/zenodo.20453308, CC-BY-4.0; per-row source/transcript/protein identifiers retained."}


def stream_selected_rows(genes: list[dict], remaining_seconds: float) -> tuple[list[dict], dict]:
    cores = {identity["stable_core"] for gene in genes for identity in gene["ensembl_gene_ids"]}
    symbols = {gene["gene"] for gene in genes}
    selected = []
    rows_seen = 0
    csv.field_size_limit(32 * 1024 ** 2)
    request = urllib.request.Request(CSV_URL, headers={"Accept-Encoding": "identity"})
    with urllib.request.urlopen(request, timeout=30) as response:
        length = response.headers.get("Content-Length")
        if length is not None and int(length) != FILE_BYTES:
            raise ValueError("Archive HTTP Content-Length differs from its pinned byte count.")
        digesting = DigestingReader(response, FILE_BYTES, remaining_seconds)
        with io.TextIOWrapper(io.BufferedReader(digesting, buffer_size=65536), encoding="utf-8-sig", newline="") as text:
            reader = csv.DictReader(text)
            if reader.fieldnames != EXPECTED_FIELDS:
                raise ValueError("Archive CSV header differs; no CDS or new field semantics are inferred.")
            for index, row in enumerate(reader):
                rows_seen += 1
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"Malformed CSV record {index}.")
                identifiers = ensembl_gene_ids(row["ENSG_ID"])
                row_cores = {item["stable_core"] for item in identifiers}
                gene_symbols = [part for part in re.split(r"[;,|\s]+", row["GENE_SYMBOL"].strip()) if part]
                reasons = []
                if cores.intersection(row_cores):
                    reasons.append("exact_ensembl_gene_stable_core")
                if symbols.intersection(gene_symbols):
                    reasons.append("gene_symbol_candidate_only_without_isoform_inference")
                if QUARANTINED_ALTERNATIVE_ENSG in row_cores:
                    reasons.append("quarantined_FZR1_alternative_reference_not_assigned_to_CDH1")
                if reasons:
                    selected.append({"source_record_index": index, "archive_row_key": row[""],
                        "selection_reasons": reasons, "gene_symbols": gene_symbols, "ensembl_gene_ids": identifiers,
                        "identifiers_and_source_metadata": {key: value for key, value in row.items() if key not in SEQUENCE_FIELDS},
                        "sequences": {field: sequence_summary(row[field], kind) for field, kind in SEQUENCE_FIELDS.items()},
                        "isoform_match_to_SPARCED_established": False,
                        "cell_context_isoform_expression_established": False})
                if rows_seen % 500 == 0:
                    print(f"Streamed {rows_seen} records, {digesting.bytes_read} bytes, selected {len(selected)}", flush=True)
        byte_count, md5, sha256 = digesting.bytes_read, digesting.md5.hexdigest(), digesting.sha256.hexdigest()
    if byte_count != FILE_BYTES or md5 != FILE_MD5:
        raise ValueError(f"Archive integrity failed: {byte_count} bytes, MD5 {md5}")
    return selected, {"url": CSV_URL, "bytes_streamed": byte_count, "md5": md5, "sha256": sha256,
                      "csv_records_seen": rows_seen, "selected_records": len(selected), "full_csv_retained": False,
                      "all_archive_bytes_hashed": True, "header": EXPECTED_FIELDS,
                      "coding_sequence_or_CDS_coordinates_supplied": False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/sparced"))
    parser.add_argument("--output", type=Path, default=Path("results/expression_sequence_audit.json"))
    args = parser.parse_args()
    started = time.monotonic()
    project = Path(__file__).resolve().parents[1]
    project_bytes = sum(path.stat().st_size for path in project.rglob("*") if path.is_file())
    disk_free = shutil.disk_usage(project).free
    if project_bytes > 1024 ** 3 or disk_free < 1024 ** 3:
        raise RuntimeError("Preserve initial project <1 GiB and free root disk >1 GiB before streaming.")
    source_records = []
    source_text = {}
    for relative in ["input_files/OmicsData.txt", "input_files/Species.txt"]:
        source_text[relative], record = read_source_table(args.cache, relative)
        source_records.append(record)
    genes, collisions = source_genes(source_text["input_files/OmicsData.txt"], source_text["input_files/Species.txt"])
    if len(genes) != 141:
        raise ValueError("Pinned SPARCED source should contain 141 gene entries.")
    metadata = archive_metadata()
    print(f"Verified archive metadata and {len(genes)} pinned source genes; streaming without retaining CSV", flush=True)
    selected, stream_record = stream_selected_rows(genes, 300 - (time.monotonic() - started))
    mappings = [{**gene, **mapping_summary(gene, selected)} for gene in genes]
    elapsed = time.monotonic() - started
    if elapsed > 300:
        raise TimeoutError("Complete sequence composition audit exceeded 300 seconds.")
    report = {
        "schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Archived sequence/resource composition facts only. No sequence is assigned to a physical synthesis flux, ATP cost, or cross-module pool.",
        "SPARCED_source_commit": SPARCED_COMMIT, "SPARCED_source_records": source_records,
        "source_identity_basis": "Pinned input-table mRNA Ensembl annotations; final constructed XML lacks these identifiers. No native model or annotation overlay modified.",
        "source_annotation_id_collisions": collisions,
        "archive": metadata, "stream_integrity": stream_record,
        "matching_policy": "Exact Ensembl stable-gene core after explicitly separating version suffix. Source/archive full IDs retained; version and isoform matching remain unresolved. Symbols supply review candidates only.",
        "gene_entries": mappings, "selected_archive_rows": selected,
        "summary": {"SPARCED_gene_entries": len(genes), "mapping_status_counts": dict(Counter(item["status"] for item in mappings)),
                    "gene_entries_with_ensembl_candidates": sum(bool(item["exact_gene_stable_id_candidates"]) for item in mappings),
                    "selected_archive_rows": len(selected),
                    "isoform_matches_established": 0,
                    "selected_sequence_status_counts": dict(Counter(summary["status"] for row in selected for summary in row["sequences"].values()))},
        "known_conflicts": {"CDH1_FZR1": "CDH1 source mapping stays quarantined. Any FZR1 row is retained only as an explicit alternative reference, not a relabeling or isoform choice.",
                            "CYCS_CYC1": "CYCS mRNA input identifiers do not automatically repair cytochrome-c protein state annotations or establish a metabolic link."},
        "sequence_policy": {"full_sequences_redistributed": False, "normalization": "Remove whitespace and uppercase for counts; retain hashes of raw parsed field and normalized symbols. U and T remain distinct.",
            "CDS_inferred": False, "codons_inferred_from_whole_mRNA": False, "back_translation_performed": False,
            "polyA_cost_or_tail_addition_inferred": False, "mature_protein_processing_inferred": False,
            "physical_fluxes_or_ATP_costs_assigned": False,
            "quantity_normalization": "RNA/protein local versus Cytoplasm-reference normalization remains unresolved; composition facts do not resolve rates or amounts."},
        "runtime_seconds": elapsed, "peak_rss_platform_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "new_dependencies": []},
        "resources": {"project_bytes_before": project_bytes, "free_disk_bytes_before": disk_free,
                      "retained_output_cap_bytes": 10 * 1024 ** 2, "full_csv_disk_bytes": 0},
        "reproduction": {"argv": sys.argv, "working_directory": str(Path.cwd())},
        "code_sha256": {"runner": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        "sequence_composition.py": hashlib.sha256((project / "src/vhcell/sequence_composition.py").read_bytes()).hexdigest()},
        "passed_archive_integrity_and_fact_extraction": True,
    }
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if len(payload.encode()) > 10 * 1024 ** 2:
        raise RuntimeError("Compact sequence ledger exceeds its 10 MiB retained-output cap.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload)
    print(json.dumps({"output": str(args.output), "bytes": len(payload.encode()),
                      "runtime_seconds": elapsed, **report["summary"], "archive_integrity_passed": True}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
