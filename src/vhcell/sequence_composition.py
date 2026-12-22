"""Bounded sequence composition facts with explicit gene/isoform uncertainty."""

from __future__ import annotations

from collections import Counter
import hashlib
import io
import math
import re
import time


class DigestingReader(io.RawIOBase):
    """Hash a forward-only stream while enforcing its exact archive byte budget."""

    def __init__(self, source, expected_bytes: int, timeout_seconds: float):
        super().__init__()
        if expected_bytes <= 0 or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("A positive byte budget and deadline are required.")
        self.source = source
        self.expected_bytes = expected_bytes
        self.deadline = time.monotonic() + timeout_seconds
        self.bytes_read = 0
        self.md5 = hashlib.md5()
        self.sha256 = hashlib.sha256()

    def readable(self):
        return True

    def readinto(self, buffer):
        if time.monotonic() > self.deadline:
            raise TimeoutError("Sequence archive streaming deadline exceeded.")
        size = min(len(buffer), 65536, self.expected_bytes - self.bytes_read + 1)
        content = self.source.read(size)
        if not content:
            return 0
        self.bytes_read += len(content)
        if self.bytes_read > self.expected_bytes:
            raise ValueError("Sequence archive exceeds its exact byte budget.")
        self.md5.update(content)
        self.sha256.update(content)
        buffer[:len(content)] = content
        return len(content)


def ensembl_gene_ids(text: str) -> list[dict]:
    """Preserve full versioned IDs and expose the explicit stable-gene core."""
    identities = []
    for full in dict.fromkeys(re.findall(r"\bENSG\d{11}(?:\.\d+)?\b", text)):
        parts = full.split(".")
        identities.append({"full": full, "stable_core": parts[0],
                           "version": parts[1] if len(parts) == 2 else None})
    return identities


def sequence_summary(sequence: str, kind: str) -> dict:
    """Count archived symbols; never infer CDS, back-translate, or assign costs."""
    if kind not in {"rna", "protein"}:
        raise ValueError("Sequence kind must be rna or protein.")
    record = {"kind": kind, "raw_field_length": len(sequence),
              "sha256_raw_field": hashlib.sha256(sequence.encode()).hexdigest(),
              "codon_composition": None,
              "codon_composition_reason": "No CDS sequence or CDS coordinates supplied; whole mRNA and protein do not establish codons."}
    if sequence == "" or sequence in {"nan", "NaN", "None", "null"}:
        return {**record, "status": "missing_empty_field" if sequence == "" else "unresolved_literal_missing_token",
                "length": None, "sha256_normalized": None, "character_counts": None}
    compact = "".join(sequence.split())
    if not compact:
        return {**record, "status": "missing_whitespace_only_field", "length": None,
                "sha256_normalized": None, "character_counts": None}
    normalized = compact.upper()
    counts = dict(sorted(Counter(normalized).items()))
    record.update({"status": "archive_sequence_counted", "length": len(normalized),
                   "sha256_normalized": hashlib.sha256(normalized.encode()).hexdigest(),
                   "whitespace_characters_removed": len(sequence) - len(compact),
                   "case_normalized": compact != normalized, "character_counts": counts})
    if kind == "rna":
        record.update({"canonical_base_counts": {base: counts.get(base, 0) for base in "ACGUT"},
                       "ambiguous_character_counts": {base: count for base, count in counts.items() if base not in "ACGUT"},
                       "terminal_A_run_length": len(normalized) - len(normalized.rstrip("A")),
                       "polyA_addition_inferred": False})
    else:
        standard = set("ACDEFGHIKLMNPQRSTVWY")
        record.update({"standard_amino_acid_counts": {aa: counts.get(aa, 0) for aa in sorted(standard)},
                       "unknown_or_nonstandard_amino_acid_counts": {aa: count for aa, count in counts.items() if aa not in standard and aa != "*"},
                       "stop_character_count": counts.get("*", 0),
                       "letter_count_excluding_stop_characters": sum(value for key, value in counts.items() if key.isalpha()),
                       "mature_protein_processing_inferred": False})
    return record


def mapping_summary(gene: dict, selected_rows: list[dict]) -> dict:
    """Report every candidate; stable-gene identity cannot select an isoform."""
    source_ids = gene["ensembl_gene_ids"]
    cores = {entry["stable_core"] for entry in source_ids}
    exact = [row for row in selected_rows if cores.intersection(entry["stable_core"] for entry in row["ensembl_gene_ids"])]
    symbol_only = [row for row in selected_rows if gene["gene"] in row["gene_symbols"] and row not in exact]
    conflicts = [row["source_record_index"] for row in exact if gene["gene"] not in row["gene_symbols"]]
    if gene["gene"] == "CDH1":
        status = "quarantined_CDH1_FZR1_identity_conflict"
    elif conflicts:
        status = "exact_id_symbol_conflict_requires_review"
    elif exact:
        status = "gene_stable_id_candidates_isoform_unresolved"
    elif symbol_only:
        status = "no_exact_id_match_symbol_candidates_only"
    else:
        status = "not_found_in_recon2_2_subset"
    versioned_source = {entry["full"] for entry in source_ids if entry["version"] is not None}
    versions_match = bool(exact) and all(any(entry["full"] in versioned_source for entry in row["ensembl_gene_ids"]
                                          if entry["stable_core"] in cores) for row in exact)
    return {"gene": gene["gene"], "status": status,
            "exact_gene_stable_id_candidates": [row["source_record_index"] for row in exact],
            "symbol_only_candidates": [row["source_record_index"] for row in symbol_only],
            "exact_id_symbol_conflicts": conflicts,
            "annotation_version_match_established": versions_match,
            "isoform_match_established": False,
            "isoform_limitation": "SPARCED source gene annotations do not identify the archived ENST/ENSP isoform or its cell-context expression."}
