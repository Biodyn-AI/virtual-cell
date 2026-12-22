"""Sequence facts must not invent CDS, isoforms, costs, or gene corrections."""

import hashlib
import io

import pytest

from vhcell.sequence_composition import DigestingReader, ensembl_gene_ids, sequence_summary, mapping_summary


def test_rna_composition_retains_u_and_t_separately_and_never_infers_codons():
    summary = sequence_summary(" acGU\nTTN ", "rna")
    assert summary["length"] == 7
    assert summary["character_counts"] == {"A": 1, "C": 1, "G": 1, "N": 1, "T": 2, "U": 1}
    assert summary["ambiguous_character_counts"] == {"N": 1}
    assert summary["codon_composition"] is None
    assert summary["sha256_normalized"] == hashlib.sha256(b"ACGUTTN").hexdigest()


def test_protein_unknowns_and_stops_are_not_assigned_to_specific_amino_acids():
    summary = sequence_summary("MXXU*", "protein")
    assert summary["length"] == 5
    assert summary["character_counts"] == {"*": 1, "M": 1, "U": 1, "X": 2}
    assert summary["stop_character_count"] == 1
    assert summary["unknown_or_nonstandard_amino_acid_counts"] == {"U": 1, "X": 2}


def test_missing_and_literal_nan_are_not_fabricated_as_zero_length_valid_sequences():
    assert sequence_summary("", "rna")["status"] == "missing_empty_field"
    assert sequence_summary("nan", "protein")["status"] == "unresolved_literal_missing_token"
    assert sequence_summary("NAN", "protein")["length"] == 3
    assert sequence_summary(" \n", "rna")["length"] is None


def test_versioned_ensembl_identity_is_preserved_without_isoform_inference():
    assert ensembl_gene_ids("ENSG00000141510.19; ENSG00000141510") == [
        {"full": "ENSG00000141510.19", "stable_core": "ENSG00000141510", "version": "19"},
        {"full": "ENSG00000141510", "stable_core": "ENSG00000141510", "version": None}]
    gene = {"gene": "TP53", "ensembl_gene_ids": ensembl_gene_ids("ENSG00000141510")}
    rows = [{"source_record_index": 2, "gene_symbols": ["TP53"], "ensembl_gene_ids": ensembl_gene_ids("ENSG00000141510.19")},
            {"source_record_index": 7, "gene_symbols": ["TP53"], "ensembl_gene_ids": ensembl_gene_ids("ENSG00000141510.20")}]
    summary = mapping_summary(gene, rows)
    assert summary["exact_gene_stable_id_candidates"] == [2, 7]
    assert not summary["isoform_match_established"]
    assert not summary["annotation_version_match_established"]


def test_known_cdh1_fzr1_conflict_stays_quarantined_despite_exact_e_cadherin_match():
    gene = {"gene": "CDH1", "ensembl_gene_ids": ensembl_gene_ids("ENSG00000039068")}
    rows = [{"source_record_index": 1, "gene_symbols": ["CDH1"], "ensembl_gene_ids": ensembl_gene_ids("ENSG00000039068.15")}]
    assert mapping_summary(gene, rows)["status"] == "quarantined_CDH1_FZR1_identity_conflict"


def test_symbol_hits_never_replace_a_conflicting_exact_source_identifier():
    gene = {"gene": "CDK6", "ensembl_gene_ids": ensembl_gene_ids("ENSG00000124762")}
    rows = [{"source_record_index": 3, "gene_symbols": ["CDKN1A"], "ensembl_gene_ids": ensembl_gene_ids("ENSG00000124762.4")},
            {"source_record_index": 4, "gene_symbols": ["CDK6"], "ensembl_gene_ids": ensembl_gene_ids("ENSG00000105810.10")}]
    summary = mapping_summary(gene, rows)
    assert summary["status"] == "exact_id_symbol_conflict_requires_review"
    assert summary["exact_gene_stable_id_candidates"] == [3]
    assert summary["symbol_only_candidates"] == [4]


def test_entire_stream_is_hashed_without_a_full_download_buffer():
    source = b"a,b\n1,2\n"
    digesting = DigestingReader(io.BytesIO(source), len(source), 10)
    with io.BufferedReader(digesting) as stream:
        assert stream.read() == source
    assert digesting.bytes_read == len(source)
    assert digesting.md5.hexdigest() == hashlib.md5(source).hexdigest()


def test_stream_byte_budget_rejects_extra_content():
    digesting = DigestingReader(io.BytesIO(b"123456"), 5, 10)
    with pytest.raises(ValueError, match="byte budget"):
        io.BufferedReader(digesting).read()
