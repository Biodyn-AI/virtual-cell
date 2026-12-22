"""MANE reference candidates have their own source, accession and integrity rules."""

import hashlib
import importlib.util
import io
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("mane_audit", Path(__file__).parents[1] / "scripts/audit_mane_sequences.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_summary_keeps_select_and_plus_clinical_as_separate_versioned_candidates():
    source = "#NCBI_GeneID\tEnsembl_Gene\tsymbol\tRefSeq_nuc\tRefSeq_prot\tEnsembl_nuc\tEnsembl_prot\tMANE_status\n" \
        "1\tENSG00000141510.19\tTP53\tNM_1.2\tNP_1.3\tENST00000000001.4\tENSP00000000001.5\tMANE Select\n" \
        "1\tENSG00000141510.19\tTP53\tNM_2.1\tNP_2.1\tENST00000000002.1\tENSP00000000002.1\tMANE Plus Clinical\n"
    rows, count = audit.select_summary(io.StringIO(source), {"ENSG00000141510"})
    assert count == 2
    assert [row["MANE_status"] for row in rows] == ["MANE Select", "MANE Plus Clinical"]
    assert rows[0]["RefSeq_nuc"] == "NM_1.2"


def test_fasta_selection_is_accession_version_exact_and_never_uses_symbol_fallback():
    records, count = audit.select_fasta(io.StringIO(
        ">NM_1.2 TP53\nATGC\n>NM_1.3 TP53\nAAAA\n"), {"NM_1.2"}, "RefSeq", "rna")
    assert count == 2
    assert len(records) == 1
    assert records[0]["accession"] == "NM_1.2"
    assert records[0]["composition"]["canonical_base_counts"]["T"] == 1
    assert records[0]["rna_U_comparison_sha256"] == hashlib.sha256(b"AUGC").hexdigest()


def test_duplicate_accessions_are_retained_without_choosing_one_sequence():
    records, count = audit.select_fasta(io.StringIO(
        ">ENSP00000000001.2 first\nMAA\n>ENSP00000000001.2 second\nMGA\n"),
        {"ENSP00000000001.2"}, "Ensembl", "protein")
    assert len(records) == count == 2
    assert records[0]["composition"]["sha256_normalized"] != records[1]["composition"]["sha256_normalized"]


def test_mane_mapping_does_not_reuse_recon2_absence_status_or_resolve_variants():
    gene = {"gene": "TP53", "ensembl_gene_ids": [{"stable_core": "ENSG00000141510"}]}
    assert audit.map_gene(gene, [])["status"] == "not_found_in_mane_v1_5"
    gene["gene"] = "EGFRvIII"
    assert audit.map_gene(gene, [])["status"] == "variant_not_resolved_by_reference_MANE"
    gene["gene"] = "CDH1"
    assert audit.map_gene(gene, [])["status"] == "quarantined_CDH1_FZR1_identity_conflict"


def test_future_receipts_are_checked_without_claiming_publisher_verification():
    observed = {"url": "https://official/release_1.5/a.gz", "bytes": 5, "md5": "a", "sha256": "b"}
    assert audit.check_receipt(observed, observed.copy())
    with pytest.raises(ValueError, match="receipt"):
        audit.check_receipt(observed, {**observed, "sha256": "different"})
    assert not audit.check_receipt(observed, None)


def test_copied_cdk6_identifier_is_flagged_without_quarantining_valid_cdkn1a():
    identities = [{"stable_core": "ENSG00000124762"}]
    rows = [{"symbol": "CDKN1A", "ensembl_gene_ids": identities, "summary_record_index": 4}]
    assert audit.map_gene({"gene": "CDK6", "ensembl_gene_ids": identities}, rows)["status"] == "exact_id_symbol_conflict_requires_review"
    assert audit.map_gene({"gene": "CDKN1A", "ensembl_gene_ids": identities}, rows)["status"] == "MANE_reference_candidates_SPARCED_isoform_unresolved"


def test_reference_pair_discrepancy_and_duplicate_accessions_are_reported():
    row = {"RefSeq_nuc": "NM_1.2", "Ensembl_nuc": "ENST00000000001.2"}
    records = {"refseq_rna.fna.gz": [{"accession": "NM_1.2", "rna_U_comparison_sha256": "one"}],
               "ensembl_rna.fna.gz": [{"accession": "ENST00000000001.2", "rna_U_comparison_sha256": "different"}]}
    assert audit.paired_comparison(row, records, "rna")["status"] == "reference_pair_discrepancy"
    records["refseq_rna.fna.gz"].append(records["refseq_rna.fna.gz"][0].copy())
    assert audit.paired_comparison(row, records, "rna")["status"] == "missing_or_multiple_exact_accessions"
