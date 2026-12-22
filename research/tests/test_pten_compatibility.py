"""Exact ORF matching separates elongation coding from initiation assumptions."""

import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location('compatibility', Path(__file__).parents[1]/'scripts/audit_pten_compatibility.py')
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def test_standard_nuclear_code_and_rna_alphabet_are_explicit():
    assert len(audit.GENETIC_CODE) == 64
    assert audit.translate('ATGCTGTGTTCTTAATAGTGA') == 'MLCS***'
    assert audit.translate('AUGCUGUGUUCUUAAUAGUGA') == 'MLCS***'
    with pytest.raises(ValueError):
        audit.translate('ATGNNA')
    with pytest.raises(ValueError):
        audit.translate('ATGA')


def test_all_three_frames_and_terminal_stop_are_recorded_without_first_match_selection():
    dna = 'AATGGCTGGTTAA'  # start at nucleotide2, bodyMAG, followingTAA
    matches = audit.canonical_matches(dna, 'MAG')
    assert len(matches) == 1
    assert matches[0]['start_nt_1based'] == 2
    assert matches[0]['following_stop_codon'] == 'UAA'
    assert matches[0]['followed_by_stop']
    assert audit.canonical_matches('AATGGCTGGTAAA', 'MAG')[0]['followed_by_stop'] is False


def test_initiator_met_override_only_changes_first_cug_residue_not_internal_mismatch():
    dna = 'CTGTCTATGGCTGGTTAA'  # LSMAG*, with a CUG initiation hypothesis
    literal = audit.compare_window(dna, 1, 'LSMAG', 'table1_no_initiation_override')
    initiated = audit.compare_window(dna, 1, 'MSMAG', 'CUG_initiator_Met_override')
    incompatible = audit.compare_window(dna, 1, 'MCMAG', 'CUG_initiator_Met_override')
    assert literal['exact_reference_match'] and initiated['exact_reference_match']
    assert incompatible['mismatches'] == [{'protein_position_1based': 2,
        'RNA_codon_start_nt_1based': 4, 'RNA_codon': 'UCU', 'translated_residue': 'S', 'reference_residue': 'C'}]
    assert incompatible['start_codon'] == 'CUG'
    assert not incompatible['exact_reference_match']
    assert incompatible['following_stop_codon'] == 'UAA'


def test_cug_override_not_silently_applied_to_other_codons_or_truncated_windows():
    with pytest.raises(ValueError):
        audit.compare_window('ATGGCTTAA', 1, 'MA', 'CUG_initiator_Met_override')
    with pytest.raises(ValueError):
        audit.compare_window('ATG', 1, 'MAG', 'table1_no_initiation_override')


def test_versioned_genbank_cds_and_translation_are_separate_checked_fields():
    text = '''LOCUS       NM_1                     18 bp    mRNA
VERSION     NM_1.1
FEATURES             Location/Qualifiers
     CDS             1..18
                     /codon_start=1
                     /transl_except=(pos:1..3,aa:Leu)
                     /protein_id="NP_1.1"
                     /translation="LSMAG"
ORIGIN
        1 ctgtctatgg ctggttaa
//
'''
    parsed = audit.parse_genbank(text)
    assert parsed['accession'] == 'NM_1.1'
    assert parsed['protein_id'] == 'NP_1.1'
    assert parsed['CDS_start_nt_1based'] == 1 and parsed['CDS_end_nt_1based'] == 18
    assert parsed['annotated_translation'] == 'LSMAG'
    assert audit.translate(parsed['sequence'][:-3]) == 'LSMAG'
    assert audit.sequence_difference_region('AAATCCC', 'AAACCC') == {
        'common_prefix_bases': 3, 'common_suffix_bases': 3,
        'left_changed_region': 'T', 'right_changed_region': ''}
