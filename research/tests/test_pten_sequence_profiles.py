"""Encoding identity and precursor cost basis are separate profile gates."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('sequence_profiles', ROOT/'scripts/evaluate_pten_sequence_profiles.py')
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def inputs():
    read = lambda name: json.loads((ROOT/'results'/name).read_text())
    compatibility = read('pten_sequence_compatibility_v2.json')
    protein = read('pten_isoforms.json')
    rna = read('pten_transcription_feasibility.json')
    proteins, costs = runner.reference_library(protein, rna, compatibility)
    return runner.declared_profiles(), proteins, costs, compatibility, protein, rna


def check(values):
    return runner.gate_profiles(*values)


def test_three_supported_profiles_separate_mature_identity_and_cost_basis():
    values = inputs()
    resolved = check(values)
    assert len(resolved) == 3
    assert resolved[0]['mature_rna_length'] == 8515
    assert resolved[0]['RNA_cost_length'] == 8515
    assert resolved[1]['mature_rna_reference'] == 'NM_000314.8'
    assert resolved[1]['RNA_cost_reference'] == 'NC_000010.11:87863625-87971930'
    assert resolved[1]['RNA_cost_length'] == 108306
    assert resolved[1]['RNA_cost_basis'] == 'genomic_span_perfect_yield_hypothesis'
    assert resolved[2]['mature_rna_length'] == 8514
    assert resolved[2]['RNA_cost_length'] == 8514
    assert resolved[2]['protein_reference'] == 'NP_001291646.4'
    assert resolved[2]['encoding_convention'] == 'RefSeq_CUG_Leu_transl_except'
    assert all(x['source_cell_isoform_assigned'] is False for x in resolved)


def test_coherent_profile_keeps_two_birth_streams_independent():
    profile = check(inputs())[2]
    RNA_off = runner.profile_request(profile, 2e-10, 0)
    protein_off = runner.profile_request(profile, 0, 3e-11)
    assert RNA_off == [0, 2e-10, 0, 0, 0]
    assert protein_off == [0, 0, 0, 0, 3e-11]


@pytest.mark.parametrize('field,value', [('protein_index', 2), ('protein_index', -1),
    ('protein_index', 0), ('protein_index', True), ('RNA_index', 3),
    ('RNA_index', -1), ('RNA_index', 0), ('RNA_index', 2.0)])
def test_mutated_resolved_indices_cannot_merge_or_reassign_event_owners(field, value):
    profile = check(inputs())[2]
    profile[field] = value
    with pytest.raises(ValueError):
        runner.profile_request(profile, 2e-10, 3e-11)


@pytest.mark.parametrize('corruption', [
    'old_body_with_Long', 'old_mature_with_Long', 'unmatched_UniProt',
    'span_as_mature_identity', 'span_for_Long', 'source_cell_assignment',
    'physical_Long_kinetics', 'changed_8514_counts', 'silent_8515_substitution',
])
def test_unsupported_profile_or_reference_substitution_is_rejected(corruption):
    values = list(copy.deepcopy(inputs()))
    profiles, _, costs, _, _, _ = values
    if corruption == 'old_body_with_Long':
        profiles[2]['RNA_cost_reference'] = 'NM_000314.8'
    elif corruption == 'old_mature_with_Long':
        profiles[2]['mature_rna_reference'] = 'NM_000314.8'
    elif corruption == 'unmatched_UniProt':
        profiles[2]['protein_reference'] = 'P60484-2'
    elif corruption == 'span_as_mature_identity':
        profiles[1]['mature_rna_reference'] = profiles[1]['RNA_cost_reference']
    elif corruption == 'span_for_Long':
        profiles[2]['RNA_cost_reference'] = profiles[1]['RNA_cost_reference']
    elif corruption == 'source_cell_assignment':
        profiles[2]['source_cell_isoform_assigned'] = True
    elif corruption == 'physical_Long_kinetics':
        profiles[2]['rate_assumption'] = 'validated_Long_cell_model'
    elif corruption == 'changed_8514_counts':
        costs[2]['base_counts']['C'] -= 1
        costs[2]['base_counts']['G'] += 1
    else:
        costs[2]['length'] = 8515
        costs[2]['RNA_U_sha256'] = costs[0]['RNA_U_sha256']
    with pytest.raises(ValueError):
        check(values)


@pytest.mark.parametrize('corruption', ['canonical_no_match', 'Long_mismatch',
    'Long_no_stop', 'Long_wrong_hash', 'Long_annotation_disagrees'])
def test_encoding_evidence_is_required_in_addition_to_matching_labels(corruption):
    values = list(copy.deepcopy(inputs()))
    proof = values[3]
    literal = proof['authorized_counterpart']['Long576_reference_checks']['NP_001291646.4']['literal_table1']
    if corruption == 'canonical_no_match':
        proof['canonical403_matches'] = []
    elif corruption == 'Long_mismatch':
        literal['mismatches'] = [{'protein_position_1based': 65}]
    elif corruption == 'Long_no_stop':
        literal['followed_by_stop'] = False
    elif corruption == 'Long_wrong_hash':
        literal['translated_sequence_sha256'] = '0'*64
    else:
        proof['authorized_counterpart']['GenBank_annotated_translation_equals_retained_RefSeq_Long'] = False
    with pytest.raises(ValueError):
        check(values)
