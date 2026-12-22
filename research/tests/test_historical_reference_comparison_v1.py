"""Manufactured public receipt comparisons; no source sequence bodies."""
from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('comparison_subject', ROOT/'scripts/compare_historical_references_v1.py')
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)


def fixtures():
    def sequence(letter, length):
        return {'aa_count':length,'sequence_sha256':letter*64}
    historical = {'passed':True,'audit_completed':True,'all_requested_identities_resolved':True,
        'parents':{'P60484':{'displayed_sequence':sequence('d',403),'isoforms':[
            {'IsoId':'P60484-2','status':'resolved','sequence':sequence('a',576)}]},
            'P23443':{'displayed_sequence':sequence('e',525),'isoforms':[
                {'IsoId':'P23443-3','status':'resolved','sequence':sequence('b',472)},
                {'IsoId':'P23443-5','status':'resolved','sequence':sequence('f',502)}]}}}
    translated = {'start_nt_1based':326,'last_coding_nt_1based':2053,'start_codon':'CUG',
        'initiation_convention':'CUG_initiator_Met_override','translated_length':576,
        'translated_sequence_sha256':'a'*64,'following_stop_codon':'UGA','followed_by_stop':True,
        'initiation_or_expression_experimentally_inferred':False,'exact_reference_match':False}
    pten = {'Long576_reference_checks':{'P60484-2':{'reference_sequence_sha256':'b'*64,'length':576},
        'NP_001291646.4':{'reference_sequence_sha256':'c'*64,'length':576}},
        'authorized_counterpart':{'accession':'NM_001304717.5','protein_id':'NP_001291646.4',
            'length':8514,'CDS_start_nt_1based':326,'CDS_end_nt_1based':2056,
            'GenBank_annotated_translation_equals_retained_RefSeq_Long':True,
            'Long576_reference_checks':{'P60484-2':{'CUG_Met_initiation_hypothesis':translated}}}}
    s6k = {'RefSeq_sequences':{'NP_003152.1':{'gene':'RPS6KB1','length':525,
        'sequence_sha256':'e'*64,'UniProt_sequence_exact_match':True},
        'NP_001258989.1':{'gene':'RPS6KB1','length':502,'sequence_sha256':'0'*64,
            'UniProt_sequence_exact_match':True}}}
    return historical,pten,s6k


def test_declared_equalities_and_inequalities_are_distinct_from_cell_usage():
    report = worker.compare_references(*fixtures())
    assert report['passed'] is True
    assert [item['observed_equal'] for item in report['checks']] == [True,False,False,True,False]
    assert all(item['passed'] for item in report['checks'])
    pair = report['reference_pair']
    assert pair['RNA_reference'] == 'NM_001304717.5' and pair['RNA_nt'] == 8514
    assert pair['following_stop_start_nt'] == 2054 and pair['following_stop_end_nt'] == 2056
    assert pair['initiation_convention'] == 'CUG_initiator_Met_override'
    assert pair['cell_initiation_or_isoform_usage_inferred'] is False
    assert pair['new_paired_cost_certified'] is False


def test_an_unexpected_digest_relation_fails_without_relabelling_references():
    historical,pten,s6k = fixtures()
    historical['parents']['P60484']['isoforms'][0]['sequence']['sequence_sha256'] = 'b'*64
    report = worker.compare_references(historical,pten,s6k)
    assert report['passed'] is False
    assert report['checks'][0]['passed'] is False and report['checks'][1]['passed'] is False


@pytest.mark.parametrize('field,value', [('accession','NM_OTHER.1'),('length',8515),
    ('CDS_start_nt_1based',327),('CDS_end_nt_1based',2055)])
def test_coding_identity_and_coordinates_cannot_be_silently_changed(field,value):
    historical,pten,s6k = fixtures()
    pten['authorized_counterpart'][field] = value
    with pytest.raises(ValueError): worker.compare_references(historical,pten,s6k)


def test_failed_or_unresolved_historical_results_are_not_comparison_inputs():
    inputs = fixtures(); failed = deepcopy(inputs); failed[0]['passed'] = False
    with pytest.raises(ValueError): worker.compare_references(*failed)
    unresolved = deepcopy(inputs)
    unresolved[0]['parents']['P60484']['isoforms'][0]['status'] = 'missing_vsp'
    with pytest.raises(ValueError): worker.compare_references(*unresolved)


def test_inputs_and_old_mismatch_flags_are_preserved():
    inputs = fixtures(); before = deepcopy(inputs)
    worker.compare_references(*inputs)
    assert inputs == before
    assert inputs[1]['authorized_counterpart']['Long576_reference_checks']['P60484-2'][
        'CUG_Met_initiation_hypothesis']['exact_reference_match'] is False


def test_public_overflow_is_a_bounded_false_receipt_and_never_overwrites(tmp_path):
    report = {'schema':'synthetic','passed':True,'protocol_sha256':'a'*64,
        'comparison_contract_sha256':'b'*64,'input_sha256':{},'approval_sha256':{},'facts':'X'*9000}
    path = tmp_path/'saved.json'
    saved = worker.write_result(path,report)
    assert saved['passed'] is False and saved['failure'] == {'code':'RESULT_CAP'}
    assert saved['candidate_bytes'] > 8192 and path.stat().st_size <= 8192
    with pytest.raises(FileExistsError): worker.write_result(path,report)
