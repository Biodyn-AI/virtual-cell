"""Independent birth owners, sealed expression prerequisites and resource units."""

from copy import deepcopy
import importlib.util
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('four_owner_resources', ROOT/'scripts/run_pten_dusp6_resources.py')
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)


def references():
    read = lambda name: json.loads((ROOT/'results'/name).read_text())
    return stage.reference_contracts(read('pten_isoforms.json'), read('pten_transcription_feasibility.json'),
        read('pten_sequence_compatibility_v2.json'), read('dusp6_reference_encoding.json'))


def source_fixture():
    plan = {'events': deepcopy(stage.EVENTS), 'duration_seconds': 86400, 'recorded_times': 241,
        'conditions': [{'name': name} for name in stage.CONDITIONS],
        'birth_rate_ceiling_mol_s': {event['name']: 1e-25 for event in stage.EVENTS},
        'candidate_sha256': 'candidate'}
    frozen = {'model.xml': 'source', 'runner.py': 'code'}
    summary = {'passed': True, 'protocol': deepcopy(plan), 'plan_sha256': 'plan',
        'source_and_code_sha256': frozen, 'source_reference_code_candidate_unchanged': True,
        'metabolic_allocation_solved': False, 'experimental_validation': False,
        'source_cell_isoform_inferred': False, 'candidate_proof': {'candidate_sha256': 'candidate'},
        'conditions': {name: {'events': {event['name']: {'cumulative_birth_mol': 8.64e-22}
            for event in stage.EVENTS}} for name in stage.CONDITIONS},
        'numerical_convergence': {'all_state_maximum_normalized_error': .1,
            'cumulative_maximum_normalized_error': .2}}
    manifest = {'plan_sha256': 'plan', 'frozen_source_and_code_sha256': frozen,
        'candidate': deepcopy(summary['candidate_proof'])}
    return plan, summary, manifest


def trace_fixture():
    times = np.linspace(0, 86400, 241)
    return {'times': times, 'event_names': np.array([event['name'] for event in stage.EVENTS]),
        'event_reactions': np.array([event['reaction'] for event in stage.EVENTS]),
        'event_products': np.array([event['product'] for event in stage.EVENTS]),
        'birth_rate_mol_s': np.full((241, 4), 1e-26),
        'cumulative_birth_mol': times[:, None]*np.full((1, 4), 1e-26)}


def test_exact_canonical_cost_profiles_have_four_independent_owners():
    refs = references()
    assert [ref['event'] for ref in refs] == [event['name'] for event in stage.EVENTS]
    assert [ref['reference'] for ref in refs] == ['NM_000314.8', 'NP_000305.3', 'NM_001946.4', 'NP_001937.2']
    assert [ref['length'] for ref in refs] == [8515, 403, 3627, 381]
    assert [stage.objective_scale(ref) for ref in refs] == [8515, 1, 3627, 1]


@pytest.mark.parametrize('corruption', ['Long_RNA', 'wrong_DUSP6_protein', 'missing_encoding', 'source_isoform', 'PTEN_source_inferred'])
def test_reference_identity_cannot_be_inferred_from_gene_name(corruption):
    read = lambda name: json.loads((ROOT/'results'/name).read_text())
    protein, rna, compatibility, dusp6 = [read(name) for name in
        ['pten_isoforms.json', 'pten_transcription_feasibility.json', 'pten_sequence_compatibility_v2.json', 'dusp6_reference_encoding.json']]
    if corruption == 'Long_RNA':
        rna['references']['mature_refseq.fasta']['identifier'] = 'NM_001304717.5'
    elif corruption == 'wrong_DUSP6_protein':
        dusp6['protein']['reference'] = 'NP_000305.3'
    elif corruption == 'missing_encoding':
        dusp6['encoding']['complete_table1_translation_equals_GenBank_annotation_and_MANE_protein'] = False
    elif corruption == 'source_isoform':
        dusp6['source_cell_isoform_resolved'] = True
    else:
        compatibility['source_isoform_or_expression_inferred'] = True
    with pytest.raises(ValueError):
        stage.reference_contracts(protein, rna, compatibility, dusp6)


def test_positive_expression_gate_is_a_prerequisite():
    plan, summary, manifest = source_fixture()
    stage.validate_expression_summary(summary, manifest, plan, 'plan')


@pytest.mark.parametrize('corruption', ['failed', 'truthy_passed', 'source_changed', 'protocol',
    'source_pin', 'manifest_pin', 'event_order', 'owner_alias', 'condition_missing',
    'claimed_metabolic_solve', 'isoform_zero', 'convergence_failed', 'candidate', 'negative_ceiling'])
def test_failed_or_unsealed_expression_stage_is_rejected(corruption):
    plan, summary, manifest = source_fixture()
    if corruption == 'failed': summary['passed'] = False
    elif corruption == 'truthy_passed': summary['passed'] = 'true'
    elif corruption == 'source_changed': summary['source_reference_code_candidate_unchanged'] = False
    elif corruption == 'protocol': summary['protocol']['duration_seconds'] = 1
    elif corruption == 'source_pin': summary['source_and_code_sha256'] = {}
    elif corruption == 'manifest_pin': manifest['frozen_source_and_code_sha256'] = {}
    elif corruption == 'event_order': plan['events'] = plan['events'][::-1]; summary['protocol'] = deepcopy(plan)
    elif corruption == 'owner_alias': plan['events'][3]['product'] = 'DUSP6'; summary['protocol'] = deepcopy(plan)
    elif corruption == 'condition_missing': del summary['conditions'][stage.CONDITIONS[-1]]
    elif corruption == 'claimed_metabolic_solve': summary['metabolic_allocation_solved'] = True
    elif corruption == 'isoform_zero': summary['source_cell_isoform_inferred'] = 0
    elif corruption == 'convergence_failed': summary['numerical_convergence']['cumulative_maximum_normalized_error'] = 1.01
    elif corruption == 'candidate': manifest['candidate']['candidate_sha256'] = 'other'
    else: plan['birth_rate_ceiling_mol_s']['PTEN_RNA'] = -1; summary['protocol'] = deepcopy(plan)
    with pytest.raises(ValueError): stage.validate_expression_summary(summary, manifest, plan, 'plan')


def test_trace_rate_and_counter_owners_are_not_paired_one_to_one():
    plan, summary, _ = source_fixture()
    saved = trace_fixture()
    checked = stage.validate_trace(saved, summary['conditions']['no_EGF'], plan)
    assert checked['rates'].shape == (241, 4)
    request = stage.requests_mmol_gdw_h(np.array([1e-26, 2e-26, 0, 4e-26]), dry_mass_pg=100)
    assert request.tolist() == pytest.approx([3.6e-10, 7.2e-10, 0, 1.44e-9])
    ledger = stage.resource_ledger(references(), np.array([2, 3, 5, 7])*1e-21)
    assert ledger['PTEN_RNA']['NTP_incorporation_mol']['A'] == pytest.approx(2562*2e-21)
    assert ledger['PTEN_protein']['charging_ATP_to_AMP_mol'] == pytest.approx(403*3e-21)
    assert ledger['DUSP6_RNA']['NTP_incorporation_mol']['A'] == pytest.approx(938*5e-21)
    assert ledger['DUSP6_protein']['charging_ATP_to_AMP_mol'] == pytest.approx(381*7e-21)


@pytest.mark.parametrize('corruption', ['event_order', 'reaction_owner', 'negative_rate', 'nan',
    'wrong_shape', 'counter_start', 'counter_decrease', 'counter_summary', 'time_grid'])
def test_corrupted_saved_event_boundary_is_rejected(corruption):
    plan, summary, _ = source_fixture(); saved = trace_fixture()
    if corruption == 'event_order': saved['event_names'] = saved['event_names'][::-1]
    elif corruption == 'reaction_owner': saved['event_reactions'][0] = 'vTL102'
    elif corruption == 'negative_rate': saved['birth_rate_mol_s'][0, 0] = -1e-40
    elif corruption == 'nan': saved['cumulative_birth_mol'][1, 1] = np.nan
    elif corruption == 'wrong_shape': saved['birth_rate_mol_s'] = saved['birth_rate_mol_s'][:, :3]
    elif corruption == 'counter_start': saved['cumulative_birth_mol'][0, 0] = 1e-40
    elif corruption == 'counter_decrease': saved['cumulative_birth_mol'][20, 0] = 0
    elif corruption == 'counter_summary': summary['conditions']['no_EGF']['events']['PTEN_RNA']['cumulative_birth_mol'] = 0
    else: saved['times'][1] += 1
    with pytest.raises(ValueError): stage.validate_trace(saved, summary['conditions']['no_EGF'], plan)


def test_duplicate_owner_rates_invalid_mass_and_negative_birth_costs_fail_closed():
    with pytest.raises(ValueError): stage.requests_mmol_gdw_h([1, 2, 3], dry_mass_pg=100)
    with pytest.raises(ValueError): stage.requests_mmol_gdw_h([1, 2, 3, 4], dry_mass_pg=0)
    with pytest.raises(ValueError): stage.resource_ledger(references(), [1, -1e-40, 3, 4])


@pytest.mark.parametrize('corruption', [None, 'failed', 'truthy_passed', 'summary_hash', 'native_hash',
    'condition_missing', 'nested_false', 'nested_missing', 'owner_missing', 'owner_extra'])
def test_pool_audit_must_pass_for_the_exact_expression_source(corruption):
    pool = {'passed': True, 'input_and_code_sha256': {
        str(ROOT/'runs/source/summary.json'): 'accepted', str(ROOT/'model.xml'): 'native'},
        'conditions': {name: {'RNA': {'passed': True}, 'protein': {'passed': True}} for name in stage.CONDITIONS}}
    if corruption == 'failed': pool['passed'] = False
    elif corruption == 'truthy_passed': pool['passed'] = 'true'
    elif corruption == 'summary_hash': pool['input_and_code_sha256'][str(ROOT/'runs/source/summary.json')] = 'failed_run'
    elif corruption == 'native_hash': pool['input_and_code_sha256'][str(ROOT/'model.xml')] = 'other_model'
    elif corruption == 'condition_missing': del pool['conditions'][stage.CONDITIONS[-1]]
    elif corruption == 'nested_false': pool['conditions']['no_EGF']['protein']['passed'] = False
    elif corruption == 'nested_missing': del pool['conditions']['no_EGF']['RNA']['passed']
    elif corruption == 'owner_missing': del pool['conditions']['no_EGF']['RNA']
    elif corruption == 'owner_extra': pool['conditions']['no_EGF']['PTEN'] = {'passed': True}
    if corruption is None:
        stage.validate_pool_review(pool, 'runs/source/summary.json', 'accepted', 'model.xml', 'native')
    else:
        with pytest.raises(ValueError): stage.validate_pool_review(pool, 'runs/source/summary.json', 'accepted', 'model.xml', 'native')


def test_four_owners_share_one_resource_simplex_and_keep_zero_owners_exact():
    from scipy.sparse import csr_matrix
    from vhcell.joint_resources import prepare_joint_certificate, joint_flux_witness
    ids = ['feed', *[name+suffix for name in ['PR', 'PP', 'DR', 'DP'] for suffix in ['_task', '_drain']]]
    matrix = np.zeros((5, 9)); matrix[0, 0] = 1
    for index, cost in enumerate([10, 2, 5, 3]):
        matrix[0, 1+2*index] = -cost
        matrix[index+1, 1+2*index] = 1; matrix[index+1, 2+2*index] = -1
    matrix = csr_matrix(matrix); bounds = np.array([[0., 100]]+[[0, 1000]]*8)
    endpoints = []
    for index, cost in enumerate([10, 2, 5, 3]):
        peak = np.zeros(9); peak[0] = 100; peak[1+2*index:3+2*index] = 100/cost
        endpoints.append({'capacity': 100/cost, 'certificate_status': 'numerical_endpoint_certificate',
            'translation_reaction': ids[1+2*index], 'delivery_reaction': ids[2+2*index],
            '_reaction_ids': ids, '_stoichiometry': matrix, '_zero_fluxes': np.zeros(9), '_capacity_fluxes': peak})
    certificate = prepare_joint_certificate(endpoints, matrix, bounds)
    request = np.array([0, 2e-10, 3e-10, 0])
    witness = joint_flux_witness(certificate, request, include_fluxes=False)
    assert witness['admitted'] and witness['task_fluxes'] == pytest.approx(request, abs=0)
    assert witness['task_fluxes'][0] == witness['task_fluxes'][3] == 0
    overloaded = .4*np.array([endpoint['capacity'] for endpoint in endpoints])
    assert not joint_flux_witness(certificate, overloaded, include_fluxes=False)['admitted']


def test_registration_cannot_omit_executed_code_source_or_trace_pins():
    plan = {'expression_plan': 'models/expression.json', 'expression_summary': 'runs/source/summary.json',
        'expression_manifest': 'runs/source/manifest.json', 'pool_review': 'results/pool.json',
        'traces': [{'path': 'runs/source/a.npz'}]}
    required = [*stage.CODE_PATHS, *stage.REFERENCE_PATHS, *stage.METABOLIC_PATHS,
        *[plan[key] for key in ['expression_plan', 'expression_summary', 'expression_manifest', 'pool_review']],
        'runs/source/a.npz']
    plan['input_sha256'] = {path: 'hash' for path in required}
    stage.validate_required_pins(plan, [])
    for path in ['scripts/run_pten_dusp6_resources.py', 'runs/source/summary.json', 'runs/source/a.npz']:
        corrupted = deepcopy(plan); del corrupted['input_sha256'][path]
        with pytest.raises(ValueError): stage.validate_required_pins(corrupted, [])
    with pytest.raises(ValueError): stage.validate_required_pins(plan, [{'model.xml': 'native'}])


def test_artifact_binding_hashes_manifest_and_all_eight_actual_endpoint_bytes(tmp_path):
    contexts = ['Human2_Ham_QC', 'MCF10A_REGP']
    expected = {'manifest.json', *[name+'_endpoint_'+str(index)+'.npz' for name in contexts for index in range(4)]}
    for name in expected: (tmp_path/name).write_bytes(('fixture:'+name).encode())
    sealed = stage.seal_artifacts(tmp_path, contexts)
    assert set(sealed) == expected
    for name in expected: assert sealed[name] == hashlib.sha256((tmp_path/name).read_bytes()).hexdigest()
    (tmp_path/'Human2_Ham_QC_endpoint_0.npz').write_bytes(b'altered actual vector bytes')
    assert stage.seal_artifacts(tmp_path, contexts) != sealed
    (tmp_path/'MCF10A_REGP_endpoint_3.npz').unlink()
    with pytest.raises(ValueError): stage.seal_artifacts(tmp_path, contexts)


def test_extra_or_nested_artifact_cannot_silently_enter_expected_layout(tmp_path):
    for name in ['manifest.json', *['A_endpoint_'+str(index)+'.npz' for index in range(4)]]:
        (tmp_path/name).write_bytes(b'fixture')
    (tmp_path/'unregistered').mkdir()
    with pytest.raises(ValueError): stage.seal_artifacts(tmp_path, ['A'])
