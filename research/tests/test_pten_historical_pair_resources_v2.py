"""Manufactured reference, ownership and exposed-return preservation cases."""
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_array


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('historical_pten_pair',
    ROOT/'scripts/run_pten_historical_pair_resources_v2.py')
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)


def sources():
    """Explicit synthetic receipts, never actual source/body/cache access."""
    protein = {'aa_count': 576, 'aa_composition': dict(worker.AA_COUNTS),
        'sequence_sha256': worker.PROTEIN_SHA}
    historical = {'passed': True, 'audit_completed': True,
        'all_requested_identities_resolved': True,
        'parents': {'P60484': {'entryVersion': 166, 'isoforms': [
            {'IsoId': 'P60484-2', 'status': 'resolved', 'sequence': protein}]}}}
    pair = {'RNA_reference': 'NM_001304717.5', 'RNA_nt': 8514,
        'protein_reference': 'P60484-2@entry166', 'protein_aa': 576,
        'CDS_body_start_nt': 326, 'CDS_body_end_nt': 2053,
        'start_codon': 'CUG', 'following_stop_codon': 'UGA',
        'following_stop_start_nt': 2054, 'following_stop_end_nt': 2056,
        'initiation_convention': 'CUG_initiator_Met_override',
        'sequence_compatible_under_declared_convention': True,
        'cell_initiation_or_isoform_usage_inferred': False,
        'new_paired_cost_certified': False}
    comparison = {'passed': True, 'prior_failed_V1_preserved': True,
        'facts': {'passed': True, 'reference_pair': pair, 'checks': [
            {'name': name, 'passed': True, 'expected_equal': equal,
             'observed_equal': equal, 'left': {'sequence_sha256': worker.PROTEIN_SHA}
             if i == 0 else {}, 'right': {'sequence_sha256': worker.PROTEIN_SHA}
             if i == 0 else {}} for i, (name, equal) in enumerate(worker.COMPARISON_CHECKS)]}}
    prior = {'dry_mass_pg': 100, 'RNA_compartment': 'n',
        'RNA_bound_mol_s': worker.Q_RNA, 'protein_bound_mol_s': worker.Q_PROTEIN,
        'RNA_cost_references': [{'reference_id': 'NM_001304717.5', 'length': 8514,
            'RNA_U_sha256': worker.RNA_SHA, 'base_counts': dict(worker.RNA_COUNTS),
            'cost_basis': 'mature_body_5PPP', 'mature_rna_reference': 'NM_001304717.5'}]}
    return historical, comparison, prior


def test_exact_historical_met_ser_pair_is_additive_and_independently_owned():
    receipts = sources()
    before = deepcopy(receipts)
    refs = worker.reference_contracts(*receipts)
    assert receipts == before
    assert [r['event'] for r in refs] == ['PTEN_RNA', 'PTEN_protein']
    assert refs[0]['counts'] == dict(A=2562, C=1490, G=1637, U=2825)
    assert refs[1]['counts']['M'] == 10 and refs[1]['counts']['L'] == 40
    assert refs[1]['counts']['S'] == 47 and refs[1]['counts']['C'] == 10
    ledger = worker.cost_ledger(refs)
    assert ledger[0]['PPi'] == 8513
    assert ledger[1]['charging_ATP_to_AMP'] == 576
    assert ledger[1]['elongation_GTP_to_GDP'] == 1150


@pytest.mark.parametrize('change', ['wrong_rna', 'rna_8515', 'span', 'literal_leu',
    'modern_uniprot', 'count', 'boolean_count', 'usage_claim', 'convention', 'stop',
    'old_q', 'compartment', 'old_mismatch_promoted'])
def test_unmatched_reference_or_changed_cost_hypothesis_is_rejected(change):
    h, c, p = sources()
    if change == 'wrong_rna': p['RNA_cost_references'][0]['reference_id'] = 'NM_000314.8'
    elif change == 'rna_8515': p['RNA_cost_references'][0]['length'] = 8515
    elif change == 'span': p['RNA_cost_references'][0]['cost_basis'] = 'genomic_span'
    elif change == 'literal_leu':
        h['parents']['P60484']['isoforms'][0]['sequence']['aa_composition'].update(L=41, M=9)
    elif change == 'modern_uniprot':
        h['parents']['P60484']['isoforms'][0]['sequence']['sequence_sha256'] = 'a'*64
    elif change == 'count': h['parents']['P60484']['isoforms'][0]['sequence']['aa_composition']['A'] += 1
    elif change == 'boolean_count': h['parents']['P60484']['isoforms'][0]['sequence']['aa_composition']['A'] = True
    elif change == 'usage_claim': c['facts']['reference_pair']['cell_initiation_or_isoform_usage_inferred'] = True
    elif change == 'convention': c['facts']['reference_pair']['initiation_convention'] = 'literal_Leu'
    elif change == 'stop': c['facts']['reference_pair']['following_stop_end_nt'] = 2057
    elif change == 'old_q': p['protein_bound_mol_s'] *= 2
    elif change == 'compartment': p['RNA_compartment'] = 'c'
    else: c['facts']['checks'][1]['observed_equal'] = True
    with pytest.raises(ValueError): worker.reference_contracts(h, c, p)


def test_four_controls_preserve_separate_rna_and_protein_requests():
    controls = worker.request_controls()
    assert [row['name'] for row in controls] == [
        'both_births', 'RNA_birth_off', 'protein_birth_off', 'zero_births']
    q = np.array([worker.Q_RNA, worker.Q_PROTEIN])*3.6e16
    np.testing.assert_array_equal(controls[0]['requested'], q)
    np.testing.assert_array_equal(controls[1]['requested'], [0, q[1]])
    np.testing.assert_array_equal(controls[2]['requested'], [q[0], 0])
    np.testing.assert_array_equal(controls[3]['requested'], [0, 0])


def test_custom_csr_operator_preserves_signed_zero_ids_bounds_and_hashes(tmp_path):
    matrix = csr_array((np.array([1., -0., -1.]), np.array([0, 1, 2]),
        np.array([0, 2, 3])), shape=(2, 4))
    bounds = np.array([[0., 3.], [-1., 1.], [0., 4.], [0., 0.]])
    metadata = worker.save_operator(tmp_path, 'Human2_Ham_QC', matrix, bounds,
        ['a', 'b', 'c', 'd'], ['m', 'n'], [], '1'*64, '2'*64)
    with np.load(tmp_path/'Human2_Ham_QC_csr.npz', allow_pickle=False) as saved:
        assert set(saved.files) == {'data', 'indices', 'indptr', 'shape'}
        np.testing.assert_array_equal(saved['data'].view(np.uint64), matrix.data.view(np.uint64))
    np.testing.assert_array_equal(np.load(tmp_path/'Human2_Ham_QC_bounds.npy', allow_pickle=False), bounds)
    assert metadata['reaction_ids'] == ['a', 'b', 'c', 'd']
    assert metadata['protocol_sha256'] == '1'*64
    assert metadata['metadata_contract_sha256'] == '2'*64


def test_all_helper_exposed_vectors_survive_unresolved_endpoint(tmp_path):
    endpoint = {'capacity': None, 'certificate_status': 'endpoint_quality_rejected',
        '_zero_fluxes': np.array([0., -0.]), '_capacity_fluxes': np.array([1., 2.]),
        'exact_fixed_zero_elimination': {'zero_endpoint': ['a'], 'capacity_endpoint': []}}
    row = worker.save_endpoint(tmp_path, 'Human2_Ham_QC', 'RNA', endpoint)
    assert row['endpoint']['capacity'] is None
    assert set(row['observed_arrays']) == {'zero', 'peak'}
    assert set(np.load(tmp_path/'Human2_Ham_QC_RNA_zero.npy', allow_pickle=False).view(np.uint64)) == {0, 1 << 63}
    with pytest.raises(FileExistsError): worker.save_endpoint(tmp_path, 'Human2_Ham_QC', 'RNA', endpoint)


def test_unreturned_solver_vectors_are_not_fabricated(tmp_path):
    row = worker.save_endpoint(tmp_path, 'MCF10A_REGP', 'protein',
        {'capacity': None, 'certificate_status': 'solver_endpoint_unavailable'})
    assert row['observed_arrays'] == {}
    assert sorted(p.name for p in tmp_path.iterdir()) == ['MCF10A_REGP_protein.json']


def test_exclusive_writer_retains_partial_prefix_and_never_overwrites(tmp_path, monkeypatch):
    target = tmp_path/'prefix.bin'
    class ShortWriter:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def write(self, value):
            target.write_bytes(value[:2])
            return 2
        def flush(self): pass
    real = worker.os.fdopen
    monkeypatch.setattr(worker.os, 'fdopen', lambda descriptor, mode: (worker.os.close(descriptor), ShortWriter())[1])
    with pytest.raises(OSError): worker.write_exclusive(target, b'1234')
    monkeypatch.setattr(worker.os, 'fdopen', real)
    assert target.read_bytes() == b'12'
    with pytest.raises(FileExistsError): worker.write_exclusive(target, b'5678')


def test_failure_result_has_no_success_promotion_and_is_bounded(tmp_path):
    report = {'schema': 'pten_historical_pair_resources_result_v2', 'passed': False,
        'failure': {'code': 'ARTIFACT_CAP'}, 'protocol_sha256': '1'*64,
        'metadata_contract_sha256': '2'*64, 'input_sha256': {}, 'approval_sha256': {},
        'contexts': {'huge': 'x'*40000}, 'artifact_journal': {}}
    saved = worker.write_result(tmp_path/'result.json', report)
    assert saved['passed'] is False and saved['failure']['code'] == 'RESULT_CAP'
    assert (tmp_path/'result.json').stat().st_size <= 32768
    with pytest.raises(FileExistsError): worker.write_result(tmp_path/'result.json', report)


def test_failure_preserves_actual_condition_and_bounded_unicode_diagnostic():
    ordinary = worker.failure_record('RESOURCE_CERTIFICATE_FAILURE', ValueError('UNRESOLVED_ENDPOINT'))
    assert ordinary['message'] == 'UNRESOLVED_ENDPOINT'
    assert ordinary['message_truncated'] is False
    long = worker.failure_record('FINAL_CHECK_FAILURE', RuntimeError('é'*1000))
    assert len(long['message'].encode()) <= 512 and long['message_truncated'] is True
    assert long['message_sha256'] == worker.hashlib.sha256(('é'*1000).encode()).hexdigest()


@pytest.mark.parametrize('worker_passed', [True, False])
def test_launcher_seals_single_child_result_and_keeps_failure_false(tmp_path, monkeypatch, worker_passed):
    for directory in ('runs', 'results', 'models', 'artifacts'):
        (tmp_path/directory).mkdir()
    protocol = tmp_path/'models/protocol.json'
    protocol.write_text(json.dumps({'approval_sha256': {}, 'input_sha256': {
        name: '1'*64 for name in (worker.POLICY, worker.AUTHOR_FILES[0], worker.WATCHDOG, worker.CPU_HELPER)}}))
    expected = worker.digest(protocol)
    monkeypatch.setattr(worker, 'ROOT', tmp_path)
    monkeypatch.setattr(worker, 'require_plan', lambda *args, **kwargs: None)
    monkeypatch.setattr(worker, 'authenticate', lambda *args: None)
    monkeypatch.setattr(worker, 'verify_approvals', lambda *args: None)
    monkeypatch.setattr(worker, 'verify_map', lambda *args: None)
    monkeypatch.setattr(worker, 'resources', lambda *args, **kwargs: {'phase_bytes': 0})
    monkeypatch.setattr(worker.os, 'sched_setaffinity', lambda *args: None)
    monkeypatch.setattr(worker.resource, 'setrlimit', lambda *args: None)
    calls = []
    class Watch:
        @staticmethod
        def owned_descendants(): return []
        @staticmethod
        def supervised(command, log, **kwargs):
            calls.append((command, kwargs))
            kwargs['probe']()
            log.write_bytes(b'fixture\n')
            (tmp_path/worker.RESULT).write_bytes(worker.encoded({'passed': worker_passed,
                'protocol_sha256': expected, 'all_public_pins_unchanged_after': True}))
            return {'passed': worker_passed, 'controller_returncode': 0 if worker_passed else 1,
                'stop_reason': None}
    class Cpu:
        @staticmethod
        def owned_cpu_seconds(watch): return .125
    monkeypatch.setattr(worker, 'held_module', lambda name, path: Watch if path == worker.WATCHDOG else Cpu)
    assert worker.launch(protocol, expected) is worker_passed
    assert len(calls) == 1 and '--run' in calls[0][0] and '--launch' not in calls[0][0]
    assert calls[0][1]['wall_seconds'] == 285 and calls[0][1]['log_cap'] == 8192
    outcome = worker.read(tmp_path/worker.MONITOR_FILES[2])
    assert outcome['passed'] is worker_passed and outcome['all_input_pins_unchanged'] is True
    assert outcome['summary_sha256'] == worker.digest(tmp_path/worker.RESULT)
    assert outcome['owned_descendants_remaining'] == []
    if not worker_passed:
        assert outcome['final_check_failure']['message'] == 'WORKER_RESULT_FAILED'
    with pytest.raises(ValueError): worker.launch(protocol, expected)


@pytest.mark.parametrize('reject_joint', [False, True])
def test_two_axis_dispatch_scaling_and_preservation_before_joint_assessment(tmp_path, monkeypatch, reject_joint):
    import cobra
    from cobra.util.array import create_stoichiometric_matrix
    import vhcell.biosynthesis as biosynthesis
    import vhcell.joint_resources as joint
    monkeypatch.setattr(cobra.Model, 'optimize', lambda *args, **kwargs: pytest.fail('LP forbidden'))
    native = cobra.Model('manufactured_two_owner')
    audits = []
    for index in range(2):
        token = cobra.Metabolite('token'+str(index), compartment='c')
        task = cobra.Reaction('task'+str(index), lower_bound=0, upper_bound=10)
        port = cobra.Reaction('port'+str(index), lower_bound=0, upper_bound=10)
        task.add_metabolites({token: 1}); port.add_metabolites({token: -1})
        native.add_reactions([task, port])
        audits.append({'translation_reaction': task.id, 'delivery_reaction': port.id})
    monkeypatch.setattr(worker, 'load_context', lambda context: (native, None))
    monkeypatch.setattr(worker, 'build_union', lambda model, refs: (model, audits))
    monkeypatch.setattr(worker, 'SHAPES', {'Human2_Ham_QC': [2, 4]})
    calls = []
    def endpoint(model, audit, *, objective_scale, compute_upper_bound):
        index = len(calls)
        other = audits[1-index]
        assert model.reactions.get_by_id(other['translation_reaction']).bounds == (0, 0)
        assert model.reactions.get_by_id(other['delivery_reaction']).bounds == (0, 0)
        assert compute_upper_bound is False
        calls.append(objective_scale)
        peak = np.zeros(4); peak[2*index:2*index+2] = 1
        return {'capacity': 1., 'certificate_status': 'numerical_endpoint_certificate',
            **audit, '_reaction_ids': [r.id for r in model.reactions],
            '_zero_fluxes': np.zeros(4), '_capacity_fluxes': peak,
            '_stoichiometry': create_stoichiometric_matrix(model, array_type='lil').tocsr(),
            '_bounds': np.asarray([r.bounds for r in model.reactions])}
    monkeypatch.setattr(biosynthesis, 'capacity_endpoints', endpoint)
    if reject_joint:
        def reject(*args):
            assert len(list(tmp_path.glob('*_zero.npy'))) == 2
            assert len(list(tmp_path.glob('*_peak.npy'))) == 2
            raise ValueError('MANUFACTURED_JOINT_REJECT')
        monkeypatch.setattr(joint, 'prepare_joint_certificate', reject)
    progress = {}
    if reject_joint:
        with pytest.raises(ValueError, match='MANUFACTURED_JOINT_REJECT'):
            worker.evaluate_context('Human2_Ham_QC', worker.reference_contracts(*sources()),
                tmp_path, '1'*64, '2'*64, progress)
        assert progress['passed'] is False and progress['controls'] == []
    else:
        worker.evaluate_context('Human2_Ham_QC', worker.reference_contracts(*sources()),
            tmp_path, '1'*64, '2'*64, progress)
        assert progress['passed'] is True and len(progress['controls']) == 4
        assert all(row['report']['admitted'] for row in progress['controls'])
    assert calls == [8514, 576]
    assert len(list(tmp_path.iterdir())) == 9
    assert native.reactions.get_by_id('task0').bounds == (0, 10)
    assert native.reactions.get_by_id('task1').bounds == (0, 10)


def test_public_evidence_uses_original_remote_receipts_without_compact_mirrors(tmp_path, monkeypatch):
    """The old result/validation exist under runs/, not the local mirror aliases."""
    def save(name, value):
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(worker.encoded(value))
        return worker.digest(path)
    historical_sha = save(worker.HISTORICAL, {})
    comparison_sha = save(worker.COMPARISON, {})
    historical_closure = 'results/unisave_historical_isoforms_preservation_v2.json'
    historical_closure_sha = save(historical_closure, {
        **{key: True for key in ('preservation_passed', 'source_stage_passed',
            'independent_replay_passed', 'all_requested_identities_resolved', 'failed_V1_remains_false')},
        'result_sha256': historical_sha, 'entries': {}})
    comparison_plan = 'models/historical_reference_comparison_v1.json'
    comparison_plan_sha = save(comparison_plan, {
        'input_sha256': {historical_closure: historical_closure_sha}, 'approval_sha256': {}})
    comparison_closure_sha = save(worker.COMPARISON_CLOSURE, {
        **{key: True for key in ('preservation_passed', 'source_stage_passed', 'independent_replay_passed')},
        'result_sha256': comparison_sha, 'entries': {comparison_plan: {
            'bytes': (tmp_path/comparison_plan).stat().st_size, 'sha256': comparison_plan_sha}}})
    prior = {'input_sha256': {}}
    prior_sha = save(worker.PRIOR_PLAN, prior)
    original_result = 'runs/pten_sequence_profiles_v1/summary.json'
    original_review = 'runs/first_coupling_audit/sequence_profile_retained_validation_v1.json'
    result_sha = save(original_result, {'protocol': prior, 'passed_sequence_coherent_cost_profile_checks': True})
    review_sha = save(original_review, {'plan_sha256': prior_sha, 'summary_sha256': result_sha,
        'all_44_input_and_code_pins_match': True})
    monkeypatch.setattr(worker, 'ROOT', tmp_path)
    monkeypatch.setattr(worker, 'FIXED_PINS', {worker.HISTORICAL: historical_sha,
        worker.COMPARISON: comparison_sha, worker.COMPARISON_CLOSURE: comparison_closure_sha,
        worker.PRIOR_PLAN: prior_sha, worker.PRIOR_RESULT: result_sha, worker.PRIOR_REVIEW: review_sha})
    monkeypatch.setattr(worker, 'failed_v1_history', lambda: {})
    pins = worker.source_evidence()
    assert pins[original_result] == result_sha and pins[original_review] == review_sha
    assert not (tmp_path/'results/pten_sequence_profiles_v1.json').exists()
    assert not (tmp_path/'results/pten_sequence_profiles_v1_validation.json').exists()


def test_v2_changes_resource_wrapper_only_and_preserves_exact_scientific_contract(monkeypatch):
    old_path = ROOT/'scripts/run_pten_historical_pair_resources_v1.py'
    assert worker.digest(old_path) == '8de8a9c04eab2b8ffe5ddbe93f333724897411fc504e0a6810e6c779c2609d28'
    spec = importlib.util.spec_from_file_location('held_failed_pten_v1', old_path)
    old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    receipts = sources()
    for module in (old, worker):
        monkeypatch.setattr(module, 'source_evidence', lambda: {})
        monkeypatch.setattr(module, 'read', lambda path, m=module: dict(zip(
            (m.HISTORICAL, m.COMPARISON, m.PRIOR_PLAN), receipts))[str(Path(path).relative_to(m.ROOT))])
    assert worker.contracts() == old.contracts()
    assert worker.contract_digest(worker.contracts()) == 'b647be6303151c5c8316106fb9df25087d2db9ae3c166661a6f2079d52edc2a8'
    assert worker.LIMITS == {**old.LIMITS, 'RSS_bytes': 3221225472}
    assert worker.PHASE == 'pten_historical_pair_resources_v2'
    assert worker.profile_contract()['independent_saved_review_maximum_bytes'] == 81920
    assert len(worker.INPUTS) == 26 and len(worker.PHASE_FILES) == 34
    for path, checksum in old.FIXED_PINS.items():
        if path != old.POLICY: assert worker.FIXED_PINS[path] == checksum


@pytest.mark.parametrize('change', [None, 'promoted', 'fabricated_result', 'replay', 'changed_prefix'])
def test_failed_v1_history_is_authenticated_and_never_promoted(tmp_path, monkeypatch, change):
    def save(name, value):
        path = tmp_path/name; path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(worker.encoded(value)); return worker.digest(path)
    old_plan = 'models/pten_historical_pair_resources_v1.json'
    old_plan_sha = save(old_plan, {'input_sha256': {}, 'approval_sha256': {}})
    manifest = 'artifacts/pten_historical_pair_resources_v1/manifest.json'
    manifest_sha = save(manifest, {'preserved': True})
    ended = {'passed': False, 'all_input_pins_unchanged': True, 'summary_sha256': None,
        'owned_descendants_remaining': [], 'stop_reason': 'ValueError: OWNED_AGGREGATE_RSS_CAP',
        'aggregate_RSS_peak_bytes': 1087393792, 'controller_returncode': -15}
    exit_sha = save(worker.FAILED_V1_EXIT, ended)
    entries = {name: {'bytes': (tmp_path/name).stat().st_size, 'sha256': checksum}
        for name, checksum in ((old_plan, old_plan_sha), (manifest, manifest_sha), (worker.FAILED_V1_EXIT, exit_sha))}
    closed = {'schema': 'pten_historical_pair_resources_failure_preservation_v1',
        'preservation_passed': True, 'source_stage_passed': False,
        'worker_result_exists': False, 'nominal_independent_receipt_absent': True,
        'held_saved_checker_main_run': False, 'independent_numerical_replay_performed': False,
        'independent_public_byte_preservation_peer_passed': True,
        'biological_or_numeric_feasibility_certified': False, 'operator_or_endpoint_files_returned': 0,
        'artifact_files_preserved': 1, 'artifact_bytes_preserved': (tmp_path/manifest).stat().st_size,
        'exit_sha256': exit_sha, 'all_input_pins_unchanged': True, 'entries': entries,
        'owned_descendants_remaining': [], 'absent_registered_postrun_paths': [
            'results/pten_historical_pair_resources_v1.json',
            'results/pten_historical_pair_resources_saved_review_v1.json']}
    if change == 'promoted': closed['source_stage_passed'] = True
    elif change == 'fabricated_result': save('results/pten_historical_pair_resources_v1.json', {'passed': False})
    elif change == 'replay': closed['independent_numerical_replay_performed'] = True
    closure_sha = save(worker.FAILED_V1_CLOSURE, closed)
    if change == 'changed_prefix': (tmp_path/manifest).write_bytes(b'changed')
    monkeypatch.setattr(worker, 'ROOT', tmp_path)
    monkeypatch.setattr(worker, 'FIXED_PINS', {worker.FAILED_V1_CLOSURE: closure_sha, worker.FAILED_V1_EXIT: exit_sha})
    if change is None:
        assert worker.failed_v1_history()[manifest] == manifest_sha
    else:
        with pytest.raises(ValueError): worker.failed_v1_history()
