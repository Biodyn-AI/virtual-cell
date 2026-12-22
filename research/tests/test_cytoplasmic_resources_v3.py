"""Continuation controls on manufactured metadata/arrays; no native model or LP."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('cyto_continuation_fixture', ROOT/'scripts/run_cytoplasmic_resources_v3.py')
worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)


def test_only_the22_registered_missing_axes_are_launched_once():
    batches = worker.batches()
    assert [b['axes'] for b in batches] == [list(range(58, 64)), list(range(64, 72)), list(range(72, 80))]
    assert all(b['context'] == 'MCF10A_REGP' for b in batches)
    assert [i for b in batches for i in b['axes']] == list(range(58, 80))
    for context, start in [('Human2_Ham_QC', 58), ('MCF10A_REGP', 56), ('MCF10A_REGP', 57), ('MCF10A_REGP', 80)]:
        with pytest.raises(ValueError): worker.validate_batch(context, start)


def eligibility_fixture():
    inventory = {f'fixture_{i}': {'bytes': i, 'allocated_bytes': 4096, 'sha256': 'a'*64} for i in range(475)}
    hashes = {c: {k: 'b'*64 for k in ('reaction_order_sha256', 'metabolite_order_sha256',
        'bounds_sha256', 'CSR_sha256', 'audits_sha256')} for c in worker.CONTEXTS}
    receipt = {'schema': 'cytoplasmic_resources_partial_review_v2', 'passed': True,
        'partial_preservation_passed': True, 'resource_feasibility_passed': False, 'original_run_passed': False,
        'protocol_sha256': 'c'*64, 'summary_sha256': 'd'*64, 'exit_sha256': 'e'*64,
        'private_inventory_sha256': worker.inventory_digest(inventory), 'operator_hashes': deepcopy(hashes),
        'eligible_existing_axes': {'Human2_Ham_QC': list(range(80)), 'MCF10A_REGP': list(range(58))},
        'missing_axes': {'Human2_Ham_QC': [], 'MCF10A_REGP': list(range(58, 80))},
        'all_pins_and_private_files_unchanged_before_after': True,
        'acknowledged_endpoint_pairs': 137, 'returned_endpoint_vectors': 276, 'eligible_endpoint_pairs': 138,
        'unacknowledged_axis57': recovery_fixture(),
        'completed_batch_offsets': {'Human2_Ham_QC': list(range(0, 80, 8)), 'MCF10A_REGP': list(range(0, 56, 8))},
        'incomplete_batch': {'context': 'MCF10A_REGP', 'offset': 56, 'worker_receipt_absent': True,
            'returned_axes': [56], 'batch_passed': False}}
    return receipt, inventory, hashes


def test_reuse_requires_a_passed_partial_review_without_promoting_the_failed_run():
    receipt, inventory, hashes = eligibility_fixture()
    worker.validate_eligibility(receipt, inventory, 'c'*64, 'd'*64, 'e'*64, hashes)
    for key, value in [('passed', False), ('original_run_passed', True), ('resource_feasibility_passed', True),
            ('protocol_sha256', '0'*64), ('summary_sha256', '0'*64), ('exit_sha256', '0'*64),
            ('private_inventory_sha256', '0'*64), ('schema', 'other')]:
        altered = deepcopy(receipt); altered[key] = value
        with pytest.raises(ValueError): worker.validate_eligibility(altered, inventory, 'c'*64, 'd'*64, 'e'*64, hashes)


@pytest.mark.parametrize('mutation', ['missing_axis', 'extra_existing', 'wrong_operator', 'batch_success', 'inventory_count'])
def test_partial_reuse_cannot_drop_add_remap_or_upgrade_any_old_pair(mutation):
    receipt, inventory, hashes = eligibility_fixture()
    if mutation == 'missing_axis': receipt['missing_axes']['MCF10A_REGP'].pop()
    elif mutation == 'extra_existing': receipt['eligible_existing_axes']['MCF10A_REGP'].append(58)
    elif mutation == 'wrong_operator': receipt['operator_hashes']['MCF10A_REGP']['CSR_sha256'] = '0'*64
    elif mutation == 'batch_success': receipt['incomplete_batch']['batch_passed'] = True
    else: inventory.pop(next(iter(inventory)))
    with pytest.raises(ValueError): worker.validate_eligibility(receipt, inventory, 'c'*64, 'd'*64, 'e'*64, hashes)


def test_continuation_child_command_has_fresh_namespace_and_no_fork():
    command = worker.batch_command('models/v3.json', 'a'*64, 'MCF10A_REGP', 58)
    assert command[-4:] == ['--axis-batch', 'MCF10A_REGP', '--offset', '58']
    assert 'run_cytoplasmic_resources_v3.py' in command[4]
    assert command[1] == command[3] == '-B'


def operator_fixture():
    matrix = csr_matrix([[1., -1., 0.], [0., 1., -1.]])
    bounds = np.array([[0., 10.]]*3)
    ids, mets = ['input', 'task', 'port'], ['substrate', 'token']
    audits = [{'translation_reaction': 'task', 'delivery_reaction': 'port'}]
    metadata = worker.previous().operator_metadata(matrix, bounds, ids, mets, audits)
    return matrix, bounds, metadata


def test_rebuilt_operator_requires_every_original_array_order_bound_and_audit():
    matrix, bounds, metadata = operator_fixture()
    worker.compare_operator(matrix, bounds, metadata, {'matrix': matrix.copy(), 'bounds': bounds.copy(), 'metadata': deepcopy(metadata)})
    for kind in ['S', 'bounds', 'reaction_order', 'metabolite_order', 'audit']:
        old = {'matrix': matrix.copy(), 'bounds': bounds.copy(), 'metadata': deepcopy(metadata)}
        if kind == 'S': old['matrix'].data[0] += 1
        elif kind == 'bounds': old['bounds'][0, 1] += 1
        elif kind == 'reaction_order': old['metadata']['reaction_ids'].reverse()
        elif kind == 'metabolite_order': old['metadata']['metabolite_ids'].reverse()
        else: old['metadata']['audits'][0]['delivery_reaction'] = 'other'
        with pytest.raises(ValueError): worker.compare_operator(matrix, bounds, metadata, old)


def test_new_journal_contains_no_copied_operators_or_old_endpoint_owners(tmp_path):
    prefix = tmp_path/'fresh'; worker.create_journal(prefix)
    assert set(p.name for p in prefix.iterdir()) == {'endpoints', 'batches'}
    worker.journal_inventory(prefix)
    bad = prefix/'endpoints'/'MCF10A_REGP_57.json'; bad.write_text('{}'); bad.chmod(0o600)
    with pytest.raises(ValueError): worker.journal_inventory(prefix)


def test_returned_vectors_are_saved_before_assessment_and_exactly_once(tmp_path, monkeypatch):
    prefix = tmp_path/'fresh'; worker.create_journal(prefix)
    endpoint = {'capacity': float('nan'), 'certificate_status': 'manufactured failed return',
        'translation_reaction': 'task', 'delivery_reaction': 'port',
        '_zero_fluxes': np.array([0., np.nan]), '_capacity_fluxes': np.array([-1., np.inf])}
    worker.save_endpoint(prefix, 'MCF10A_REGP', 58, endpoint)
    for suffix, key in [('zero', '_zero_fluxes'), ('peak', '_capacity_fluxes')]:
        path = prefix/'endpoints'/f'MCF10A_REGP_58_{suffix}.npy'
        np.testing.assert_array_equal(np.load(path, allow_pickle=False), endpoint[key])
        assert path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError): worker.save_endpoint(prefix, 'MCF10A_REGP', 58, endpoint)


def recovery_fixture():
    return {'eligible': True, 'context': 'MCF10A_REGP', 'axis': 57,
        'capacity_from_peak_task_flux': 1., 'task_reaction': 'task', 'delivery_reaction': 'port',
        'file_sha256': {'MCF10A_REGP_57_zero.npy': 'a'*64, 'MCF10A_REGP_57_peak.npy': 'b'*64},
        'original_endpoint_JSON_absent': True, 'original_LP_status_available': False,
        'original_objective_scale_available': False, 'optimality_claimed': False}


def test_split_reconstruction_uses_old58_and_new22_including_no_old57JSON(tmp_path):
    old = tmp_path/'old'; new = tmp_path/'new'; old.mkdir(); worker.create_journal(new)
    (old/'endpoints').mkdir(mode=0o700)
    matrix, bounds, metadata = operator_fixture(); metadata['audits'] *= 80
    operator = {'matrix': matrix, 'bounds': bounds, 'metadata': metadata}
    for i in range(80):
        endpoint = {'capacity': 1., 'certificate_status': 'numerical_endpoint_certificate',
            'translation_reaction': 'task', 'delivery_reaction': 'port',
            '_zero_fluxes': np.zeros(3), '_capacity_fluxes': np.ones(3)}
        worker.previous().previous().save_endpoint((old if i < 58 else new)/'endpoints', 'MCF10A_REGP', i, endpoint)
    (old/'endpoints'/'MCF10A_REGP_57.json').unlink()
    recovered = recovery_fixture()
    recovered['file_sha256'] = {f'MCF10A_REGP_57_{kind}.npy': worker.digest(old/'endpoints'/f'MCF10A_REGP_57_{kind}.npy') for kind in ('zero', 'peak')}
    before = sorted((p.name, p.read_bytes()) for p in (old/'endpoints').iterdir())
    rebuilt = worker.reconstruct_endpoints(old, new, 'MCF10A_REGP', operator, recovered)
    assert len(rebuilt) == 80 and all(e['_stoichiometry'] is matrix for e in rebuilt)
    assert before == sorted((p.name, p.read_bytes()) for p in (old/'endpoints').iterdir())
    assert not (old/'endpoints'/'MCF10A_REGP_57.json').exists()
    assert rebuilt[57]['original_LP_status_available'] is False
    (new/'endpoints'/'MCF10A_REGP_58_peak.npy').write_bytes(b'bad')
    with pytest.raises(ValueError): worker.reconstruct_endpoints(old, new, 'MCF10A_REGP', operator, recovered)


def test_live_probe_never_authenticates_or_walks_project_and_throttles_floors(monkeypatch):
    calls = []
    monkeypatch.setattr(worker, 'cpu_seconds', lambda: 1.)
    monkeypatch.setattr(worker, 'own_RSS', lambda: 100)
    monkeypatch.setattr(worker, 'live_floors', lambda *args: calls.append(args))
    probe = worker.live_probe({'reserved_project_bytes': 10, 'remaining_private_bytes': 20})
    monkeypatch.setattr(worker.time, 'monotonic', lambda: 10.)
    probe(); probe(); probe()
    assert len(calls) == 1
    monkeypatch.setattr(worker.time, 'monotonic', lambda: 11.01)
    probe(); assert len(calls) == 2
    monkeypatch.setattr(worker, 'cpu_seconds', lambda: 1201.)
    with pytest.raises(ValueError): probe()


def test_live_journal_usage_uses_stat_only_and_enforces_new_filename_scope(tmp_path, monkeypatch):
    prefix = tmp_path/'fresh'; worker.create_journal(prefix)
    log = prefix/'batches'/'MCF10A_REGP_58.log'; log.write_bytes(b'fixture'); log.chmod(0o600)
    def no_hash(*args): raise AssertionError('live probe must not hash arrays')
    monkeypatch.setattr(worker, 'digest', no_hash)
    assert worker.journal_stat_usage(prefix) > 0
    unexpected = prefix/'batches'/'MCF10A_REGP_57.log'; unexpected.write_bytes(b'old'); unexpected.chmod(0o600)
    with pytest.raises(ValueError): worker.journal_stat_usage(prefix)


def test_batch_setup_failure_is_preserved_without_retry(tmp_path):
    prefix = tmp_path/'fresh'; worker.create_journal(prefix)
    class Watch:
        @staticmethod
        def supervised(*args, **kwargs): raise OSError('manufactured spawn failure')
        @staticmethod
        def owned_descendants(): return []
    receipt = worker.supervise_batch(Watch, prefix, ['fresh-python'], 'MCF10A_REGP', 58, lambda: None)
    assert receipt['passed'] is False and 'spawn failure' in receipt['supervisor_error']
    observed = json.loads((prefix/'batches'/'MCF10A_REGP_58_supervisor.json').read_text())
    assert observed == receipt
    with pytest.raises(FileExistsError):
        worker.supervise_batch(Watch, prefix, ['fresh-python'], 'MCF10A_REGP', 58, lambda: None)


def test_project_failure_receipt_retains_hard_caps_without_repeating_live_guard(tmp_path):
    output = tmp_path/'summary.json'
    old_root = worker.ROOT
    try:
        worker.ROOT = tmp_path
        plan = {'phase_files': ['summary.json'], 'project_output_caps': {'summary.json': 1000}, 'maximum_code_bytes': 1000}
        worker.write_project(output, {'passed': False, 'failure': 'retained'}, plan)
        assert json.loads(output.read_text())['passed'] is False
        with pytest.raises(FileExistsError): worker.write_project(output, {'passed': False}, plan)
        with pytest.raises(ValueError): worker.write_project(tmp_path/'other.json', {}, plan)
    finally:
        worker.ROOT = old_root


def test_batch_receipt_requires_exact_new_axes_and_the_old_operator_hashes():
    record = {'passed': True, 'protocol_sha256': 'a'*64, 'context': 'MCF10A_REGP', 'offset': 58,
        'completed_axes': list(range(58, 64)), 'all_pins_unchanged_after': True, 'operator_hashes': {'S': 'b'*64}}
    worker.validate_batch_result(record, 'a'*64, 'MCF10A_REGP', 58, {'S': 'b'*64})
    altered = deepcopy(record); altered['completed_axes'] = list(range(56, 64))
    with pytest.raises(ValueError): worker.validate_batch_result(altered, 'a'*64, 'MCF10A_REGP', 58, {'S': 'b'*64})


def test_scientific_contract_stays_identical_and_only_execution_continues():
    old, new = worker.previous().profile_contract(), worker.profile_contract()
    for key in ['contract_sha256', 'event_order', 'request_definition', 'sampled_maximum_definition',
            'objective_scale', 'quality', 'conditions', 'times', 'dry_mass_pg']:
        assert new[key] == old[key]
    assert new['limits']['CPU_seconds'] == 1200 and new['private_journal']['maximum_bytes'] == 8*1024**2
    assert new['journal_contract']['new_endpoint_vectors'] == 44
    assert new['journal_contract']['existing_endpoint_pairs_reused'] == 138


def test_recovered57_requires_primal_eligibility_and_preserves_unavailable_metadata():
    audit = {'translation_reaction': 'task', 'delivery_reaction': 'port'}
    recovered = recovery_fixture(); record = worker.recovered_record(recovered, audit)
    assert record['endpoint']['capacity'] == 1.
    assert record['endpoint']['original_LP_status_available'] is False
    for key, value in [('eligible', False), ('original_endpoint_JSON_absent', False),
            ('original_LP_status_available', True), ('original_objective_scale_available', True),
            ('optimality_claimed', True), ('capacity_from_peak_task_flux', np.nan),
            ('capacity_from_peak_task_flux', 0.), ('task_reaction', 'other')]:
        altered = deepcopy(recovered); altered[key] = value
        with pytest.raises(ValueError): worker.recovered_record(altered, audit)


def test_any_returned_axis_artifact_blocks_repeated_LP_before_constructor(tmp_path):
    prefix = tmp_path/'fresh'; worker.create_journal(prefix)
    worker.require_fresh_batch(prefix, 'MCF10A_REGP', 58)
    existing = prefix/'endpoints'/'MCF10A_REGP_59_zero.npy'; existing.write_bytes(b'partial'); existing.chmod(0o600)
    with pytest.raises(FileExistsError): worker.require_fresh_batch(prefix, 'MCF10A_REGP', 58)
