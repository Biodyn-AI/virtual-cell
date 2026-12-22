"""V2 batching/operator/lifetime controls with synthetic numeric returns only."""
import builtins
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.sparse import csr_matrix

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location('cyto_resources_v2', ROOT/'scripts/run_cytoplasmic_resources_v2.py')
worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)


def test_twenty_fixed_eight_axis_batches_cover_every_axis_once_per_context():
    batches = worker.batches()
    assert len(batches) == 20
    for context in worker.CONTEXTS:
        group = [b for b in batches if b['context'] == context]
        assert [b['offset'] for b in group] == list(range(0, 80, 8))
        assert [i for b in group for i in range(b['offset'], b['offset']+8)] == list(range(80))
    for offset in [-1, 1, 79, 80]:
        with pytest.raises(ValueError): worker.validate_batch(worker.CONTEXTS[0], offset)


def test_fresh_child_command_reexecutes_python_double_B_no_fork():
    command = worker.batch_command('models/pinned.json', 'a'*64, worker.CONTEXTS[0], 8)
    assert command == [str(worker.ROOT/'.venv/bin/python'), '-B', str(worker.ROOT/'scripts/run_python.py'),
        '-B', str(worker.ROOT/'scripts/run_cytoplasmic_resources_v2.py'), '--run', 'models/pinned.json',
        '--sha256', 'a'*64, '--axis-batch', worker.CONTEXTS[0], '--offset', '8']


def operator_fixture():
    matrix = csr_matrix(np.array([[1., -1., 0.], [0., 1., -1.]]))
    bounds = np.array([[0., 10.]]*3)
    ids, metabolites = ['in', 'task', 'port'], ['substrate', 'token']
    audits = [{'translation_reaction': 'task', 'delivery_reaction': 'port'}]
    return matrix, bounds, ids, metabolites, audits


def test_operator_saved_once_and_later_batches_require_exact_numeric_identity(tmp_path):
    prefix = tmp_path/'private'; worker.create_journal(prefix)
    matrix, bounds, ids, metabolites, audits = operator_fixture()
    meta = worker.operator_metadata(matrix, bounds, ids, metabolites, audits)
    worker.store_operator(prefix, worker.CONTEXTS[0], 0, matrix, bounds, meta)
    before = worker.journal_inventory(prefix)
    loaded = worker.load_operator(prefix, worker.CONTEXTS[0])
    assert (loaded['matrix'] != matrix).nnz == 0 and np.array_equal(loaded['bounds'], bounds)
    assert loaded['metadata'] == meta
    worker.store_operator(prefix, worker.CONTEXTS[0], 8, matrix, bounds, meta)
    assert worker.journal_inventory(prefix) == before
    for field in ['bounds_sha256', 'reaction_order_sha256', 'CSR_sha256', 'audits_sha256']:
        bad = deepcopy(meta); bad['hashes'][field] = '0'*64
        with pytest.raises(ValueError): worker.store_operator(prefix, worker.CONTEXTS[0], 16, matrix, bounds, bad)
    with pytest.raises(FileExistsError): worker.store_operator(prefix, worker.CONTEXTS[0], 0, matrix, bounds, meta)


def test_operator_npz_contains_only_explicit_numeric_arrays(tmp_path):
    prefix = tmp_path/'private'; worker.create_journal(prefix)
    matrix, bounds, ids, metabolites, audits = operator_fixture()
    worker.store_operator(prefix, worker.CONTEXTS[0], 0, matrix, bounds,
        worker.operator_metadata(matrix, bounds, ids, metabolites, audits))
    with np.load(prefix/'operators'/f'{worker.CONTEXTS[0]}_csr.npz', allow_pickle=False) as arrays:
        assert set(arrays.files) == {'data', 'indices', 'indptr', 'shape'}
        assert all(arrays[k].dtype.kind in 'iuf' for k in arrays.files)


def test_later_batch_cannot_hide_changed_numeric_operator_behind_stale_metadata(tmp_path):
    prefix = tmp_path/'private'; worker.create_journal(prefix)
    matrix, bounds, ids, metabolites, audits = operator_fixture()
    meta = worker.operator_metadata(matrix, bounds, ids, metabolites, audits)
    worker.store_operator(prefix, worker.CONTEXTS[0], 0, matrix, bounds, meta)
    changed = matrix.copy(); changed.data[0] += 1
    with pytest.raises(ValueError): worker.store_operator(prefix, worker.CONTEXTS[0], 8, changed, bounds, meta)


def test_saved_demand_grid_must_match_original_filehash_and_in_memory_bits(tmp_path):
    prefix = tmp_path/'private'; worker.create_journal(prefix)
    expected = np.zeros((6, 10, 80), dtype='<f8')
    path = prefix/'endpoints'/'derived_demands_mol_s.npy'
    np.save(path, expected, allow_pickle=False); path.chmod(0o600)
    checksum = worker.digest(path)
    assert np.array_equal(worker.load_demands(prefix, checksum, expected), expected)
    changed = expected.copy(); changed[1, 3, 4] = 1e-20
    with pytest.raises(ValueError): worker.load_demands(prefix, checksum, changed)
    np.save(path, changed, allow_pickle=False)
    with pytest.raises(ValueError): worker.load_demands(prefix, checksum, expected)


def test_two_numeric_fresh_children_exit_with_no_owned_descendants(tmp_path):
    prefix = tmp_path/'private'; worker.create_journal(prefix)
    watchdog = worker.load(worker.ROOT/'scripts/supervise_lm_payloads.py', 'synthetic_fresh_batch_watchdog')
    script = 'import os; assert "cohort" not in globals(); cohort=bytearray(2097152); print(os.getpid(),flush=True)'
    pids = []
    for offset in (0, 8):
        r = worker.supervise_batch(watchdog, prefix, [sys.executable, '-B', '-c', script],
            worker.CONTEXTS[0], offset, lambda: None)
        assert r['passed'] and r['owned_descendants_remaining_at_exit'] == []
        pids.append(int((prefix/'batches'/f'{worker.CONTEXTS[0]}_{offset}.log').read_text().strip()))
    assert len(set(pids)) == 2


def test_child_spawner_preserves_setup_failure_and_stops_fixed_sequence(tmp_path):
    prefix = tmp_path/'private'; worker.create_journal(prefix)
    class Watchdog:
        @staticmethod
        def supervised(*args, **kwargs): raise OSError('manufactured spawn failure')
        @staticmethod
        def owned_descendants(): return []
    result = worker.supervise_batch(Watchdog, prefix, ['fresh-python'], worker.CONTEXTS[0], 0, lambda: None)
    assert result['passed'] is False and 'spawn failure' in result['supervisor_error']
    saved = json.loads((prefix/'batches'/f'{worker.CONTEXTS[0]}_0_supervisor.json').read_text())
    assert saved['passed'] is False


def test_reconstruction_uses_shared_numeric_operator_and_all_exposed_vectors(tmp_path):
    prefix = tmp_path/'private'; worker.create_journal(prefix)
    matrix, bounds, ids, metabolites, audits = operator_fixture()
    context = worker.CONTEXTS[0]
    worker.store_operator(prefix, context, 0, matrix, bounds,
        worker.operator_metadata(matrix, bounds, ids, metabolites, audits))
    endpoint = {'capacity': 1., 'certificate_status': 'numerical_endpoint_certificate',
        'translation_reaction': 'task', 'delivery_reaction': 'port', '_zero_fluxes': np.zeros(3),
        '_capacity_fluxes': np.ones(3)}
    worker.previous().save_endpoint(prefix/'endpoints', context, 0, endpoint)
    loaded = worker.load_operator(prefix, context)
    rebuilt = worker.reconstruct_endpoints(prefix, context, loaded, owners=1)
    assert rebuilt[0]['_stoichiometry'] is loaded['matrix']
    assert rebuilt[0]['_reaction_ids'] == ids
    assert np.array_equal(rebuilt[0]['_capacity_fluxes'], endpoint['_capacity_fluxes'])
    (prefix/'endpoints'/f'{context}_0_peak.npy').write_bytes(b'malformed retained bytes')
    with pytest.raises(ValueError): worker.reconstruct_endpoints(prefix, context, loaded, owners=1)


def test_parent_rejects_endpoint_owner_remapping_even_with_feasible_array(tmp_path):
    prefix = tmp_path/'private'; worker.create_journal(prefix)
    matrix, bounds, ids, metabolites, audits = operator_fixture()
    context = worker.CONTEXTS[0]
    worker.store_operator(prefix, context, 0, matrix, bounds,
        worker.operator_metadata(matrix, bounds, ids, metabolites, audits))
    endpoint = {'capacity': 1., 'certificate_status': 'numerical_endpoint_certificate',
        'translation_reaction': 'in', 'delivery_reaction': 'port', '_zero_fluxes': np.zeros(3),
        '_capacity_fluxes': np.ones(3)}
    worker.previous().save_endpoint(prefix/'endpoints', context, 0, endpoint)
    with pytest.raises(ValueError):
        worker.reconstruct_endpoints(prefix, context, worker.load_operator(prefix, context), owners=1)


def test_child_receipt_binds_batch_coordinates_and_common_operator():
    record = {'passed': True, 'protocol_sha256': 'a'*64, 'context': worker.CONTEXTS[0], 'offset': 8,
        'completed_axes': list(range(8, 16)), 'all_pins_unchanged_after': True,
        'operator_hashes': {'CSR_sha256': 'b'*64}}
    worker.validate_batch_result(record, 'a'*64, worker.CONTEXTS[0], 8, record['operator_hashes'])
    for key, value in [('context', worker.CONTEXTS[1]), ('offset', 16), ('all_pins_unchanged_after', False),
                       ('completed_axes', list(range(16, 24))), ('operator_hashes', {'CSR_sha256': 'c'*64})]:
        changed = deepcopy(record); changed[key] = value
        with pytest.raises(ValueError):
            worker.validate_batch_result(changed, 'a'*64, worker.CONTEXTS[0], 8, record['operator_hashes'])


def test_v2_contract_retains_scientific_contract_but_changes_execution_only():
    old = worker.previous().profile_contract(); new = worker.profile_contract()
    for key in ['contract_sha256', 'event_order', 'request_definition', 'sampled_maximum_definition',
                'objective_scale', 'quality', 'conditions', 'times', 'dry_mass_pg']:
        assert new[key] == old[key]
    assert new['schema'] == 'cytoplasmic_resources_v2'
    assert new['private_journal']['maximum_bytes'] == 64*1024**2
    assert new['parent_native_models_constructed'] == 0


def test_parent_demand_storage_is_cobra_free_and_precedes_child_spawn(tmp_path, monkeypatch):
    previous = worker.previous()
    prefix = tmp_path/'private'; worker.create_journal(prefix)
    selected = {'derived_rates': np.zeros((6, 10, 80)), 'proof': {'passed': True},
        'derivation': {'passed': True}, 'raw_rate_SHA256_by_case': {},
        'derived_rate_SHA256_by_case': {}, 'source_inventory': {}, 'snapshot_inventory': {}}
    original = builtins.__import__
    def blocked(name, *args, **kwargs):
        if name == 'cobra' or name.startswith('cobra.'):
            raise AssertionError('Parent storage must not construct or need a model')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', blocked)
    previous.save_demands(prefix/'endpoints', selected, 'a'*64)
    assert np.array_equal(np.load(prefix/'endpoints'/'derived_demands_mol_s.npy', allow_pickle=False), selected['derived_rates'])


def test_budget_does_not_assume_compression_or_delete_older_evidence():
    budget = worker.journal_budget()
    assert budget['endpoint_group_cap'] == 32*1024**2
    assert budget['operator_group_cap'] == 16*1024**2
    assert budget['batch_group_cap'] == 4*1024**2
    assert budget['total_upper_bytes'] < 64*1024**2


def test_new_schema_and_approval_contract_are_required():
    plan = {**worker.profile_contract(), 'status': 'DRAFT',
        'input_sha256': dict.fromkeys(worker.INPUTS, 'a'*64), 'approval_sha256': {},
        'phase_files': [worker.RUN_DIRECTORY+'/manifest.json', worker.RUN_DIRECTORY+'/summary.json']}
    worker.require_plan(plan, frozen=False)
    with pytest.raises(ValueError): worker.require_plan(plan)
    plan['status'] = 'FROZEN'; plan['approval_sha256'] = dict.fromkeys(worker.APPROVALS, 'b'*64)
    worker.require_plan(plan)
    bad = deepcopy(plan); bad['schema'] = 'cytoplasmic_resources_v1'
    with pytest.raises(ValueError): worker.require_plan(bad)
