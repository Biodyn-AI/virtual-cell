"""Manufactured80-owner accounting/endpoint fixtures; no production LP/model."""
from copy import deepcopy
import builtins
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location('cytoplasmic_resources', ROOT/'scripts/run_cytoplasmic_resources_v1.py')
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


def test_eighty_requests_convert_once_without_rna_length_scaling():
    rates = np.arange(80, dtype=float)*1e-20
    expected = rates*3.6e16
    assert np.array_equal(worker.requests(rates), expected)
    for bad in [rates[:-1], rates.reshape(8, 10), np.full(80, -1.), np.full(80, np.nan)]:
        with pytest.raises(ValueError):
            worker.requests(bad)
    assert worker.objective_scale({'kind': 'RNA', 'length': 14612}) == 14612
    assert worker.objective_scale({'kind': 'protein', 'length': 4000}) == 1


def test_reference_intake_preserves_first_eight_and_appends_exact_36_pairs():
    contract = worker.contracts()
    parent = worker.legacy().accepted_references()
    assert contract['references'][:8] == parent
    assert len(contract['events']) == len(contract['references']) == 80
    assert [r['event'] for r in contract['references']] == [e['name'] for e in contract['events']]
    assert contract['events'][:8] == worker.OLD_EVENTS
    assert len({r['event'] for r in contract['references']}) == 80
    for r in contract['references']:
        assert sum(r['counts'].values()) == r['length']
    changed = deepcopy(contract['references']); changed[0]['counts']['A'] += 1
    assert changed[0] != parent[0] == contract['references'][0]


def synthetic_certificate(n=80):
    # Each endpoint consumes one common import and owns one token/drain pair.
    from vhcell.joint_resources import prepare_joint_certificate
    matrix = np.zeros((n+1, 2*n+1))
    for i in range(n):
        matrix[i, i] = 1; matrix[i, n+i] = -1; matrix[n, i] = -1
    matrix[n, -1] = 1
    matrix = csr_matrix(matrix); bounds = np.array([[0., 100.]]*(2*n+1))
    ids = [f'v{i}' for i in range(2*n+1)]; endpoints = []
    for i in range(n):
        peak = np.zeros(2*n+1); peak[[i, n+i, -1]] = 1
        endpoints.append({'capacity': 1., 'certificate_status': 'numerical_endpoint_certificate',
            'translation_reaction': ids[i], 'delivery_reaction': ids[n+i],
            '_reaction_ids': ids, '_stoichiometry': matrix,
            '_zero_fluxes': np.zeros(2*n+1), '_capacity_fluxes': peak})
    return prepare_joint_certificate(endpoints, matrix, bounds), endpoints, matrix, bounds


def test_joint_witnesses_are142_and_max_is_only_sampled():
    certificate, _, _, _ = synthetic_certificate()
    rates = np.full((6, 10, 80), .001)
    rates[2, 4, 5] = .002
    maximum = rates.max(axis=(0, 1))
    report = worker.admissions(certificate, rates, maximum)
    assert report['passed'] and report['witnesses'] == 142
    assert report['request_scope'] == 'Sixty retained snapshot requests and their componentwise sampled maximum; no continuous ceiling.'
    assert np.allclose(report['sampled_maximum_weights'], maximum)
    with pytest.raises(ValueError):
        worker.admissions(certificate, rates, maximum*.9)
    with pytest.raises(ValueError):
        worker.admissions(certificate, rates, np.full(79, .002))


def test_common_certificate_rejects_hidden_births_in_other79_axes():
    from vhcell.joint_resources import prepare_joint_certificate
    _, endpoints, matrix, bounds = synthetic_certificate()
    endpoints[0]['_capacity_fluxes'][79] = 1e-30
    with pytest.raises(ValueError):
        prepare_joint_certificate(endpoints, matrix, bounds)


def test_pure_axis_sets_other79_pairs_zero_and_restores_on_exception():
    class Reaction:
        def __init__(self, name): self.id = name; self.bounds = (0., 1000.)
    class Reactions(list):
        def get_by_id(self, name): return next(r for r in self if r.id == name)
    class Union:
        def __init__(self): self.reactions = Reactions(Reaction(f'{k}{i}') for i in range(80) for k in ['t', 'd'])
        def __enter__(self): self.saved = [r.bounds for r in self.reactions]; return self
        def __exit__(self, *args):
            for r, bounds in zip(self.reactions, self.saved): r.bounds = bounds
    union = Union(); audits = [dict(translation_reaction=f't{i}', delivery_reaction=f'd{i}') for i in range(80)]
    original = [r.bounds for r in union.reactions]
    def capacity(model, audit, *, objective_scale, compute_upper_bound):
        assert model is union and audit is audits[77] and objective_scale == 8428 and compute_upper_bound is False
        for i, a in enumerate(audits):
            for key in ('translation_reaction', 'delivery_reaction'):
                assert model.reactions.get_by_id(a[key]).bounds == ((0., 1000.) if i == 77 else (0, 0))
        return {'capacity': 1.}
    assert worker.pure_endpoint(union, audits, 77, 8428, capacity) == {'capacity': 1.}
    assert [r.bounds for r in union.reactions] == original
    def failed(*args, **kwargs): raise RuntimeError('manufactured endpoint error')
    with pytest.raises(RuntimeError): worker.pure_endpoint(union, audits, 5, 1, failed)
    assert [r.bounds for r in union.reactions] == original


def test_private_budget_covers_all320_vectors_plus164_metadata_and_derived_array():
    report = worker.journal_budget([12908, 6822])
    assert report['returned_endpoint_vectors'] == 320
    assert report['endpoint_vector_bytes'] == 160*((128+8*12908)+(128+8*6822))
    assert report['derived_demand_bytes'] == 128+6*10*80*8
    assert report['metadata_files'] == 164
    assert report['total_upper_bytes'] < 32*1024**2
    with pytest.raises(ValueError): worker.journal_budget([65535, 65535])


@pytest.mark.parametrize('failure', ['normal', 'nonfinite', 'shape', 'dtype'])
def test_exposed_endpoints_are_losslessly_saved_before_caller_assessment(tmp_path, failure):
    prefix = tmp_path/'journal'; prefix.mkdir(mode=0o700)
    endpoint = {'capacity': 1., 'certificate_status': 'numerical_endpoint_certificate',
        '_zero_fluxes': np.zeros(5), '_capacity_fluxes': np.ones(5)}
    if failure == 'nonfinite': endpoint['_capacity_fluxes'][2] = np.nan
    if failure == 'shape': endpoint['_capacity_fluxes'] = np.ones((1, 5))
    if failure == 'dtype': endpoint['_capacity_fluxes'] = np.ones(5, dtype=np.float32)
    worker.save_endpoint(prefix, worker.CONTEXTS[0], 79, endpoint)
    for kind, key in [('zero', '_zero_fluxes'), ('peak', '_capacity_fluxes')]:
        saved = np.load(prefix/f'{worker.CONTEXTS[0]}_79_{kind}.npy', allow_pickle=False)
        assert saved.dtype == endpoint[key].dtype and np.array_equal(saved, endpoint[key], equal_nan=True)
    if failure == 'normal': worker.validate_endpoint(endpoint, 5)
    else:
        with pytest.raises(ValueError): worker.validate_endpoint(endpoint, 5)


def test_derived_demand_and_proof_are_saved_before_a_model_loader(tmp_path):
    prefix = tmp_path/'journal'; prefix.mkdir(mode=0o700)
    demands = np.zeros((6, 10, 80), dtype='<f8')
    intake = {'derived_rates': demands, 'proof': {'proved': True}, 'derivation': {'passed': True},
        'raw_rate_SHA256_by_case': dict.fromkeys(worker.CONDITIONS, 'a'*64),
        'derived_rate_SHA256_by_case': dict.fromkeys(worker.CONDITIONS, 'b'*64),
        'source_inventory': {'files': {}}, 'snapshot_inventory': {'files': {}}}
    worker.save_demands(prefix, intake, 'c'*64)
    assert np.array_equal(np.load(prefix/'derived_demands_mol_s.npy', allow_pickle=False), demands)
    metadata = json.loads((prefix/'demand_provenance.json').read_text())
    assert metadata['proof'] == intake['proof'] and metadata['derivation'] == intake['derivation']


def test_phase_schema_and_dependencies_reject_before_intake(monkeypatch):
    def forbidden(*args, **kwargs): raise AssertionError('No source intake while validating plan')
    monkeypatch.setattr(worker, 'intake', forbidden)
    plan = {**worker.profile_contract(), 'status': 'DRAFT',
        'input_sha256': dict.fromkeys(worker.INPUTS, 'a'*64),
        'approval_sha256': {}, 'phase_files': ['runs/cytoplasmic_resources_v1/manifest.json',
            'runs/cytoplasmic_resources_v1/summary.json']}
    worker.require_plan(plan, frozen=False)
    with pytest.raises(ValueError): worker.require_plan(plan)
    plan['status'] = 'FROZEN'; plan['approval_sha256'] = dict.fromkeys(worker.APPROVALS, 'b'*64)
    worker.require_plan(plan)
    for key, value in [('schema', 'four_gene_resources_v1'), ('maximum_code_bytes', 163840),
                       ('run_directory', 'runs/elsewhere')]:
        bad = deepcopy(plan); bad[key] = value
        with pytest.raises(ValueError): worker.require_plan(bad)
    bad = deepcopy(plan); bad['input_sha256'].pop(next(iter(bad['input_sha256'])))
    with pytest.raises(ValueError): worker.require_plan(bad)


def test_failure_receipt_survives_failed_live_resource_probe(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, 'ROOT', tmp_path)
    def unavailable(*args, **kwargs): raise RuntimeError('memory floor')
    monkeypatch.setattr(worker, 'resources', unavailable)
    plan = {'phase_files': ['summary.json'], 'maximum_code_bytes': 524288,
        'project_output_caps': {'summary.json': 196608}}
    worker.write_project(tmp_path/'summary.json', {'passed': False, 'failure': 'memory floor'}, plan)
    assert json.loads((tmp_path/'summary.json').read_text())['passed'] is False


def test_selected_rate_hash_is_order_and_bit_sensitive():
    rates = np.zeros((6, 10, 80), dtype='<f8')
    hashes = {name: hashlib.sha256(row.tobytes()).hexdigest() for name, row in zip(worker.CONDITIONS, rates)}
    worker.verify_rate_hashes(rates, hashes)
    rates[1, 3, 5] = np.nextafter(0., 1.)
    with pytest.raises(ValueError): worker.verify_rate_hashes(rates, hashes)


def test_direct_input_is_hashed_before_following_inherited_json(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, 'ROOT', tmp_path)
    monkeypatch.setattr(worker, 'FIXED_PINS', {})
    (tmp_path/'untrusted.json').write_text('changed bytes')
    def forbidden(): raise AssertionError('Inherited metadata must not be parsed yet')
    monkeypatch.setattr(worker, 'inherited_pins', forbidden)
    with pytest.raises(ValueError, match='direct pinned input'):
        worker.authenticate({'input_sha256': {'untrusted.json': '0'*64}})


def test_run_preserves_demands_and_proof_before_any_production_import(tmp_path, monkeypatch):
    accepted = worker.legacy()
    monkeypatch.setattr(worker, 'legacy', lambda: accepted)
    monkeypatch.setattr(worker, 'ROOT', tmp_path)
    private = tmp_path/'private'; monkeypatch.setattr(worker, 'PRIVATE', private)
    (tmp_path/'runs').mkdir()
    plan = {'phase_files': [worker.RUN_DIRECTORY+'/manifest.json', worker.RUN_DIRECTORY+'/summary.json'],
        'maximum_code_bytes': 524288, 'project_output_caps': {'manifest.json': 16384, 'summary.json': 196608},
        'input_sha256': {}, 'approval_sha256': {}, 'contract_sha256': 'c'*64, 'request_definition': 'manufactured'}
    path = tmp_path/'frozen.json'; path.write_text(json.dumps(plan))
    refs = [{'event': 'test'+str(i), 'kind': 'protein', 'length': 2, 'counts': {'A': 2},
             'reference': 'synthetic', 'sequence_sha256': 'a'*64} for i in range(80)]
    selected = {'references': refs, 'derived_rates': np.zeros((6, 10, 80)),
        'observed_max': np.zeros(80), 'proof': {'proved': True}, 'derivation': {'passed': True},
        'raw_rate_SHA256_by_case': dict.fromkeys(worker.CONDITIONS, 'a'*64),
        'derived_rate_SHA256_by_case': dict.fromkeys(worker.CONDITIONS, 'b'*64),
        'source_inventory': {}, 'snapshot_inventory': {}}
    monkeypatch.setattr(worker, 'require_plan', lambda *args, **kwargs: None)
    monkeypatch.setattr(worker, 'authenticate', lambda *args, **kwargs: None)
    monkeypatch.setattr(worker, 'resources', lambda *args, **kwargs: {})
    monkeypatch.setattr(worker, 'intake', lambda plan: selected)
    original_import = builtins.__import__; checked = []
    def forbid_model_import(name, *args, **kwargs):
        if name == 'cobra.util.array':
            assert np.array_equal(np.load(private/'derived_demands_mol_s.npy', allow_pickle=False), selected['derived_rates'])
            assert json.loads((private/'demand_provenance.json').read_text())['proof'] == selected['proof']
            assert (private/'manifest.json').is_file()
            checked.append(name)
            raise RuntimeError('manufactured stop before production import')
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', forbid_model_import)
    assert worker.run(str(path), worker.digest(path)) == 1
    assert checked == ['cobra.util.array']
    summary = json.loads((tmp_path/worker.RUN_DIRECTORY/'summary.json').read_text())
    assert summary['passed'] is False and summary['failure']['type'] == 'RuntimeError'


def test_unpreservable_numeric_size_or_object_return_fails_explicitly(tmp_path, monkeypatch):
    prefix = tmp_path/'journal'; prefix.mkdir(mode=0o700)
    monkeypatch.setattr(worker, 'JOURNAL_CAP', 8192)
    for a in [np.ones(2048), np.array([object()], dtype=object)]:
        with pytest.raises(ValueError, match='cannot be preserved'):
            worker.save_array(prefix, 'derived_demands_mol_s.npy', a)
    assert list(prefix.iterdir()) == []
