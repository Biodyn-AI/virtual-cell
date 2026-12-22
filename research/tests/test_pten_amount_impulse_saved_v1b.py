"""Synthetic-only regression for JSON number types at the saved-review boundary."""
import copy
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'pten_additive_review', ROOT/'code_history/review_pten_amount_impulse_saved_v1b.py')
reviewer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reviewer)


def bits(value):
    return struct.pack('<d', value)


def test_original_comparator_red_and_json_roundtrip_adapter_green():
    old = reviewer.load_original()
    function = old['float_bits']; criteria = copy.deepcopy(old['CRITERIA'])
    original = json.loads(json.dumps({'nominal_parameters': {
        'integer': 2, 'negative_integer': -7, 'large_exact': 2**54,
        'fractional_float': 0.125, 'negative_zero': -0.0},
        'passed': True, 'failure': None, 'assessment': {'passed': True}}))
    before = copy.deepcopy(original)
    with pytest.raises(ValueError, match='BINARY64_VALUE'):
        function(original['nominal_parameters']['integer'])
    adapted, names = reviewer.adapt_source(original)
    assert names == ['integer', 'large_exact', 'negative_integer']
    expected = {name: float(value) for name, value in original['nominal_parameters'].items()}
    assert all(function(adapted['nominal_parameters'][name]) == function(value)
               for name, value in expected.items())
    assert original == before and adapted is not original
    assert adapted['nominal_parameters'] is not original['nominal_parameters']
    assert old['float_bits'] is function and old['CRITERIA'] == criteria
    assert hashlib.sha256((ROOT/'code_history/review_pten_amount_impulse_saved_v1.py').read_bytes()).hexdigest() == reviewer.ORIGINAL_SHA
    assert bits(adapted['nominal_parameters']['negative_zero']) == bits(-0.0)
    zero, _ = reviewer.adapt_source({'nominal_parameters': {'zero': 0}})
    assert function(zero['nominal_parameters']['zero']) != function(-0.0)
    roundtrip = json.loads(json.dumps(adapted))
    assert all(bits(roundtrip['nominal_parameters'][name]) == bits(value)
               for name, value in adapted['nominal_parameters'].items())


@pytest.mark.parametrize('value', [True, False, math.nan, math.inf, -math.inf,
                                  2**53+1, -(2**53+1), 10**1000, '1', Fraction(1)])
def test_invalid_or_inexact_number_types_fail_without_mutating_source(value):
    source = {'nominal_parameters': {'synthetic': value}}
    with pytest.raises(ValueError):
        reviewer.adapt_source(source)
    assert source['nominal_parameters']['synthetic'] is value


def test_every_finite_float_bit_pattern_is_preserved_and_partial_absence_stays_absent():
    values = [0.0, -0.0, -3.5, 0.1, float.fromhex('0x0.0000000000001p-1022'),
              float.fromhex('0x1.fffffffffffffp+1023')]
    source = {'nominal_parameters': {str(i): value for i, value in enumerate(values)}}
    adapted, names = reviewer.adapt_source(source)
    assert names == []
    assert all(bits(adapted['nominal_parameters'][str(i)]) == bits(value)
               for i, value in enumerate(values))
    partial = {'passed': False, 'failure': {'code': 'before_parameters'}}
    adapted, names = reviewer.adapt_source(partial)
    assert adapted == partial and 'nominal_parameters' not in adapted and names == []
    with pytest.raises(ValueError):
        reviewer.adapt_source({'nominal_parameters': None})


def test_replay_receives_only_a_deep_copy_and_original_helper_globals_are_untouched():
    original = {'nominal_parameters': {'synthetic': 4}, 'assessment': {'passed': True},
                'raw_identity': {'sha256': 'a'*64}}
    before = copy.deepcopy(original); observed = []
    def replay(source, raw, model, functions, reference, bindings, currencies, evidence, *, q0, volume):
        assert type(source['nominal_parameters']['synthetic']) is float
        assert (raw, model, functions, reference, bindings, currencies, evidence, q0, volume) == (
            b'synthetic', None, {}, {}, {}, {}, {}, 0.0, 1.0)
        source['assessment']['passed'] = False
        observed.append(source)
        return {'complete': True}, {}, Fraction()
    namespace = {'replay_saved': replay, 'immutable_marker': object()}
    identities = {key: id(value) for key, value in namespace.items()}
    audit, receipts, exact_error, names = reviewer.replay_with_copy(
        namespace, original, b'synthetic', None, {}, {}, {}, {}, {}, q0=0.0, volume=1.0)
    assert audit == {'complete': True} and receipts == {} and exact_error == 0
    assert names == ['synthetic'] and original == before and observed[0] is not original
    assert {key: id(value) for key, value in namespace.items()} == identities


def fake_review_project(tmp_path, monkeypatch, scenario):
    """An isolated owned project and API double; no original data are opened."""
    root = tmp_path.resolve(); calls = []
    monkeypatch.setattr(reviewer, 'ROOT', root)
    monkeypatch.setattr(reviewer.os, 'sched_setaffinity', lambda *_: None)
    monkeypatch.setattr(reviewer.resource, 'setrlimit', lambda *_: None)
    monkeypatch.setattr(reviewer.signal, 'signal', lambda *_: None)
    monkeypatch.setattr(reviewer.signal, 'setitimer', lambda *_: None)
    def write(name, value):
        path = root/name; path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value if type(value) is bytes else reviewer.encoded(value)); path.chmod(0o600)
        return path
    raw = b'synthetic-array-container'
    write(reviewer.RAW, raw).parent.chmod(0o700)
    raw_identity = reviewer.identity(reviewer.RAW)
    monkeypatch.setattr(reviewer, 'RAW_IDENTITY', raw_identity)
    source = {'passed': scenario != 'failed_source',
        'failure': {'code': 'synthetic_late_failure'} if scenario == 'failed_source' else None,
        'nominal_parameters': {'synthetic': 2}, 'raw_artifact': {'path': reviewer.RAW, **raw_identity},
        'clipping': False, 'steady_state_claimed': False, 'physiological_prediction_supported': False,
        'parameter_adoption': False, 'continuous_birth_completion_kinetics': False,
        'boundary_or_gross_availability_proven': False, 'new_private_bytes': 0, 'new_HTTP_calls': 0,
        'LP_calls': 0, 'numerical_versions': {'numpy': 'synthetic', 'scipy': 'synthetic'},
        'numerical_module_origins': {n: str(root/'site'/n/'__init__.py') for n in ('numpy', 'scipy')}}
    write(reviewer.ORIGINAL_RESULT, source)
    phase = [reviewer.ORIGINAL_PLAN, reviewer.ORIGINAL_RESULT, reviewer.RAW, 'original_bound.txt']
    phase += ['original_extra_%02d.txt' % i for i in range(15)]
    for name in phase[3:]: write(name, b'original-owned-by-fixture')
    original_plan = {'phase_files': phase, 'input_sha256': {'synthetic_input': 'a'*64},
        'approval_sha256': {'results/pten_amount_impulse_prelaunch_review_v1.json': 'b'*64},
        'metadata_contract_sha256': 'c'*64}
    write(reviewer.ORIGINAL_PLAN, original_plan)
    source.update({'schema': 'pten_amount_impulse_v1_result',
        'protocol_sha256': reviewer.identity(reviewer.ORIGINAL_PLAN)['sha256'],
        'peer_sha256': original_plan['approval_sha256']['results/pten_amount_impulse_prelaunch_review_v1.json'],
        'metadata_contract_sha256': original_plan['metadata_contract_sha256'],
        'input_sha256': original_plan['input_sha256'], 'approval_sha256': original_plan['approval_sha256']})
    if scenario == 'source_binding': source['peer_sha256'] = 'd'*64
    write(reviewer.ORIGINAL_RESULT, source)
    for name in (*reviewer.FIXED, reviewer.SELF, reviewer.TEST, reviewer.NOTE):
        if not (root/name).exists(): write(name, b'synthetic-public-file')
    monkeypatch.setattr(reviewer, 'ORIGINAL_PLAN_SHA', reviewer.identity(reviewer.ORIGINAL_PLAN)['sha256'])
    monkeypatch.setattr(reviewer, 'ORIGINAL_RESULT_SHA', reviewer.identity(reviewer.ORIGINAL_RESULT)['sha256'])
    monkeypatch.setattr(reviewer, 'ORIGINAL_SHA', reviewer.identity(reviewer.ORIGINAL)['sha256'])
    first = {'original_protocol_sha256': reviewer.ORIGINAL_PLAN_SHA,
        'original_result_sha256': reviewer.ORIGINAL_RESULT_SHA, 'original_checker_sha256': reviewer.ORIGINAL_SHA,
        'failure': {'message': 'BINARY64_VALUE'}, 'observed_invocation': {'complete_independent_review_passed': False}}
    write(reviewer.FAILURE, first)
    monkeypatch.setattr(reviewer, 'FAILURE_SHA', reviewer.identity(reviewer.FAILURE)['sha256'])
    policy = {'open_phases': {reviewer.PHASE: {'remaining_bytes': 131072}},
        'reserved_future_output_bytes': 0, 'new_private_caches': {},
        'project_upper_bound_after_remaining': 1, 'maximum_project_path_visible_bytes': 2,
        'minimum_filesystem_free_bytes': 0}
    write(reviewer.POLICY, policy)
    monkeypatch.setattr(reviewer, 'FIXED', {name: reviewer.identity(name)['sha256'] for name in reviewer.FIXED})
    plan = {**reviewer.profile_contract(), 'input_sha256': {
        name: reviewer.identity(name)['sha256'] for name in reviewer.INPUTS}}
    write(reviewer.PLAN, plan); plan_sha = reviewer.identity(reviewer.PLAN)['sha256']
    write(reviewer.PEER, {'passed': True, 'protocol_sha256': plan_sha,
                         'producer_sha256': plan['input_sha256'][reviewer.SELF]})
    peer_sha = reviewer.identity(reviewer.PEER)['sha256']
    reference = {'event': 'PTEN_protein', 'reference': 'synthetic', 'length': 1, 'sequence_sha256': 'a'*64}
    write('models/four_gene_resources_v1.json', {'references': [None, reference]})
    write('results/expression_events_independent_review_v1.json', {'native_model_sha256': 'synthetic',
        'native_4event_source_conformance': {'native_derivatives_bitwise_unchanged': True,
            'event_rates_mol_s': {'PTEN_protein': 0.1}}})
    write('results/pten_pool_audit_v1.json', {'passed': True,
        'source': {'source_and_death_laws': {'vTL102': 'synthetic-law'}, 'cytoplasm_litre': 0.5}})
    write('results/first_coupling_trna_producers.json', {})
    public = {name: reviewer.identity(name)['sha256'] for name in phase if name != reviewer.RAW}
    def authenticate(*arguments):
        calls.append('original_authenticate')
        assert arguments == (original_plan, reviewer.ORIGINAL_PLAN_SHA, reviewer.ORIGINAL_RESULT_SHA)
        for name, checksum in public.items():
            reviewer.require(reviewer.identity(name)['sha256'] == checksum, 'SYNTHETIC_BOUND_INPUT_CHANGED')
        return public
    def original_resources(prelaunch=False, pending=0):
        calls.append(('original_resources', prelaunch, pending))
        reviewer.require(scenario != 'old_phase_cap', 'SYNTHETIC_ORIGINAL_PHASE_CAP')
    def packages(verify=False):
        calls.append('libraries_verified' if verify else 'library_metadata')
        return {n: {'version': 'synthetic', 'site_root': str(root/'site')} for n in ('numpy', 'scipy')}
    helper = {'CRITERIA': {'synthetic': True}}
    model = {'parameters': {'synthetic': 2.0}}
    def replay(copied, *_args, **_kwargs):
        calls.append('replay_copy')
        assert copied is not source and type(copied['nominal_parameters']['synthetic']) is float
        assert reviewer.read(root/reviewer.ORIGINAL_RESULT)['nominal_parameters'] == {'synthetic': 2}
        if scenario == 'mutated_input': write('original_bound.txt', b'altered-fixture-input')
        return {'complete': True, 'numerical_criteria_passed': True,
                'returned_records': 200, 'rate_columns_replayed': 200}, {
            a: {'transaction': {'full_requested_pulse_applied': True}} for a in ('coarse', 'fine')}, Fraction()
    def monitors(*_): calls.append('original_monitors'); return {'synthetic_exit': 'unchanged'}
    fake = {'CRITERIA': {'synthetic': True}, 'encoded': reviewer.encoded,
        'authenticate': authenticate, 'identity': reviewer.identity, 'monitors': monitors,
        'resources': original_resources,
        'packages': packages, 'load_model': lambda: (model, {}, helper, reviewer.encoded(helper['CRITERIA'])),
        'float_bits': bits, 'literal_sources': lambda: ((), (), {}, {}),
        'metadata_contract': lambda: {'reference': reference,
            'q_source': {'native_model_sha256': 'synthetic', 'native_law': 'synthetic-law'}},
        'replay_saved': replay, 'validate_verdict': lambda original, *_: original['passed']}
    monkeypatch.setattr(reviewer, 'load_original', lambda: fake)
    if scenario == 'existing_output': write(reviewer.OUTPUT, b'keep-existing-output')
    return plan_sha, peer_sha, calls, source


@pytest.mark.skipif(sys.platform != 'linux' or os.getuid() != 1000,
                    reason='Manufactured actual-orchestration API targets the registered Linux UID.')
@pytest.mark.parametrize('scenario', ['success', 'failed_source', 'existing_output', 'mutated_input', 'source_binding', 'old_phase_cap'])
def test_manufactured_full_orchestration_preservation_and_failure_gates(tmp_path, monkeypatch, scenario):
    plan_sha, peer_sha, calls, original = fake_review_project(tmp_path, monkeypatch, scenario)
    if scenario != 'success':
        with pytest.raises(ValueError): reviewer.review(plan_sha, peer_sha)
        if scenario == 'existing_output':
            assert (tmp_path/reviewer.OUTPUT).read_bytes() == b'keep-existing-output'
        else: assert not (tmp_path/reviewer.OUTPUT).exists()
    else:
        reviewer.review(plan_sha, peer_sha)
        report = reviewer.read(tmp_path/reviewer.OUTPUT)
        assert report['passed'] is report['original_source_stage_passed'] is True
        assert report['adapted_parameter_names'] == ['synthetic'] and report['new_solver_calls'] == 0
        assert calls.count('original_authenticate') == 2 and calls.count('libraries_verified') == 2
        assert calls.count('original_monitors') == 2 and calls.count('replay_copy') == 1
        assert calls.count(('original_resources', True, 0)) == 1
        assert calls.count(('original_resources', False, 0)) == 1
    assert reviewer.read(tmp_path/reviewer.ORIGINAL_RESULT) == original
