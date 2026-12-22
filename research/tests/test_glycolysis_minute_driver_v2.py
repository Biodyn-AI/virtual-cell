"""Manufactured V2 wrapper tests; never read either trajectory or solve kinetics."""
import copy
import ast
import hashlib
import importlib.util
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('manufactured_glycolysis_v2',
    ROOT / 'scripts/run_glycolysis_minute_reference_v2.py')
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)


def runtime():
    path = ROOT / 'scripts/run_glycolysis_minute_reference_v1.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == driver.OLD_RUNNER_SHA
    return runpy.run_path(str(path), run_name='manufactured_immutable_v1_runtime')


def history_records():
    raw = {'path': driver.OLD_RAW, 'bytes': 50760,
        'sha256': 'd00bb85b0def8526c764bd3679f8729cce5e2d4635a4359c89f03adccbb76ee4'}
    source = {'passed': False, 'failure': {'message': 'NUMERICAL_CRITERIA'},
        'assessment': {'passed': False}, 'raw_artifact': raw}
    review = {'passed': True, 'source_stage_passed': False, 'complete_protocol_replayed': True,
        'numerical_criteria_passed': False, 'result_sha256': driver.FIXED_PINS[driver.OLD_RESULT],
        'published_state_columns': 200, 'published_rate_columns': 200, 'raw_sha256': raw['sha256']}
    closure = {'preservation_passed': True, 'source_stage_passed': False,
        'independent_replay_passed': True, 'complete_protocol_replayed': True,
        'numerical_criteria_passed': False, 'entries': {driver.OLD_RAW: {key: raw[key] for key in ('bytes', 'sha256')}}}
    return source, review, closure


def test_history_requires_real_failure_and_retains_opaque_raw_identity():
    source, review, closure = history_records()
    history = driver.history_verdict(source, review, closure)
    assert history['source_stage_passed'] is False
    assert history['complete_protocol_replayed'] is True
    assert history['raw_trajectory_opened'] is False
    assert history['warm_start_from_V1'] is False
    for record, field, value in ((source, 'passed', True), (review, 'numerical_criteria_passed', True),
            (closure, 'preservation_passed', False)):
        modified = [copy.deepcopy(x) for x in (source, review, closure)]
        modified[(source, review, closure).index(record)][field] = value
        with pytest.raises(ValueError): driver.history_verdict(*modified)
    closure['entries'][driver.OLD_RAW]['sha256'] = '0' * 64
    with pytest.raises(ValueError): driver.history_verdict(source, review, closure)


def test_only_tolerances_change_and_old_globals_remain_immutable(tmp_path):
    held = runtime()
    before = driver.encoded({key: held[key] for key in ('PROTOCOL', 'CRITERIA', 'LIMITS', 'PHASE_FILES')})
    driver.guard_helpers(held)
    assert driver.PROTOCOL['tolerances']['coarse'] == held['PROTOCOL']['tolerances']['fine']
    assert driver.PROTOCOL['tolerances']['fine'] == {'rtol': 1e-12, 'atol': 1e-15}
    for key in driver.PROTOCOL.keys() - {'tolerances'}:
        assert driver.PROTOCOL[key] == held['PROTOCOL'][key]
    core = SimpleNamespace(STATE_NAMES=('X', 'Y'), RATE_NAMES=('flow',),
        nominal_parameters=lambda: {'ATPase_Vmax': 1.},
        nominal_initial_state=lambda: {'X': 1., 'Y': 2.},
        rhs_minutes=lambda state, parameters: {'X': 0., 'Y': 0.},
        rates=lambda state, parameters: {'flow': 0.})
    calls = []
    def fake_solver(function, interval, initial, **kwargs):
        calls.append((kwargs['rtol'], kwargs['atol'], kwargs['first_step'], initial.copy()))
        states = np.repeat(initial[:, None], len(kwargs['t_eval']), axis=1)
        return SimpleNamespace(y=states, t=kwargs['t_eval'], success=True,
            message='manufactured', nfev=1, njev=0, nlu=0)
    journal = held['ArrayJournal'](np, tmp_path / 'raw.npz')
    report = {'segments': []}
    trajectories, initial, parameters = driver.execute(np, fake_solver, core, journal, report, runtime=held)
    assert [(x[0], x[1]) for x in calls] == [(1e-10, 1e-13)] * 3 + [(1e-12, 1e-15)] * 3
    assert all(x[2] == 1e-8 for x in calls)
    assert sum(x.shape[1] for x in trajectories.values()) == 200
    assert len(report['segments']) == 6
    for accuracy in ('coarse', 'fine'):
        for branch in ('control', 'step'):
            assert np.array_equal(trajectories[accuracy + '_' + branch][:, 0],
                trajectories[accuracy + '_baseline'][:, -1])
    assert driver.encoded({key: held[key] for key in ('PROTOCOL', 'CRITERIA', 'LIMITS', 'PHASE_FILES')}) == before


def test_helper_constant_guard_rejects_scientific_changes():
    held = runtime()
    for key in ('CRITERIA', 'LIMITS', 'PROTOCOL'):
        altered = dict(held)
        altered[key] = copy.deepcopy(held[key])
        if key == 'PROTOCOL': altered[key]['first_step_minutes'] = 1e-7
        elif key == 'CRITERIA': altered[key]['state_relative'] = 1e-3
        else: altered[key]['RSS_bytes'] *= 2
        with pytest.raises(ValueError): driver.guard_helpers(altered)


def test_partial_return_and_rate_prefix_remain_durable(tmp_path):
    held = runtime()
    def rates(state, parameters):
        if state['X'] < 0: raise ValueError('manufactured negative state')
        return {'flow': state['X']}
    core = SimpleNamespace(STATE_NAMES=('X',), RATE_NAMES=('flow',), rates=rates)
    returned = SimpleNamespace(y=np.array([[1., -1.]]), t=np.array([0., 1.]),
        success=False, message='manufactured partial', nfev=1, njev=0, nlu=0)
    journal = held['ArrayJournal'](np, tmp_path / 'raw.npz')
    with pytest.raises(ValueError):
        held['solve_segment'](np, lambda *a, **kw: returned, core, [1.], {}, 'partial',
            np.array([0., 1.]), driver.PROTOCOL['tolerances']['coarse'], journal, [])
    with np.load(journal.path, allow_pickle=False) as saved:
        assert saved['partial_states'][0, 1] == -1
        assert saved['partial_rates'].shape == (1, 1)


def test_whole_launch_deadline_and_v2_namespace():
    result = {'passed': True}
    driver.finalize_launch_wall(result, 10., now=130.)
    assert result['passed'] is False
    assert result['whole_wall_failure']['code'] == 'WHOLE_LAUNCH_WALL'
    assert len(driver.INPUTS) == 21
    assert len(driver.PHASE_FILES) == 16
    assert driver.OLD_RAW not in driver.PHASE_FILES
    assert all('_v2' in name.lower() or '/raw.npz' in name for name in driver.PHASE_FILES)
    assert driver.CORE not in driver.AUTHOR_FILES


def test_static_contract_retains_all_old_scientific_expressions():
    def fields(path):
        function = next(node for node in ast.parse(path.read_text()).body
            if isinstance(node, ast.FunctionDef) and node.name == 'contracts')
        mapping = next(node.value for node in function.body if isinstance(node, ast.Return))
        return {key.value: value for key, value in zip(mapping.keys, mapping.values)}
    old = fields(ROOT / driver.OLD_RUNNER)
    new = fields(ROOT / driver.SELF)
    assert new.keys() - old.keys() == {'prior_failed_V1'}
    assert old.keys() - new.keys() == set()
    for key in ('state_order', 'rate_order', 'nominal_parameters', 'nominal_initial_state',
            'stoichiometry', 'concentrations', 'rates', 'direct_capacities', 'seconds_wrapper',
            'protocol', 'criteria', 'steady_state_assumed', 'MCF10A_transfer',
            'reporter_calibration', 'birth_demand_join', 'clipping'):
        assert ast.dump(old[key]) == ast.dump(new[key])


def test_public_history_never_requests_old_raw_metadata(monkeypatch):
    source, review, closure = history_records()
    protocol_sha = '1' * 64
    source['protocol_sha256'] = review['protocol_sha256'] = protocol_sha
    review['monitor_sha256'] = {}
    review['producer_sha256'] = '2' * 64
    old_plan = {'status': 'FROZEN', 'input_sha256': {
        'code_history/review_glycolysis_minute_saved_v1.py': '2' * 64}, 'approval_sha256': {}}
    records = {driver.OLD_RESULT: source, driver.OLD_REVIEW: review,
        driver.OLD_CLOSURE: closure, driver.OLD_PLAN: old_plan}
    touched = []
    def public_identity(name, *args):
        assert name != driver.OLD_RAW
        touched.append(name)
    monkeypatch.setattr(driver, 'public_identity', public_identity)
    monkeypatch.setattr(driver, 'read', lambda path: records[str(Path(path).relative_to(ROOT))])
    monkeypatch.setattr(driver, 'digest', lambda path: protocol_sha)
    assert driver.history_evidence()['raw_trajectory_opened'] is False
    assert driver.OLD_RAW not in touched


def test_resource_inventory_counts_sealed_old_raw_without_stat_open_or_hash(tmp_path, monkeypatch):
    closed = tmp_path / driver.OLD_RAW
    closed.parent.mkdir(parents=True)
    closed.write_bytes(b'opaque manufactured bytes')
    (tmp_path / 'allowed.txt').write_bytes(b'ab')
    original_stat = Path.stat
    original_open = Path.open
    def checked_stat(path, *args, **kwargs):
        assert path != closed, 'old RAW metadata touched'
        return original_stat(path, *args, **kwargs)
    def checked_open(path, *args, **kwargs):
        assert path != closed, 'old RAW opened'
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(driver, 'ROOT', tmp_path)
    monkeypatch.setattr(Path, 'stat', checked_stat)
    monkeypatch.setattr(Path, 'open', checked_open)
    # The prior broad-inventory pattern is the reproduced forbidden access.
    with pytest.raises(AssertionError, match='old RAW metadata touched'):
        sum(path.stat().st_size for path in tmp_path.rglob('*') if path.is_file())
    assert driver.project_bytes() == driver.OLD_RAW_BYTES + 2
