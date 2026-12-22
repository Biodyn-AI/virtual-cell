"""Manufactured driver and durability tests; no nominal kinetic evaluations."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('manufactured_glycolysis_driver',
    ROOT / 'scripts/run_glycolysis_minute_reference_v1.py')
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)


def manufactured_core():
    def rates(state, parameters):
        if min(state.values()) < 0:
            raise ValueError('manufactured negative state')
        return {'flow': state['X']}
    return SimpleNamespace(STATE_NAMES=('X', 'Y'), RATE_NAMES=('flow',), rates=rates)


def solution(states, times, success=True):
    return SimpleNamespace(y=np.asarray(states, dtype=np.float64),
        t=np.asarray(times, dtype=np.float64), success=success,
        message='manufactured solver return', nfev=2, njev=0, nlu=0)


def test_returned_bad_states_and_rate_prefix_are_durable_before_failure(tmp_path):
    journal = driver.ArrayJournal(np, tmp_path / 'raw.npz')
    records = []
    returned = solution([[1, -2], [2, 3]], [0, 1], success=False)
    with pytest.raises(ValueError):
        driver.solve_segment(np, lambda *args, **kwargs: returned,
            manufactured_core(), [1, 2], {}, 'bad', np.array([0., 1.]),
            {'rtol': 1e-8, 'atol': 1e-11}, journal, records)
    with np.load(journal.path, allow_pickle=False) as saved:
        assert saved['bad_states'][0, 1] == -2
        assert np.array_equal(saved['bad_times'], [0., 1.])
        assert saved['bad_rates'].shape == (1, 1)
        assert saved['bad_rates'][0, 0] == 1
    assert records[0]['solver']['success'] is False
    assert records[0]['rate_columns'] == 1


def test_append_never_replaces_existing_members_and_keeps_cap_failure(tmp_path):
    journal = driver.ArrayJournal(np, tmp_path / 'raw.npz')
    journal.append({'first': np.array([1.])})
    previous = journal.path.read_bytes()
    with pytest.raises(ValueError): journal.append({'first': np.array([2.])})
    assert journal.path.read_bytes() == previous
    journal.append({'second': np.array([2.])})
    with np.load(journal.path, allow_pickle=False) as saved:
        assert set(saved.files) == {'first', 'second'}
        assert saved['first'][0] == 1
    bounded = driver.ArrayJournal(np, tmp_path / 'small.npz', maximum_bytes=1)
    with pytest.raises(ValueError): bounded.append({'retained': np.array([3.])})
    with np.load(bounded.path, allow_pickle=False) as saved:
        assert saved['retained'][0] == 3


def test_segment_passes_exact_requested_initial_and_protocol_to_solver(tmp_path):
    observed = []
    initial = np.array([1., 2.])
    grid = np.array([0., 0.5, 1.])
    def fake_solver(function, interval, start, **kwargs):
        observed.append((interval, start.copy(), kwargs))
        return solution([[1, 1, 1], [2, 2, 2]], grid)
    journal = driver.ArrayJournal(np, tmp_path / 'raw.npz')
    returned = driver.solve_segment(np, fake_solver, manufactured_core(), initial,
        {}, 'good', grid, {'rtol': 1e-8, 'atol': 1e-11}, journal, [])
    assert np.array_equal(initial, observed[0][1])
    assert observed[0][2]['method'] == 'BDF'
    assert observed[0][2]['first_step'] == 1e-8
    assert np.array_equal(observed[0][2]['t_eval'], grid)
    assert np.array_equal(returned.y[:, 0], initial)
    assert driver.LIMITS['CPU_seconds'] == 60
    assert driver.LIMITS['whole_wall_seconds'] == 120
    assert driver.LIMITS['RSS_bytes'] == 536870912
    assert driver.PROTOCOL['baseline_saved_points'] == 20
    assert driver.PROTOCOL['branch_saved_points'] == 40


def test_scaled_comparison_and_pool_gate_do_not_use_favorable_subsets():
    assert driver.scaled_difference(np, np.array([1.]), np.array([1.]), 1e-10, 1e-5) == 0
    assert driver.scaled_difference(np, np.array([2.]), np.array([1.]), 1e-10, 1e-5) > 1
    for values in (np.array([np.nan]), np.array([np.inf])):
        with pytest.raises(ValueError):
            driver.scaled_difference(np, values, np.array([1.]), 1e-10, 1e-5)
    with pytest.raises(ValueError):
        driver.scaled_difference(np, np.ones(2), np.ones(1), 1e-10, 1e-5)


def test_full_two_tolerance_schedule_uses_own_baseline_and_two_hundred_records(tmp_path):
    core = manufactured_core()
    core.nominal_parameters = lambda: {'ATPase_Vmax': 1.0}
    core.nominal_initial_state = lambda: {'X': 1.0, 'Y': 2.0}
    core.rhs_minutes = lambda state, parameters: {'X': 0.0, 'Y': 0.0}
    calls = []
    def fake_solver(function, interval, initial, **kwargs):
        assert function(0., initial) == [0.0, 0.0]
        calls.append((initial.copy(), kwargs['t_eval'].copy()))
        values = np.repeat(initial[:, None], len(kwargs['t_eval']), axis=1)
        return solution(values, kwargs['t_eval'])
    journal = driver.ArrayJournal(np, tmp_path / 'raw.npz')
    report = {'segments': []}
    trajectories, initial, parameters = driver.execute(np, fake_solver, core, journal, report)
    assert len(calls) == len(report['segments']) == 6
    assert sum(states.shape[1] for states in trajectories.values()) == 200
    assert [len(times) for _, times in calls] == [20, 40, 40, 20, 40, 40]
    assert all(times[0] == 0 and times[-1] == 100 for _, times in calls)
    for accuracy in ('coarse', 'fine'):
        endpoint = trajectories[accuracy + '_baseline'][:, -1]
        for branch in ('control', 'step'):
            assert np.array_equal(trajectories[accuracy + '_' + branch][:, 0], endpoint)
    with np.load(journal.path, allow_pickle=False) as saved:
        assert len(saved.files) == 19
        assert all(np.array_equal(saved[label + '_states'], values) for label, values in trajectories.items())


def test_failed_baseline_is_saved_and_does_not_start_either_branch(tmp_path):
    core = manufactured_core()
    core.nominal_parameters = lambda: {'ATPase_Vmax': 1.0}
    core.nominal_initial_state = lambda: {'X': 1.0, 'Y': 2.0}
    calls = []
    def failed_solver(*args, **kwargs):
        calls.append(1)
        return solution([[1.0], [2.0]], [0.0], success=False)
    journal = driver.ArrayJournal(np, tmp_path / 'raw.npz')
    with pytest.raises(ValueError):
        driver.execute(np, failed_solver, core, journal, {'segments': []})
    assert len(calls) == 1
    with np.load(journal.path, allow_pickle=False) as saved:
        assert set(saved.files) == {'initial', 'coarse_baseline_times', 'coarse_baseline_states', 'coarse_baseline_rates'}


def test_failure_messages_bounded_and_false_publication_preserves_first_failure():
    record = {'passed': True, 'failure': None}
    driver.fail(record, 'ORIGINAL', ValueError('x' * 1000))
    first = record['failure'].copy()
    driver.fail(record, 'SECONDARY', ValueError('later'), field='final_check_failure')
    assert record['passed'] is False
    assert record['failure'] == first
    assert record['final_check_failure']['code'] == 'SECONDARY'
    assert len(record['failure']['message'].encode()) <= 256
    assert record['failure']['message_sha256'] == hashlib.sha256(('x' * 1000).encode()).hexdigest()
    encoded = driver.bounded_result({**record, 'large': 'x' * driver.RESULT_CAP})
    decoded = json.loads(encoded)
    assert len(encoded) <= driver.RESULT_CAP
    assert decoded['passed'] is False
    assert decoded['failure']['code'] == 'RESULT_CAP'
    assert decoded['prior_failure'] == first


def test_late_launcher_verification_cannot_publish_success_after_whole_deadline():
    passed = {'passed': True}
    driver.finalize_launch_wall(passed, 10.0, now=129.999)
    assert passed['passed'] is True
    for finished in (130.0, 131.0):
        late = {'passed': True}
        driver.finalize_launch_wall(late, 10.0, now=finished)
        assert late['passed'] is False
        assert late['whole_wall_failure']['code'] == 'WHOLE_LAUNCH_WALL'
        assert late['elapsed_seconds'] == finished - 10.0
