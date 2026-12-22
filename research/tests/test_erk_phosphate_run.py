"""Registered phosphate-run comparisons authenticate every observer owner."""

from copy import deepcopy
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('erk_run', ROOT/'scripts/run_erk_phosphate.py')
runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)


def trace():
    return {'times': np.arange(4.), 'species': ['U', 'P', 'c1', 'c2', 'c3'],
        'counters': ['add', 'release', 'loss'], 'native_concentrations': np.ones((4, 5)),
        'cumulative_phosphate_mol': np.zeros((4, 3)), 'phosphate_inventory_mol': np.full(4, 1e-19)}


def test_every_counter_and_inventory_participate_in_convergence():
    left = trace(); right = deepcopy(left)
    assert runner.convergence(left, right)['maximum_normalized_error'] == 0
    right['cumulative_phosphate_mol'][:, 2] = 2e-26
    checked = runner.convergence(left, right)
    assert checked['per_counter_maximum_normalized_error']['loss'] > 1
    assert checked['maximum_normalized_error'] > 1
    right = deepcopy(left); right['phosphate_inventory_mol'][:] *= 2
    assert runner.convergence(left, right)['inventory_maximum_normalized_error'] > 1


@pytest.mark.parametrize('corruption', ['species', 'counters', 'times', 'shape'])
def test_comparisons_require_matching_state_counter_and_time_identity(corruption):
    left = trace(); right = deepcopy(left)
    if corruption == 'species': right['species'] = right['species'][::-1]
    elif corruption == 'counters': right['counters'] = right['counters'][::-1]
    elif corruption == 'times': right['times'][1] += .1
    else: right['cumulative_phosphate_mol'] = np.zeros((4, 2))
    with pytest.raises(ValueError): runner.convergence(left, right)


def test_saved_actual_manifest_and_three_traces_have_exact_hashed_layout(tmp_path):
    names = ['manifest.json', *[name+'.npz' for name in runner.CONDITIONS]]
    for name in names: (tmp_path/name).write_bytes(name.encode())
    sealed = runner.seal_artifacts(tmp_path)
    assert sealed == {name: hashlib.sha256(name.encode()).hexdigest() for name in names}
    (tmp_path/(runner.CONDITIONS[0]+'.npz')).unlink()
    with pytest.raises(ValueError): runner.seal_artifacts(tmp_path)
