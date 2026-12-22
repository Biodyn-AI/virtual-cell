"""Independent replay must detect births hidden below the LP tolerance."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

SPEC = importlib.util.spec_from_file_location('saved_replay',
    Path(__file__).parents[1]/'scripts/audit_four_event_saved_vectors.py')
audit = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(audit)


def fixture():
    matrix = csr_matrix([[-1,1,0,1,0], [0,1,-1,0,0], [0,0,0,1,-1]])
    bounds = np.array([[0.,1.]]*5)
    zeros = np.zeros((2,5))
    peaks = np.array([[1.,1.,1.,0.,0.], [1.,0.,0.,1.,1.]])
    return matrix, bounds, zeros, peaks, [1,3], [2,4], np.ones(2)


def test_independent_shared_resource_replay_and_zero_owner():
    args = fixture(); audit.verify_endpoints(*args)
    assert audit.verify_request(*args, [.2,.3])['sum_weights'] == pytest.approx(.5)
    assert audit.verify_request(*args, [0,.3])['task_fluxes'] == [0,.3]
    with pytest.raises(ValueError): audit.verify_request(*args, [.6,.6])


@pytest.mark.parametrize('corruption', ['baseline_birth','inactive_birth','own_delivery','bound','balance'])
def test_replay_rejects_unaccounted_births_and_infeasible_vectors(corruption):
    args = list(fixture())
    if corruption == 'baseline_birth': args[2][0,[0,1,2]] = 1e-27
    elif corruption == 'inactive_birth': args[3][0,[0,3,4]] += 1e-27
    elif corruption == 'own_delivery': args[3][0,2] = .9
    elif corruption == 'bound': args[1][0,1] = .9
    else: args[3][0,0] = .5
    with pytest.raises(ValueError): audit.verify_endpoints(*args)
