"""Joint admission must conserve every event on one shared supply operator."""

import copy

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from vhcell.joint_resources import prepare_joint_certificate, joint_flux_witness


def fixture():
    # One resource supplies either A or B. Each event has a separate token/drain.
    matrix = csr_matrix([[1., -1, 0, -1, 0], [0, 1, -1, 0, 0], [0, 0, 0, 1, -1]])
    bounds = np.array([[0., 1], [0, 1000], [0, 1000], [0, 1000], [0, 1000]])
    ids = ['supply', 'birth_A', 'delivery_A', 'birth_B', 'delivery_B']
    endpoints = []
    for index, peak in enumerate([[1., 1, 1, 0, 0], [1., 0, 0, 1, 1]]):
        endpoints.append({'capacity': 1., 'translation_reaction': ids[1+2*index],
            'delivery_reaction': ids[2+2*index], '_reaction_ids': ids,
            '_zero_fluxes': np.zeros(5), '_capacity_fluxes': np.array(peak),
            '_stoichiometry': matrix, 'certificate_status': 'numerical_endpoint_certificate'})
    return endpoints, matrix, bounds


def test_two_individually_feasible_requests_can_exceed_joint_supply():
    certificate = prepare_joint_certificate(*fixture())
    accepted = joint_flux_witness(certificate, [0.4, 0.6])
    assert accepted['admitted']
    np.testing.assert_allclose(accepted['fluxes'], [1., 0.4, 0.4, 0.6, 0.6])
    assert not joint_flux_witness(certificate, [0.6, 0.6])['admitted']


def test_tiny_joint_requests_preserve_both_births_and_zero_is_exact():
    certificate = prepare_joint_certificate(*fixture())
    witness = joint_flux_witness(certificate, [1e-10, 2e-12])
    assert witness['admitted']
    np.testing.assert_array_equal(witness['task_fluxes'], [1e-10, 2e-12])
    assert max(witness['incremental_balance_per_event']) < 1e-12
    np.testing.assert_array_equal(joint_flux_witness(certificate, [0., 0.])['fluxes'], np.zeros(5))


def test_even_a_balanced_tiny_baseline_birth_offset_is_rejected():
    certificate = prepare_joint_certificate(*fixture())
    certificate['_baseline'] += np.array([1., 1, 1, 0, 0]) * 1e-26
    assert not joint_flux_witness(certificate, [0., 0.])['admitted']


def test_tiny_corruption_of_an_inactive_birth_is_rejected():
    certificate = prepare_joint_certificate(*fixture())
    certificate['_increments'][0] += np.array([1., 0, 0, 1, 1]) * 1e-26
    assert not joint_flux_witness(certificate, [0.1, 0.])['admitted']


@pytest.mark.parametrize('corruption', ['different_operator', 'different_order', 'inactive_birth', 'baseline_birth', 'bad_common_bound', 'unresolved_capacity'])
def test_incompatible_or_impure_endpoints_are_rejected(corruption):
    endpoints, matrix, bounds = copy.deepcopy(fixture())
    if corruption == 'different_operator':
        endpoints[1]['_stoichiometry'] = matrix.copy()
        endpoints[1]['_stoichiometry'][0, 0] = 2
    elif corruption == 'different_order':
        endpoints[1]['_reaction_ids'] = list(reversed(endpoints[1]['_reaction_ids']))
    elif corruption == 'inactive_birth':
        endpoints[1]['_capacity_fluxes'][1:3] = 1e-17
    elif corruption == 'baseline_birth':
        endpoints[1]['_zero_fluxes'][1:3] = 1e-17
    elif corruption == 'bad_common_bound':
        bounds[0, 1] = 0.5
    else:
        endpoints[1]['capacity'] = None
    with pytest.raises(ValueError):
        prepare_joint_certificate(endpoints, matrix, bounds)


@pytest.mark.parametrize('requested_rates', [[-1, 0], [0, np.inf], [0, np.nan], [1], [[0, 0]]])
def test_requests_need_one_nonnegative_finite_rate_per_event(requested_rates):
    certificate = prepare_joint_certificate(*fixture())
    with pytest.raises(ValueError):
        joint_flux_witness(certificate, requested_rates)
