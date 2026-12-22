"""Independent guards for the production public-API RNA regression."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

SCRIPT = Path(__file__).resolve().parents[1]/'scripts/audit_production_rna_objective_scaling_v1.py'
spec = importlib.util.spec_from_file_location('production_rna_scaling_review', SCRIPT)
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def fixture():
    ids = ['supply', 'RNA', 'drain', 'other', 'other_drain']
    matrix = csr_matrix([[1., -2, 0, -1, 0], [0, 1, -1, 0, 0], [0, 0, 0, 1, -1]])
    bounds = np.array([[0., 4], [0, 10], [0, 10], [0, 0], [0, 0]])
    audit = {'translation_reaction': 'RNA', 'delivery_reaction': 'drain'}
    audits = [audit, {'translation_reaction': 'other', 'delivery_reaction': 'other_drain'}]
    endpoint = {'zero_status': 'optimal', 'capacity_status': 'optimal',
        'certificate_status': 'numerical_endpoint_certificate', 'capacity': 2.,
        'maximization_objective_scale': 2., 'solver_objective_value': 4.,
        '_reaction_ids': ids, '_zero_fluxes': np.zeros(5),
        '_capacity_fluxes': np.array([4., 2, 2, 0, 0]),
        'weak_dual_upper_bound': {'physical_rate_decimal': '2.0000000000000001'}}
    diagnostic = {'achieved_feasible_transcript_rate': 2.,
        'physical_unit_weak_dual_upper_decimal': '2.0000000000000002'}
    return endpoint, matrix, bounds, audit, audits, diagnostic


def test_guard_recomputes_physical_rate_quality_and_separate_upper_bound():
    endpoint, matrix, bounds, audit, audits, diagnostic = fixture()
    checked = review.validate_endpoint(endpoint, matrix, bounds, audit, audits, 2, diagnostic)
    assert checked['achieved_physical_transcript_rate'] == 2
    assert checked['upper_bound_relative_gap'] < 1e-6
    assert checked['all_event_controls_literal_zero']


@pytest.mark.parametrize('corruption', ['baseline_event', 'other_event', 'unbalanced',
    'bound_violation', 'wrong_drain', 'wrong_objective', 'wrong_scale', 'nonfinite',
    'unresolved', 'missing_upper', 'loose_upper', 'negative_upper_gap', 'diagnostic_mismatch'])
def test_corrupted_production_result_cannot_pass_review(corruption):
    endpoint, matrix, bounds, audit, audits, diagnostic = fixture()
    if corruption == 'baseline_event':
        endpoint['_zero_fluxes'][:] = endpoint['_capacity_fluxes']*1e-27
    elif corruption == 'other_event':
        endpoint['_capacity_fluxes'][3:] = 1e-27
    elif corruption == 'unbalanced':
        endpoint['_capacity_fluxes'][0] -= .01
    elif corruption == 'bound_violation':
        bounds[0, 1] = 3.99
    elif corruption == 'wrong_drain':
        endpoint['_capacity_fluxes'][2] = 1.99
    elif corruption == 'wrong_objective':
        endpoint['solver_objective_value'] = 2.
    elif corruption == 'wrong_scale':
        endpoint['maximization_objective_scale'] = 1.
    elif corruption == 'nonfinite':
        endpoint['_capacity_fluxes'][0] = np.nan
    elif corruption == 'unresolved':
        endpoint['capacity'] = 1e-8
    elif corruption == 'missing_upper':
        endpoint['weak_dual_upper_bound'] = {'status': 'unavailable'}
    elif corruption == 'loose_upper':
        endpoint['weak_dual_upper_bound']['physical_rate_decimal'] = '2.1'
    elif corruption == 'negative_upper_gap':
        endpoint['weak_dual_upper_bound']['physical_rate_decimal'] = '1.99'
    else:
        diagnostic['achieved_feasible_transcript_rate'] = 1.99
    with pytest.raises(ValueError):
        review.validate_endpoint(endpoint, matrix, bounds, audit, audits, 2, diagnostic)


def test_old_peak_mapping_drops_only_literal_zero_and_never_combines_coordinates():
    mapped = review.map_old_peak(['native', 'old', 'unused'], [4, 2, 0], ['native', 'new'], {'old': 'new'})
    assert mapped.tolist() == [4, 2]
    with pytest.raises(ValueError):
        review.map_old_peak(['native', 'unused'], [4, 1e-27], ['native'], {})
    with pytest.raises(ValueError):
        review.map_old_peak(['a', 'b'], [1, 2], ['new'], {'a': 'new', 'b': 'new'})
