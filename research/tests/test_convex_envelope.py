"""Manufactured numerical vertices only; no source, models or private files."""
from fractions import Fraction as F

import numpy as np
import pytest
from scipy.sparse import csr_array, csr_matrix

from vhcell.convex_envelope import certify_envelope


def toy(container=csr_matrix):
    matrix = container(np.array([
        [-1., 0., 0., 0., 1., 0.],
        [0., -1., 0., 0., 0., 1.],
        [1., 0., -1., 0., 0., 0.],
        [0., 1., 0., -1., 0., 0.]]))
    return dict(S=matrix, bounds=np.tile([0., 2.], (6, 1)),
        baseline=np.zeros(6), peaks=np.array([[1., 0., 1., 0., 1., 0.], [0., 1., 0., 1., 0., 1.]]),
        capacities=np.ones(2), Q=[F(1, 2), F(1, 2)],
        task_indices=[0, 1], port_indices=[2, 3], expected_axes=2)


def exact(value):
    return F.from_float(float(value))


def naive(arguments):
    """Deliberately simple alternate algorithm: Fraction for every product."""
    matrix = arguments['S'].toarray()
    baseline, peaks, caps = (arguments[k] for k in ('baseline', 'peaks', 'capacities'))
    residuals = [[sum((exact(a)*exact(b) for a, b in zip(row, vertex)), F(0))
                  for row in matrix] for vertex in [baseline, *peaks]]
    balance = max(abs(value) for row in residuals for value in row)
    violation = max([F(0), *(max(exact(low)-exact(value), exact(value)-exact(high), F(0))
        for vertex in [baseline, *peaks] for value, (low, high) in zip(vertex, arguments['bounds']))])
    increments = max(abs(r-r0)/exact(cap) for row, cap in zip(residuals[1:], caps)
                     for r, r0 in zip(row, residuals[0]))
    tasks, ports = arguments['task_indices'], arguments['port_indices']
    baseline_flow = max(abs(exact(baseline[j])) for j in [*tasks, *ports])
    offaxis = max([F(0), *(abs(exact(vertex[index])) for i, vertex in enumerate(peaks)
        for j, pair in enumerate(zip(tasks, ports)) if j != i for index in pair)])
    own = max(abs(exact(vertex[index])-exact(cap))/exact(cap)
        for vertex, cap, pair in zip(peaks, caps, zip(tasks, ports)) for index in pair)
    return dict(vertex_residual=balance, bound_violation=violation,
        increment_residual_per_capacity=increments, baseline_task_port=baseline_flow,
        offaxis_task_port=offaxis, own_task_port_relative=own,
        rho=sum((value/exact(cap) for value, cap in zip(arguments['Q'], caps)), F(0)))


@pytest.mark.parametrize('container', [csr_matrix, csr_array])
def test_exact_simplex_boundary_and_binary_narrowing_trap(container):
    arguments = toy(container)
    result = certify_envelope(**arguments)
    assert result['schema'] == 'convex_envelope_v1' and result['passed'] is True
    assert result['rho'] == '1' and result['vertex_count'] == 3 and result['direction_count'] == 2
    assert all(result['gates'].values())
    assert all(F(row['value']) == 0 for row in result['maxima'].values())
    arguments['Q'][1] += F(1, 2**60)
    assert float(sum(arguments['Q'])) == 1.
    failed = certify_envelope(**arguments)
    assert failed['passed'] is False and failed['gates']['simplex'] is False
    assert F(failed['rho']) > 1 and failed['direction_count'] == 2
    assert all(failed['gates'][name] for name in result['maxima'])


@pytest.mark.parametrize('container', [csr_matrix, csr_array])
def test_small_approximate_residual_and_bound_are_reported_not_promoted_to_zero(container):
    arguments = toy(container)
    epsilon = 2.**-40
    arguments['peaks'][0, 4] += epsilon
    arguments['bounds'][4, 1] = 1.
    result = certify_envelope(**arguments)
    assert result['passed'] is True
    assert F(result['maxima']['vertex_residual']['value']) == exact(epsilon)
    assert F(result['maxima']['bound_violation']['value']) == exact(epsilon)
    assert F(result['maxima']['increment_residual_per_capacity']['value']) == exact(epsilon)
    assert result['maxima']['vertex_residual']['vertex'] == 0
    assert result['maxima']['bound_violation']['column'] == 4


def test_previously_zero_demand_axis_still_has_its_unit_direction_checked():
    arguments = toy()
    arguments['capacities'][0] = 2.**-30
    arguments['peaks'][0] *= 2.**-30
    arguments['peaks'][0, 4] += 2.**-45
    arguments['Q'] = [F(0), F(0)]
    result = certify_envelope(**arguments)
    assert result['rho'] == '0' and result['gates']['vertex_residual'] is True
    assert result['gates']['increment_residual_per_capacity'] is False
    assert result['maxima']['increment_residual_per_capacity']['axis'] == 0
    assert F(result['maxima']['increment_residual_per_capacity']['value']) == F(1, 2**15)
    assert result['direction_count'] == 2 and result['passed'] is False


@pytest.mark.parametrize('kind', ['baseline', 'offaxis', 'own_task', 'own_port'])
def test_exact_zero_controls_and_relative_own_flows(kind):
    arguments = toy()
    epsilon = 2.**-80
    if kind == 'baseline':
        arguments['baseline'][[0, 2, 4]] = epsilon
        gate = 'baseline_task_port'
    elif kind == 'offaxis':
        arguments['peaks'][0, [1, 3, 5]] = epsilon
        gate = 'offaxis_task_port'
    else:
        coordinate = 0 if kind == 'own_task' else 2
        arguments['peaks'][0, coordinate] += 2.**-30
        gate = 'own_task_port_relative'
    result = certify_envelope(**arguments)
    assert result['passed'] is False and result['gates'][gate] is False
    assert F(result['maxima'][gate]['value']) > 0


@pytest.mark.parametrize('container', [csr_matrix, csr_array])
def test_integer_dots_equal_naive_fraction_products_including_subnormal_underflow(container):
    arguments = toy(container)
    dense = arguments['S'].toarray()
    dense[0] = [np.nextafter(0., 1.), 0., 0., 0., 0., 0.]
    arguments['S'] = container(dense)
    arguments['peaks'][0] *= .5
    arguments['capacities'][0] = .5
    arguments['Q'] = [F(0), F(0)]
    result = certify_envelope(**arguments)
    expected = naive(arguments)
    assert F(result['maxima']['vertex_residual']['value']) == F(1, 2**1075)
    for key, value in expected.items():
        observed = result['rho'] if key == 'rho' else result['maxima'][key]['value']
        assert F(observed) == value


@pytest.mark.parametrize('seed', [2, 11, 37])
def test_every_exact_maximum_matches_independent_naive_reference(seed):
    random = np.random.default_rng(seed)
    arguments = toy()
    arguments['S'] = csr_array(random.integers(-4, 5, size=(5, 6)).astype('f8')/8)
    arguments['baseline'] = random.integers(-3, 4, size=6).astype('f8')/16
    arguments['peaks'] += random.integers(-2, 3, size=(2, 6))/32
    arguments['bounds'] = np.tile([-.125, .875], (6, 1))
    result = certify_envelope(**arguments)
    expected = naive(arguments)
    for key, value in expected.items():
        observed = result['rho'] if key == 'rho' else result['maxima'][key]['value']
        assert F(observed) == value
    assert set(result['maxima']) <= set(result['gates']) and result['direction_count'] == 2


@pytest.mark.parametrize('kind', ['duplicate', 'unsorted', 'out_of_range', 'pointer', 'nonfinite', 'float32', 'csc', 'dense', 'one_dimensional', 'too_many_rows', 'too_many_columns'])
def test_csr_storage_is_validated_without_coalescing_or_trusting_cached_flags(kind):
    arguments = toy()
    if kind in ('duplicate', 'unsorted', 'out_of_range'):
        columns = {'duplicate': [0, 0], 'unsorted': [1, 0], 'out_of_range': [0, 6]}[kind]
        matrix = csr_array((np.ones(2), np.asarray(columns), np.array([0, 2, 2, 2, 2])), shape=(4, 6))
        matrix.has_sorted_indices = True; matrix.has_canonical_format = True
        arguments['S'] = matrix
    elif kind == 'pointer':
        arguments['S'].indptr = np.array([1, 2, 4, 6, 8])
    elif kind == 'nonfinite':
        arguments['S'].data[0] = np.nan
    elif kind == 'float32':
        arguments['S'] = arguments['S'].astype('f4')
    elif kind == 'csc':
        arguments['S'] = arguments['S'].tocsc()
    elif kind == 'dense':
        arguments['S'] = arguments['S'].toarray()
    elif kind == 'one_dimensional':
        arguments['S'] = csr_array(np.array([1., 2.]))
    else:
        arguments['S'] = csr_array((10001, 6) if kind == 'too_many_rows' else (4, 20001))
    with pytest.raises(ValueError):
        certify_envelope(**arguments)


@pytest.mark.parametrize('kind', ['zero_capacity', 'negative_capacity', 'nan_capacity', 'negative_Q', 'float_Q', 'bad_Q_length', 'reversed_bounds', 'infinite_bounds', 'wrong_peak_shape', 'float32_baseline', 'nonfinite_peak', 'duplicate_task', 'shared_task_port', 'fractional_index', 'negative_index', 'axis_count_mismatch', 'too_many_axes'])
def test_shape_units_and_domains_fail_without_repair(kind):
    arguments = toy()
    if kind == 'zero_capacity': arguments['capacities'][0] = 0.; arguments['Q'][0] = F(0)
    elif kind == 'negative_capacity': arguments['capacities'][0] = -1.
    elif kind == 'nan_capacity': arguments['capacities'][0] = np.nan
    elif kind == 'negative_Q': arguments['Q'][0] = F(-1)
    elif kind == 'float_Q': arguments['Q'][0] = .5
    elif kind == 'bad_Q_length': arguments['Q'] = [F(0)]
    elif kind == 'reversed_bounds': arguments['bounds'][0] = [2., 1.]
    elif kind == 'infinite_bounds': arguments['bounds'][0, 1] = np.inf
    elif kind == 'wrong_peak_shape': arguments['peaks'] = arguments['peaks'].T.copy()
    elif kind == 'float32_baseline': arguments['baseline'] = arguments['baseline'].astype('f4')
    elif kind == 'nonfinite_peak': arguments['peaks'][0, 4] = np.nan
    elif kind == 'duplicate_task': arguments['task_indices'] = [0, 0]
    elif kind == 'shared_task_port': arguments['port_indices'] = [0, 3]
    elif kind == 'fractional_index': arguments['task_indices'] = [0., 1.]
    elif kind == 'negative_index': arguments['task_indices'] = [-1, 1]
    elif kind == 'axis_count_mismatch': arguments['expected_axes'] = 3
    else: arguments['expected_axes'] = 163
    with pytest.raises(ValueError):
        certify_envelope(**arguments)


def test_inputs_including_signed_zero_are_never_mutated():
    arguments = toy(csr_array)
    arguments['baseline'][4] = -0.
    arrays = [arguments['S'].data, arguments['S'].indices, arguments['S'].indptr,
              *(arguments[k] for k in ('bounds', 'baseline', 'peaks', 'capacities'))]
    before = [array.tobytes() for array in arrays]
    assert certify_envelope(**arguments)['passed'] is True
    assert [array.tobytes() for array in arrays] == before


def test_default_production_axis_count_is_162():
    arguments = toy(); del arguments['expected_axes']
    with pytest.raises(ValueError):
        certify_envelope(**arguments)
