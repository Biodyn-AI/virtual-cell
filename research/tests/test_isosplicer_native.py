"""Pure source-to-native operator checks; no LM, HDF5 or source execution."""
from types import SimpleNamespace

import numpy as np
import pytest

from vhcell.isosplicer_native import expected_operator, check_python_model, check_saved_operator


def graph():
    return {
        'species_in_source_order': ['A', 'B', 'C'],
        'one_based_particle_map': {'A': 1, 'B': 2, 'C': 3},
        'initial_counts': {'A': 7, 'B': 0, 'C': 2}, 'volume': None,
        'effective_reactions': [
            {'reactant': '', 'product': 'A', 'rate': 2.0},
            {'reactant': 'A', 'product': '', 'rate': 3.0},
            {'reactant': ['A', 'B'], 'product': ['C', 'C'], 'rate': 4.0},
            {'reactant': ['C', 'C'], 'product': 'A', 'rate': 5.0},
            {'reactant': 'A', 'product': ['A', 'B'], 'rate': 6.0},
        ],
    }


def saved_arrays(expected):
    rates = np.full((len(expected['types']), 10), np.nan, dtype='<f8')
    rates[:, 0] = expected['rates']
    return {'initial': np.array(expected['initial'], dtype='<u4'),
            'types': np.array(expected['types'], dtype='<u4'), 'rates': rates,
            'S': np.array(expected['S'], dtype='<i4'),
            'D': np.array(expected['D'], dtype='<u4')}


def test_independent_source_operator_preserves_order_multiplicity_and_dependency():
    operator = expected_operator(graph())
    assert operator['initial'] == [7, 0, 2]
    assert operator['types'] == [0, 1, 2, 3, 1]
    assert operator['rates'] == [2., 3., 4., 5., 6.]
    assert operator['S'] == [[1, -1, -1, 1, 0], [0, 0, -1, 0, 1], [0, 0, 2, -2, 0]]
    assert operator['D'] == [[0, 1, 1, 0, 1], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0]]


@pytest.mark.parametrize('change', ['name', 'map', 'negative', 'overflow', 'missing', 'tuple', 'nan', 'volume'])
def test_invalid_source_graph_rejects_before_native_use(change):
    source = graph()
    if change == 'name': source['species_in_source_order'][1] = 'A'
    elif change == 'map': source['one_based_particle_map']['A'] = 0
    elif change == 'negative': source['initial_counts']['A'] = -1
    elif change == 'overflow': source['initial_counts']['A'] = 2**31
    elif change == 'missing': source['effective_reactions'][0]['product'] = 'unknown'
    elif change == 'tuple': source['effective_reactions'][2]['reactant'] = []
    elif change == 'nan': source['effective_reactions'][0]['rate'] = float('nan')
    elif change == 'volume': source['volume'] = 1e-12
    with pytest.raises(ValueError): expected_operator(source)


def test_genuine_python_graph_must_equal_every_dry_coordinate_and_reaction():
    source = graph()
    simulation = SimpleNamespace(volume=None, species_id=list(source['species_in_source_order']),
        particleMap=dict(source['one_based_particle_map']), initial_counts=dict(source['initial_counts']),
        reactions=[(r['reactant'], r['product'], r['rate']) for r in source['effective_reactions']])
    check_python_model(simulation, source)
    simulation.reactions.reverse()
    with pytest.raises(ValueError): check_python_model(simulation, source)


def test_saved_operator_is_exact_with_native_nan_padding():
    expected = expected_operator(graph())
    check_saved_operator(saved_arrays(expected), expected)


def test_rate_comparison_preserves_binary64_sign_even_at_zero():
    source = graph(); source['effective_reactions'][0]['rate'] = -0.0
    expected = expected_operator(source); arrays = saved_arrays(expected)
    check_saved_operator(arrays, expected)
    arrays['rates'][0, 0] = 0.0
    with pytest.raises(ValueError): check_saved_operator(arrays, expected)


@pytest.mark.parametrize('field', ['initial', 'types', 'rates', 'S', 'D', 'padding', 'dtype', 'shape', 'missing'])
def test_each_saved_operator_corruption_fails_without_tolerance_or_clipping(field):
    expected = expected_operator(graph()); arrays = saved_arrays(expected)
    if field in ['initial', 'types', 'rates', 'S', 'D']:
        arrays[field].flat[0] += 1
    elif field == 'padding': arrays['rates'][0, 1] = 0
    elif field == 'dtype': arrays['S'] = arrays['S'].astype('<f8')
    elif field == 'shape': arrays['rates'] = arrays['rates'][:, :1]
    elif field == 'missing': del arrays['D']
    with pytest.raises(ValueError): check_saved_operator(arrays, expected)
