"""Exact construction-only comparison with the accepted source dry graph.

This independently derives the native type/S/D layout from raw reaction calls.
It does not import an engine, convert rate units, construct a model or simulate.
The sole supported coordinate contract is source CME volume=None.
"""
import math
import numbers

import numpy as np


def _names(value, species, reactant=False):
    if isinstance(value, str):
        names = [] if value == '' else [value]
    elif type(value) in (list, tuple):
        if reactant and len(value) != 2:
            raise ValueError('Native tuple reactants require exactly two species')
        names = list(value)
    else:
        raise ValueError('Native string/tuple reaction references required')
    if any(not isinstance(name, str) or name not in species for name in names):
        raise ValueError('Undefined reaction species')
    return names


def expected_operator(records):
    """Naively assemble every source column, retaining repeated stoichiometry."""
    species = records['species_in_source_order']
    if (type(species) is not list or not species or len(set(species)) != len(species)
            or any(not isinstance(s, str) or not s or not s.isascii() or not s.isprintable() for s in species)
            or records.get('volume') is not None
            or records['one_based_particle_map'] != {s: i + 1 for i, s in enumerate(species)}
            or set(records['initial_counts']) != set(species)):
        raise ValueError('Exact source species/one-based map/volume=None required')
    initial = [records['initial_counts'][s] for s in species]
    if any(type(count) is not int or not 0 <= count < 2**31 for count in initial):
        raise ValueError('Signed-HDF5-safe integer initial counts required')
    reactions = records['effective_reactions']
    if not reactions:
        raise ValueError('Nonempty source reaction list required')
    index = {name: i for i, name in enumerate(species)}
    S = [[0] * len(reactions) for _ in species]
    D = [[0] * len(reactions) for _ in species]
    types, rates = [], []
    for column, reaction in enumerate(reactions):
        reactants = _names(reaction['reactant'], index, reactant=True)
        products = _names(reaction['product'], index)
        rate = reaction['rate']
        if isinstance(rate, bool) or not isinstance(rate, numbers.Real) or not math.isfinite(rate) or rate < 0:
            raise ValueError('Finite nonnegative raw source stochastic rate required')
        types.append(0 if not reactants else 1 if len(reactants) == 1 else 3 if reactants[0] == reactants[1] else 2)
        rates.append(float(rate))
        for name in reactants:
            S[index[name]][column] -= 1
            D[index[name]][column] = 1
        for name in products:
            S[index[name]][column] += 1
    return {'initial': initial, 'types': types, 'rates': rates, 'S': S, 'D': D}


def check_python_model(simulation, dry_records):
    """Check genuine Python CME coordinates before calling its native writer."""
    expected_operator(dry_records)
    if (simulation.volume is not None or simulation.species_id != dry_records['species_in_source_order']
            or simulation.particleMap != dry_records['one_based_particle_map']
            or simulation.initial_counts != dry_records['initial_counts']):
        raise ValueError('Genuine CME species/initial coordinates differ from accepted dry graph')
    unpack = lambda value: list(value) if type(value) in (tuple, list) else value
    actual = [{'reactant': unpack(a), 'product': unpack(b), 'rate': float(k)} for a, b, k in simulation.reactions]
    if actual != dry_records['effective_reactions']:
        raise ValueError('Genuine CME reaction order/references/rates differ from accepted dry graph')


def check_saved_operator(arrays, expected):
    """Demand native dtypes and exact values, including all nine NaN rate slots."""
    if set(arrays) != {'initial', 'types', 'rates', 'S', 'D'}:
        raise ValueError('All five native reaction-model arrays required')
    dtypes = {'initial': '<u4', 'types': '<u4', 'rates': '<f8', 'S': '<i4', 'D': '<u4'}
    for key, dtype in dtypes.items():
        if not isinstance(arrays[key], np.ndarray) or arrays[key].dtype != np.dtype(dtype):
            raise ValueError('Unexpected native array dtype: ' + key)
    for key in ['initial', 'types', 'S', 'D']:
        values = np.asarray(expected[key], dtype=dtypes[key])
        if arrays[key].shape != values.shape or not np.array_equal(arrays[key], values):
            raise ValueError('Native operator differs from source-derived ' + key)
    rates = arrays['rates']
    if (rates.shape != (len(expected['rates']), 10)
            or rates[:, 0].tobytes() != np.asarray(expected['rates'], dtype='<f8').tobytes()
            or not np.isnan(rates[:, 1:]).all()):
        raise ValueError('Native raw rate constants or unused NaN padding differ')
