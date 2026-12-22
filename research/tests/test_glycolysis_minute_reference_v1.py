"""Manufactured mathematics only; never evaluate nominal source states here."""
from fractions import Fraction
import math

import pytest

from vhcell import glycolysis_minute_reference_v1 as model


def manufactured():
    # This deliberately artificial configuration is not a biological baseline.
    state = dict.fromkeys(model.STATE_NAMES, 1.0)
    parameters = dict.fromkeys(model.PARAMETER_NAMES, 1.0)
    for name in parameters:
        if name.endswith('_Keq'):
            parameters[name] = 2.0
    return state, parameters


def test_static_source_inventory_and_fresh_nominal_copies():
    assert len(model.STATE_NAMES) == 27
    assert len(model.RATE_NAMES) == 17
    assert len(model.PARAMETER_NAMES) == 145
    assert len(set(model.STATE_NAMES)) == 27
    assert len(set(model.PARAMETER_NAMES)) == 145
    assert model.SOURCE_COMMIT == 'e057445745be9e440c2d790c02a65b86f1048f18'
    parameters = model.nominal_parameters()
    state = model.nominal_initial_state()
    assert set(parameters) == set(model.PARAMETER_NAMES)
    assert set(state) == set(model.STATE_NAMES)
    assert parameters['NDPK_Vmax'] == parameters['CK_Vmax'] == 0.0
    assert model.WATER_FRACTION == model.CYTOSOL_FRACTION == 0.66
    assert parameters['GLUT_Conc'] == pytest.approx(0.2 / (0.66 * 0.66) * 1.4e-4)
    assert state['ATP'] == pytest.approx(3.6e-3 / (0.66 * 0.66))
    parameters['ATPase_Vmax'] = -1
    state['ATP'] = -1
    assert model.nominal_parameters()['ATPase_Vmax'] > 0
    assert model.nominal_initial_state()['ATP'] > 0


def test_seventeen_hand_checked_rational_rates_and_reverse_equilibrium():
    state, parameters = manufactured()
    # Each value is derived independently at all concentrations/constants = 1,
    # with Keq = 2. Polynomial partition sums remain exact small integers.
    expected = dict(zip(model.RATE_NAMES, [
        Fraction(1, 6), Fraction(1, 25), Fraction(1, 6),
        Fraction(343 * 4096, 2 * (2401 * 4096 + 625 * 20736)),
        Fraction(1, 12), Fraction(1, 6), Fraction(1, 48),
        Fraction(1, 16), Fraction(1, 6), Fraction(1, 6),
        Fraction(1, 16), Fraction(1, 18), Fraction(1, 6),
        Fraction(1, 18), Fraction(1, 18), Fraction(1, 18), Fraction(1, 10),
    ]))
    actual = model.rates(state, parameters)
    assert tuple(actual) == model.RATE_NAMES
    for name, reference in expected.items():
        assert actual[name] == pytest.approx(float(reference), rel=3e-14, abs=1e-15)
    for name in parameters:
        if name.endswith('_Keq'):
            parameters[name] = 1.0
    assert all(value == 0 for value in model.rates(state, parameters).values())
    for name in parameters:
        if name.endswith('_Keq'):
            parameters[name] = 0.5
    for name, value in model.rates(state, parameters).items():
        assert value == pytest.approx(-2 * float(expected[name]), rel=3e-14, abs=1e-15)


def test_inactive_capacity_and_scaling_cover_all_seventeen_laws():
    state, parameters = manufactured()
    initial = model.rates(state, parameters)
    for name in parameters:
        if name.endswith('_Vmax') or name in ('PKM2_Vmax_a', 'PKM2_Vmax_i'):
            parameters[name] *= 3
    assert model.rates(state, parameters) == pytest.approx({key: 3 * value for key, value in initial.items()})
    for name in parameters:
        if name.endswith('_Vmax') or name in ('PKM2_Vmax_a', 'PKM2_Vmax_i'):
            parameters[name] = 0.0
    assert all(value == 0 for value in model.rates(state, parameters).values())


def test_allosteric_branches_have_independent_exact_references():
    state, parameters = manufactured()
    parameters['PFKP_L'] = parameters['GAPDH_L'] = 0.0
    parameters['PKM2_Vmax_i'] = 2.0
    parameters['PKM2_β_i_PEP_ATP'] = 2.0
    actual = model.rates(state, parameters)
    assert actual['PFKP'] == pytest.approx(float(Fraction(1, 14)))
    assert actual['GAPDH'] == pytest.approx(float(Fraction(1, 24)))
    assert actual['PKM2'] == pytest.approx(float(Fraction(512 * 256 + 2 * 729 * 16,
        2 * (4096 * 256 + 6561 * 16))))
    state['Phosphate'] = 0.0
    assert model.rates(state, parameters)['HK1'] == pytest.approx(float(Fraction(1, 28)))


def test_integer_stoichiometry_and_conserved_core_pools():
    assert len(model.STOICHIOMETRY) == 27
    assert all(len(row) == 17 and all(type(value) is int for value in row) for row in model.STOICHIOMETRY)
    weights = [
        {'ATP': 1, 'ADP': 1, 'AMP': 1}, {'NAD': 1, 'NADH': 1},
        {'NTP': 1, 'NDP': 1}, {'Phosphocreatine': 1, 'Creatine': 1},
        {'G6P': 1, 'F6P': 1, 'F16BP': 2, 'GAP': 1, 'DHAP': 1,
         'BPG': 2, 'ThreePG': 1, 'TwoPG': 1, 'PEP': 1, 'ATP': 3,
         'ADP': 2, 'AMP': 1, 'Phosphate': 1, 'NTP': 3, 'NDP': 2,
         'Phosphocreatine': 1},
    ]
    for conserved in weights:
        assert all(sum(conserved.get(name, 0) * model.STOICHIOMETRY[index][column]
            for index, name in enumerate(model.STATE_NAMES)) == 0 for column in range(17))
    fixed = {'Glucose_media', 'Lactate_media', 'F26BP', 'Citrate', 'Phenylalanine'}
    assert {name for name, row in zip(model.STATE_NAMES, model.STOICHIOMETRY) if not any(row)} == fixed
    carbon = {name: 6 for name in ('Glucose', 'G6P', 'F6P', 'F16BP')}
    carbon.update({name: 3 for name in ('GAP', 'DHAP', 'BPG', 'ThreePG', 'TwoPG', 'PEP', 'Pyruvate', 'Lactate')})
    assert [sum(carbon.get(name, 0) * row[column] for name, row in zip(model.STATE_NAMES, model.STOICHIOMETRY))
        for column in range(17)] == [6] + [0] * 11 + [-3] + [0] * 4


def test_rhs_signs_clock_conversion_and_same_state_ATPase_step():
    state, parameters = manufactured()
    rates = model.rates(state, parameters)
    rhs = model.rhs_minutes(state, parameters)
    assert tuple(rhs) == model.STATE_NAMES
    assert rhs['ATP'] == pytest.approx(-rates['HK1'] - rates['PFKP'] + rates['PGK']
        + rates['PKM2'] - rates['ATPase'] + rates['AK'] - rates['NDPK'] - rates['CK'])
    assert model.rhs_seconds(state, parameters) == pytest.approx({key: value / 60 for key, value in rhs.items()})
    parameters['ATPase_Vmax'] *= 2
    changed = model.rhs_minutes(state, parameters)
    for name in model.STATE_NAMES:
        expected = {'ATP': -rates['ATPase'], 'ADP': rates['ATPase'], 'Phosphate': rates['ATPase']}.get(name, 0.0)
        assert changed[name] - rhs[name] == pytest.approx(expected, abs=3e-15)


@pytest.mark.parametrize('invalid', [True, False, math.nan, math.inf, -math.inf, '1', -0.1, 10**1000])
def test_invalid_state_scalars_are_rejected(invalid):
    state, parameters = manufactured()
    state['ATP'] = invalid
    with pytest.raises(ValueError): model.rates(state, parameters)


def test_exact_key_and_parameter_domains_and_nonfinite_intermediates():
    state, parameters = manufactured()
    for malformed in ({key: value for key, value in state.items() if key != 'ATP'}, {**state, 'unknown': 1}):
        with pytest.raises(ValueError): model.rates(malformed, parameters)
    with pytest.raises(ValueError): model.rates(state, {**parameters, 'unknown': 1})
    for key, invalid in [('HK1_K_Glucose', 0), ('GPI_Keq', -1), ('ATPase_Vmax', -1),
            ('GLUT_Conc', -1), ('PFKP_L', -1), ('PGK_α', 0), ('AK_Vmax', True)]:
        with pytest.raises(ValueError): model.rates(state, {**parameters, key: invalid})
    with pytest.raises(ValueError): model.rates(state, {**parameters, 'HK1_K_Glucose': 1e-320})


def test_zero_state_is_a_valid_manufactured_boundary_without_clipping():
    state, parameters = manufactured()
    state = dict.fromkeys(state, 0.0)
    assert all(value == 0 for value in model.rates(state, parameters).values())
    assert all(value == 0 for value in model.rhs_minutes(state, parameters).values())
