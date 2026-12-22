"""Manufactured stoichiometry and units only; no model or physiological inputs."""
from dataclasses import FrozenInstanceError
from fractions import Fraction
import math

import pytest

from vhcell.resource_concentration_router import Pool, route_event


ATP = Pool('ATP', 'c', 'free')
ADP = Pool('ADP', 'c', 'free')
PI = Pool('Pi', 'c', 'free')
HYDROLYSIS = {ATP: -1, ADP: 1, PI: 1}


def routed(stoichiometry=HYDROLYSIS, **changes):
    arguments = {'rate': Fraction(1, 10**18), 'rate_basis': 'mol/cell/source-second',
        'aqueous_litres_per_cell': Fraction(1, 10**12), 'aqueous_compartment': 'c',
        'target_pools': (ATP, ADP, PI), 'target_time_unit': 'minute'}
    arguments.update(changes)
    return route_event(stoichiometry, **arguments)


def test_exact_hydrolysis_conversion_target_order_and_conserved_linear_forms():
    observed = routed()
    assert observed == (Fraction(-6, 10**5), Fraction(6, 10**5), Fraction(6, 10**5))
    assert all(type(value) is Fraction for value in observed)
    # Adenylate count and formal phosphate groups are conserved by this event.
    assert observed[0] + observed[1] == 0
    assert 3*observed[0] + 2*observed[1] + observed[2] == 0
    assert routed(target_pools=(PI, ATP, ADP)) == (observed[2], observed[0], observed[1])


def test_clock_direction_volume_covariance_and_event_ratios():
    minutes = routed()
    seconds = routed(target_time_unit='second')
    assert minutes == tuple(60*value for value in seconds)
    assert seconds == (Fraction(-1, 10**6), Fraction(1, 10**6), Fraction(1, 10**6))
    assert routed(aqueous_litres_per_cell=Fraction(2, 10**12)) == tuple(value/2 for value in minutes)
    assert routed(rate=Fraction(2, 10**18), aqueous_litres_per_cell=Fraction(2, 10**12)) == minutes
    assert routed({ATP: Fraction(-3, 2), ADP: Fraction(3, 2), PI: Fraction(3, 2)}) == tuple(Fraction(3, 2)*value for value in minutes)


def test_missing_PPi_is_not_replaced_by_ADP_hydrolysis():
    amp, ppi = Pool('AMP', 'c', 'free'), Pool('PPi', 'c', 'free')
    activation = {ATP: -1, amp: 1, ppi: 1}
    with pytest.raises(ValueError): routed(activation, target_pools=(ATP, amp))
    converted = routed(activation, target_pools=(ATP, amp, ppi))
    assert converted[0] + converted[1] == 0
    assert 3*converted[0] + converted[1] + 2*converted[2] == 0


def test_compartment_and_chemical_pool_basis_are_exact_without_transport():
    with pytest.raises(ValueError): routed({Pool('ATP', 'n', 'free'): -1})
    with pytest.raises(ValueError): routed({Pool('ATP', 'c', 'total'): -1})
    with pytest.raises(ValueError): routed({Pool('ATP', 'c', 'bound'): -1})
    with pytest.raises(ValueError): routed(aqueous_compartment='Cytoplasm')
    with pytest.raises(ValueError): routed({Pool('NTP', 'c', 'free'): -1}, target_pools=(Pool('GTP', 'c', 'free'),))
    with pytest.raises(ValueError): routed(rate_basis='mmol/gDW/hour')
    with pytest.raises(ValueError): routed(rate_basis='mol/cell/source-minute')
    with pytest.raises(ValueError): routed(target_time_unit='unverified-native-clock')


def test_explicit_zeros_do_not_skip_identity_validation_or_target_coordinates():
    extra = Pool('G6P', 'c', 'free')
    assert routed(rate=0, target_pools=(ATP, ADP, PI, extra)) == (Fraction(),)*4
    assert routed({ATP: 0, ADP: 0, PI: 0}) == (Fraction(),)*3
    with pytest.raises(ValueError): routed({Pool('ATP', 'n', 'free'): -1}, rate=0)
    with pytest.raises(ValueError): routed({}, rate=0)


def test_finite_float_inputs_preserve_actual_binary_values_without_narrowing():
    value = route_event({ATP: -0.1}, rate=0.2, rate_basis='mol/cell/source-second',
        aqueous_litres_per_cell=0.3, aqueous_compartment='c', target_pools=(ATP,), target_time_unit='second')
    assert value == (-Fraction.from_float(0.1)*Fraction.from_float(0.2)/Fraction.from_float(0.3),)


@pytest.mark.parametrize('invalid', [True, False, math.nan, math.inf, -math.inf, '1', 1j])
def test_invalid_scalar_types_and_nonfinite_values_are_rejected(invalid):
    with pytest.raises(ValueError): routed(rate=invalid)
    with pytest.raises(ValueError): routed(aqueous_litres_per_cell=invalid)
    with pytest.raises(ValueError): routed({ATP: invalid})


def test_negative_rate_nonpositive_volume_and_ambiguous_axis_are_rejected():
    with pytest.raises(ValueError): routed(rate=-1)
    for volume in (0, -1):
        with pytest.raises(ValueError): routed(aqueous_litres_per_cell=volume)
    with pytest.raises(ValueError): routed(target_pools=(ATP, ATP))
    with pytest.raises(ValueError): routed(target_pools=())
    with pytest.raises(ValueError): routed({'ATP': -1})


def test_pool_identity_has_no_alias_repair_or_mutable_fields():
    for bad in ('', ' ATP', 'ATP ', None, True):
        with pytest.raises(ValueError): Pool(bad, 'c', 'free')
        with pytest.raises(ValueError): Pool('ATP', bad, 'free')
        with pytest.raises(ValueError): Pool('ATP', 'c', bad)
    with pytest.raises(FrozenInstanceError): ATP.compartment = 'n'
