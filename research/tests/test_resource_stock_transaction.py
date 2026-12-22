"""Manufactured amount transactions only; no physical pool or rate defaults."""
from fractions import Fraction
import math

import pytest

from vhcell.resource_concentration_router import Pool
from vhcell.resource_stock_transaction import transact_event


ATP = Pool('ATP', 'c', 'free')
AMP = Pool('AMP', 'c', 'free')
PPI = Pool('PPi', 'c', 'free')
AA = Pool('AA:fixture', 'c', 'free')
CHARGED = Pool('charged-tRNA:fixture', 'c', 'represented')
EMPTY = Pool('empty-tRNA:fixture', 'c', 'represented')
GTP = Pool('GTP', 'c', 'free')
GDP = Pool('GDP', 'c', 'free')
PI = Pool('Pi', 'c', 'free')
WATER = Pool('H2O', 'c', 'represented')
PROTON = Pool('H+', 'c', 'represented')
CHAIN = Pool('chain:fixture', 'c', 'represented')
CHARGER = {AA: -1, ATP: -1, EMPTY: -1, CHARGED: 1, AMP: 1, PPI: 1}


def transaction(recipe=None, **changes):
    arguments = {'stocks': {ATP: 3, AMP: 0, PPI: 0}, 'requested_extent': 2,
        'amount_basis': 'mol/cell', 'extent_basis': 'mol-event/cell', 'boundary_owners': {}}
    arguments.update(changes)
    return transact_event({ATP: -1, AMP: 1, PPI: 1} if recipe is None else recipe, **arguments)


def test_one_limiting_extent_preserves_whole_vector_and_input_maps():
    stocks = {ATP: 3, GTP: 4, AMP: 0, GDP: 0, PI: 0}
    recipe = {ATP: -2, GTP: -3, AMP: 2, GDP: 3, PI: 3}
    original_stocks, original_recipe = dict(stocks), dict(recipe)
    observed = transaction(recipe, stocks=stocks, requested_extent=2)
    assert observed['max_tracked_extent'] == observed['applied_extent'] == Fraction(4, 3)
    assert observed['shortfall_extent'] == Fraction(2, 3) and observed['limited'] is True
    assert observed['stocks_after'] == {ATP: Fraction(1, 3), GTP: Fraction(), AMP: Fraction(8, 3), GDP: Fraction(4), PI: Fraction(4)}
    assert observed['stock_changes'] == {pool: Fraction(coefficient)*Fraction(4, 3) for pool, coefficient in recipe.items()}
    assert stocks == original_stocks and recipe == original_recipe
    assert all(type(value) is Fraction for value in observed['stocks_after'].values())
    # Both substrates can reach the same bound; neither coordinate is clipped alone.
    tied = transaction({ATP: -2, GTP: -3}, stocks={ATP: 4, GTP: 6}, requested_extent=3)
    assert tied['max_tracked_extent'] == 2 and tied['stocks_after'] == {ATP: Fraction(), GTP: Fraction()}


def test_boundary_signs_are_obligations_and_not_unlimited_supply_claims():
    owners = {AA: 'external-amino-acid-account', EMPTY: 'tRNA-account', CHARGED: 'tRNA-account'}
    observed = transaction(CHARGER, boundary_owners=owners)
    assert observed['applied_extent'] == 2
    assert observed['boundary_changes'] == {AA: Fraction(-2), EMPTY: Fraction(-2), CHARGED: Fraction(2)}
    assert observed['boundary_owners'] == owners and observed['boundary_obligations_proven'] is False
    assert owners == {AA: 'external-amino-acid-account', EMPTY: 'tRNA-account', CHARGED: 'tRNA-account'}
    boundary_only = transaction({AA: -1, CHAIN: 1}, stocks={}, boundary_owners={AA: 'supply', CHAIN: 'sink'})
    assert boundary_only['max_tracked_extent'] is None and boundary_only['applied_extent'] == 2
    assert boundary_only['stocks_after'] == {} and boundary_only['boundary_changes'] == {AA: Fraction(-2), CHAIN: Fraction(2)}


@pytest.mark.parametrize('length', [1, 3])
def test_manufactured_native_charger_plus_translation_exact_cancellation(length):
    gtp = 2*(length-1)
    translation = {CHARGED: -length, EMPTY: length, GTP: -gtp, WATER: -(gtp+1),
        CHAIN: 1, GDP: gtp, PI: gtp, PROTON: length+gtp}
    expanded = dict(translation)
    for pool, coefficient in CHARGER.items(): expanded[pool] = expanded.get(pool, 0)+length*coefficient
    expected = {AA: -length, ATP: -length, CHARGED: 0, EMPTY: 0, AMP: length, PPI: length,
        GTP: -2*(length-1), WATER: -(2*length-1), CHAIN: 1,
        GDP: 2*(length-1), PI: 2*(length-1), PROTON: 3*length-2}
    assert expanded == expected
    stocks = {pool: 100 if coefficient < 0 else 0 for pool, coefficient in expanded.items()}
    observed = transaction(expanded, stocks=stocks, requested_extent=Fraction(3, 2))
    assert observed['applied_extent'] == Fraction(3, 2)
    assert observed['stock_changes'] == {pool: Fraction(coefficient)*Fraction(3, 2) for pool, coefficient in expected.items()}
    # Formal phosphate groups balance; this selects a declared native charger,
    # not a lower bound over every feasible biochemical route.
    phosphate = {ATP: 3, AMP: 1, PPI: 2, GTP: 3, GDP: 2, PI: 1}
    assert sum(coefficient*phosphate.get(pool, 0) for pool, coefficient in expanded.items()) == 0


def test_missing_products_overlap_and_unowned_zero_terms_fail_even_zero_extent():
    with pytest.raises(ValueError): transaction(stocks={ATP: 3, AMP: 0})
    with pytest.raises(ValueError): transaction(boundary_owners={PPI: 'sink'})
    with pytest.raises(ValueError): transaction({ATP: 0, PPI: 0}, stocks={ATP: 0}, requested_extent=0)
    with pytest.raises(ValueError): transaction({ATP: -1}, stocks={ATP: 1}, boundary_owners={PPI: ' '})
    with pytest.raises(ValueError): transaction({ATP: -1}, stocks={ATP: 1}, boundary_owners={'PPI': 'sink'})


def test_explicit_zero_noop_and_reversed_signed_recipe():
    observed = transaction({ATP: 0, AMP: 0}, stocks={ATP: 0, AMP: 0}, requested_extent=7)
    assert observed['max_tracked_extent'] is None and observed['applied_extent'] == 7
    assert observed['stocks_after'] == observed['stock_changes'] == {ATP: Fraction(), AMP: Fraction()}
    stopped = transaction(stocks={ATP: 0, AMP: 0, PPI: 0})
    assert stopped['max_tracked_extent'] == stopped['applied_extent'] == 0 and stopped['limited'] is True
    reversed_event = transaction({ATP: 1, AMP: -1, PPI: -1}, stocks={ATP: 0, AMP: 3, PPI: 4})
    assert reversed_event['stocks_after'] == {ATP: Fraction(2), AMP: Fraction(1), PPI: Fraction(2)}


def test_literal_identity_coordinates_and_separate_units_never_convert():
    for substitute in (Pool('ATP', 'n', 'free'), Pool('ATP', 'c', 'total'), Pool('NTP', 'c', 'free')):
        with pytest.raises(ValueError): transaction({substitute: -1}, requested_extent=0)
    for basis in ('M', 'mmol/gDW', 'mol-event/cell', None):
        with pytest.raises(ValueError): transaction(amount_basis=basis)
    for basis in ('mol/cell', 'mol/cell/second', None):
        with pytest.raises(ValueError): transaction(extent_basis=basis)
    with pytest.raises(ValueError): transaction({'ATP': -1})
    with pytest.raises(ValueError): transaction({})
    with pytest.raises(ValueError): transaction(stocks={'ATP': 1})


@pytest.mark.parametrize('invalid', [True, False, math.nan, math.inf, -math.inf, '1', 1j])
def test_invalid_scalars_fail_before_any_stock_change(invalid):
    with pytest.raises(ValueError): transaction(requested_extent=invalid)
    with pytest.raises(ValueError): transaction(stocks={ATP: invalid, AMP: 0, PPI: 0})
    with pytest.raises(ValueError): transaction({ATP: invalid}, stocks={ATP: 1})


def test_negative_inputs_and_finite_binary_float_exactness():
    with pytest.raises(ValueError): transaction(requested_extent=-1)
    with pytest.raises(ValueError): transaction(stocks={ATP: -1, AMP: 0, PPI: 0})
    observed = transaction({ATP: -0.1, AMP: 0.2}, stocks={ATP: 0.3, AMP: 0.0}, requested_extent=0.2)
    assert observed['applied_extent'] == Fraction.from_float(0.2)
    assert observed['stock_changes'][ATP] == -Fraction.from_float(0.1)*Fraction.from_float(0.2)
    assert observed['stocks_after'][ATP] == Fraction.from_float(0.3)-Fraction.from_float(0.1)*Fraction.from_float(0.2)
    assert observed['stock_changes'][ATP] != -Fraction(1, 50)
