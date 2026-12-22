"""Physical chemistry and feasible-flux witnesses for the expression coupling."""

import math
from decimal import Decimal

import cobra
import numpy as np
import pytest

from vhcell.biosynthesis import (AA_BINDINGS, CURRENCIES, build_protein_task,
                                capacity_endpoints, flux_witness, mass_flux_from_mol_s)


def toy_model():
    model = cobra.Model("closed_chemistry_with_explicit_feed")
    formulas = {
        "A": ("C3H7NO2", 0, "C3H7NOR", 1),
        "K": ("C6H15N2O2", 1, "C6H15N2OR", 2),
    }
    for symbol, (formula, charge, charged_formula, charged_charge) in formulas.items():
        free, charged, empty, name = AA_BINDINGS[symbol]
        model.add_metabolites([
            cobra.Metabolite(free, name=name, compartment="c", formula=formula, charge=charge),
            cobra.Metabolite(charged, compartment="c", formula=charged_formula, charge=charged_charge),
            cobra.Metabolite(empty, compartment="c", formula="RH", charge=0),
        ])
    for _, (identifier, formula, charge) in CURRENCIES.items():
        model.add_metabolites([cobra.Metabolite(identifier, compartment="c", formula=formula, charge=charge)])
    for symbol in formulas:
        free, charged, empty, _ = AA_BINDINGS[symbol]
        reaction = cobra.Reaction("charge_" + symbol, lower_bound=0, upper_bound=1000)
        reaction.add_metabolites({model.metabolites.get_by_id(free): -1,
            model.metabolites.get_by_id(empty): -1, model.metabolites.get_by_id(charged): 1,
            model.metabolites.get_by_id(CURRENCIES['ATP'][0]): -1,
            model.metabolites.get_by_id(CURRENCIES['AMP'][0]): 1,
            model.metabolites.get_by_id(CURRENCIES['PPi'][0]): 1})
        model.add_reactions([reaction])
    for identifier, bound in [(AA_BINDINGS['A'][0], 10), (AA_BINDINGS['K'][0], 10),
                              (CURRENCIES['ATP'][0], 6), (CURRENCIES['GTP'][0], 100),
                              (CURRENCIES['water'][0], 1000)]:
        source = cobra.Reaction("feed_" + identifier, lower_bound=0, upper_bound=bound)
        source.add_metabolites({model.metabolites.get_by_id(identifier): 1})
        model.add_reactions([source])
    for key in ["AMP", "PPi", "GDP", "Pi", "proton"]:
        sink = cobra.Reaction("out_" + key, lower_bound=0, upper_bound=1000)
        sink.add_metabolites({model.metabolites.get_by_id(CURRENCIES[key][0]): -1})
        model.add_reactions([sink])
    model.add_reactions([cobra.Reaction("MAR13082"), cobra.Reaction("MAR10062")])
    return model


def test_charged_translation_balances_atoms_charge_and_single_charging_cost():
    original = toy_model()
    task, audit = build_protein_task(original, {"A": 2, "K": 1}, label="TEST")
    chain = task.metabolites.get_by_id(audit['chain_metabolite'])
    assert chain.formula == "C12H25N4O4"
    assert chain.charge == 1
    reaction = task.reactions.get_by_id(audit['translation_reaction'])
    assert reaction.check_mass_balance() == {}
    assert CURRENCIES['ATP'][0] not in {m.id for m in reaction.metabolites}
    assert reaction.metabolites[task.metabolites.get_by_id(CURRENCIES['GTP'][0])] == -4
    assert len(original.reactions) + 2 == len(task.reactions)
    assert original.reactions.get_by_id("MAR13082").bounds != (0, 0)


def test_capacity_and_tiny_requested_flux_have_an_explicit_convex_witness():
    model, audit = build_protein_task(toy_model(), {"A": 2, "K": 1}, label="TEST")
    endpoints = capacity_endpoints(model, audit)
    assert endpoints['capacity'] == pytest.approx(2)  # six ATP / three residues
    for rate in [0, 1e-10, 0.7, 2]:
        witness = flux_witness(endpoints, rate)
        assert witness['admitted']
        assert witness['fluxes'][audit['translation_reaction']] == pytest.approx(rate, abs=1e-20)
        assert witness['maximum_balance_residual'] < 1e-12
        assert witness['maximum_bound_violation'] < 1e-12
    assert not flux_witness(endpoints, 2.1)['admitted']


def test_no_atp_feed_means_no_synthesis_even_when_all_amino_acids_are_present():
    source = toy_model()
    source.reactions.get_by_id('feed_' + CURRENCIES['ATP'][0]).bounds = (0, 0)
    model, audit = build_protein_task(source, {'A': 2, 'K': 1}, label='TEST')
    endpoints = capacity_endpoints(model, audit)
    assert endpoints['capacity'] == pytest.approx(0, abs=1e-12)
    assert not flux_witness(endpoints, 1e-10)['admitted']


def test_optimal_status_does_not_certify_an_unbalanced_solver_endpoint(monkeypatch):
    model, audit = build_protein_task(toy_model(), {'A': 2, 'K': 1}, label='TEST')
    original = cobra.Model.optimize
    calls = 0
    def incorrect_optimum(solver_model, *args, **kwargs):
        nonlocal calls
        solution = original(solver_model, *args, **kwargs)
        calls += 1
        if calls == 1:
            solution.fluxes['feed_' + AA_BINDINGS['A'][0]] += 0.01
        return solution
    monkeypatch.setattr(cobra.Model, 'optimize', incorrect_optimum)
    endpoints = capacity_endpoints(model, audit)
    assert endpoints['capacity'] is None
    assert not flux_witness(endpoints, 1e-10)['admitted']


def test_positive_capacity_below_resolution_is_unresolved_not_zero(monkeypatch):
    model, audit = build_protein_task(toy_model(), {'A': 2, 'K': 1}, label='TEST')
    original = cobra.Model.optimize
    calls = 0
    def underresolved_optimum(solver_model, *args, **kwargs):
        nonlocal calls
        solution = original(solver_model, *args, **kwargs)
        calls += 1
        if calls == 2:
            solution.fluxes *= 1e-11
        return solution
    monkeypatch.setattr(cobra.Model, 'optimize', underresolved_optimum)
    endpoints = capacity_endpoints(model, audit)
    assert endpoints['capacity'] is None
    assert endpoints['certificate_status'] == 'positive_capacity_below_resolution'


def test_fixed_zero_isoform_rates_are_eliminated_then_lifted_exactly(monkeypatch):
    model, other = build_protein_task(toy_model(), {'A': 2, 'K': 1}, label='OTHER')
    model, target = build_protein_task(model, {'A': 1, 'K': 2}, label='TARGET')
    fixed = [other[key] for key in ['translation_reaction', 'delivery_reaction']]
    for name in fixed:
        model.reactions.get_by_id(name).bounds = (0, 0)
    original = cobra.Model.optimize
    def drifting_fixed_column(solver_model, *args, **kwargs):
        solution = original(solver_model, *args, **kwargs)
        for name in fixed:
            if name in solver_model.reactions:
                solution.fluxes[name] += 1e-17
        return solution
    monkeypatch.setattr(cobra.Model, 'optimize', drifting_fixed_column)
    endpoints = capacity_endpoints(model, target)
    for name in fixed:
        index = endpoints['_reaction_ids'].index(name)
        assert endpoints['_zero_fluxes'][index] == 0
        assert endpoints['_capacity_fluxes'][index] == 0


@pytest.mark.parametrize('scale', [1, 3, 3000])
def test_objective_units_do_not_rescale_physical_event_flux_or_bounds(scale):
    model, audit = build_protein_task(toy_model(), {'A': 2, 'K': 1}, label='TEST')
    original_bounds = [reaction.bounds for reaction in model.reactions]
    original_objective = str(model.objective.expression)
    endpoint = capacity_endpoints(model, audit, objective_scale=scale, compute_upper_bound=True)
    assert endpoint['capacity'] == pytest.approx(2)
    assert endpoint['maximization_objective_scale'] == scale
    assert endpoint['solver_objective_value'] == pytest.approx(2 * scale)
    assert Decimal(endpoint['weak_dual_upper_bound']['physical_rate_decimal']) >= Decimal(2)
    assert float(endpoint['weak_dual_upper_bound']['upper_minus_numerical_primal_decimal']) < 1e-10
    assert [reaction.bounds for reaction in model.reactions] == original_bounds
    assert str(model.objective.expression) == original_objective


@pytest.mark.parametrize('scale', [0, -1, math.inf, math.nan, True, '3', 10**400])
def test_objective_normalization_requires_a_finite_positive_real_scale(scale):
    model, audit = build_protein_task(toy_model(), {'A': 2, 'K': 1}, label='TEST')
    with pytest.raises(ValueError):
        capacity_endpoints(model, audit, objective_scale=scale)


@pytest.mark.parametrize('counts', [{}, {'X': 1}, {'A': -1}, {'A': 0}, {'A': 0.5}, {'A': True}])
def test_undefined_or_noninteger_composition_is_rejected(counts):
    with pytest.raises(ValueError):
        build_protein_task(toy_model(), counts, label='TEST')


def test_source_chemical_identity_and_charge_are_required():
    source = toy_model()
    source.metabolites.get_by_id(CURRENCIES['GTP'][0]).charge = None
    with pytest.raises(ValueError):
        build_protein_task(source, {'A': 2, 'K': 1}, label='TEST')


def test_amount_to_gdw_rate_has_no_hidden_avogadro_or_volume_factor():
    assert mass_flux_from_mol_s(1e-20, dry_mass_pg=397) == pytest.approx(1e-20 * 3.6e6 / 3.97e-10)
    for mass in [0, -1, math.inf]:
        with pytest.raises(ValueError):
            mass_flux_from_mol_s(1, dry_mass_pg=mass)
