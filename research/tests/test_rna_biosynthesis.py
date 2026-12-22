"""Reference RNA polymerization preserves terminal phosphate chemistry."""

import cobra
import pytest

from vhcell.rna_biosynthesis import build_rna_task


def toy_model(compartment='n'):
    model = cobra.Model('explicit_nucleotide_feed')
    chemistry = {
        'MAM01371': ('ATP', 'C10H12N5O13P3', -4),
        'MAM01623': ('CTP', 'C9H12N3O14P3', -4),
        'MAM02034': ('GTP', 'C10H12N5O14P3', -4),
        'MAM03130': ('UTP', 'C9H11N2O15P3', -4),
        'MAM02759': ('PPi', 'HO7P2', -3),
    }
    for base_id, (name, formula, charge) in chemistry.items():
        metabolite = cobra.Metabolite(base_id+compartment, name=name,
            compartment=compartment, formula=formula, charge=charge)
        model.add_metabolites([metabolite])
        reaction = cobra.Reaction('boundary_'+name, lower_bound=0,
                                  upper_bound=4 if name == 'ATP' else 1000)
        reaction.add_metabolites({metabolite: -1 if name == 'PPi' else 1})
        model.add_reactions([reaction])
    model.add_reactions([cobra.Reaction('MAR13082'), cobra.Reaction('MAR10062')])
    return model


@pytest.mark.parametrize('compartment', ['n', 'c'])
def test_four_base_rna_balances_and_returns_one_ppi_per_bond(compartment):
    original = toy_model(compartment)
    model, audit = build_rna_task(original, dict(A=1, C=1, G=1, U=1),
                                  label='FOUR', compartment=compartment)
    reaction = model.reactions.get_by_id(audit['polymerization_reaction'])
    polymer = model.metabolites.get_by_id(audit['polymer_metabolite'])
    assert polymer.formula == 'C38H44N15O35P6'
    assert polymer.charge == -7
    assert reaction.check_mass_balance() == {}
    assert reaction.metabolites[model.metabolites.get_by_id('MAM02759'+compartment)] == 3
    assert len(reaction.metabolites) == 6  # four NTPs, polymer, PPi; no added energy sink
    assert audit['ntp_molecules_per_reference_transcript'] == 4
    assert audit['ppi_molecules_per_reference_transcript'] == 3
    assert len(model.reactions) == len(original.reactions)+2
    assert original.reactions.get_by_id('MAR13082').bounds != (0, 0)
    assert model.reactions.get_by_id('MAR13082').bounds == (0, 0)
    assert model.reactions.get_by_id('MAR10062').bounds == (0, 0)


def test_one_base_reference_retains_the_entire_initiating_ntp():
    model, audit = build_rna_task(toy_model(), {'A': 1}, label='ONE', compartment='n')
    polymer = model.metabolites.get_by_id(audit['polymer_metabolite'])
    reaction = model.reactions.get_by_id(audit['polymerization_reaction'])
    assert polymer.formula == 'C10H12N5O13P3'
    assert polymer.charge == -4
    assert len(reaction.metabolites) == 2
    assert audit['ppi_molecules_per_reference_transcript'] == 0
    assert reaction.check_mass_balance() == {}


def test_task_can_reuse_existing_capacity_interface_with_an_explicit_adapter():
    from vhcell.biosynthesis import capacity_endpoints, flux_witness
    model, audit = build_rna_task(toy_model(), dict(A=1, C=1, G=1, U=1),
                                  label='FOUR', compartment='n')
    endpoints = capacity_endpoints(model, {
        'translation_reaction': audit['polymerization_reaction'],
        'delivery_reaction': audit['delivery_reaction'],
    })
    assert endpoints['capacity'] == pytest.approx(4)
    assert flux_witness(endpoints, 1e-11, include_fluxes=False)['admitted']
    assert not flux_witness(endpoints, 4.1, include_fluxes=False)['admitted']


@pytest.mark.parametrize('counts', [{}, {'A': 0}, {'T': 1}, {'N': 2}, {'A': -1},
                                    {'A': 1.5}, {'A': True}, {'A': 1_000_001}])
def test_undefined_or_out_of_scope_counts_are_rejected(counts):
    with pytest.raises(ValueError):
        build_rna_task(toy_model(), counts, label='BAD', compartment='n')


@pytest.mark.parametrize('corruption', ['wrong_ntp_charge', 'wrong_ppi_formula',
                                       'missing_ntp', 'wrong_compartment'])
def test_native_currency_identity_must_match(corruption):
    model = toy_model()
    if corruption == 'wrong_ntp_charge':
        model.metabolites.get_by_id('MAM01371n').charge = -3
    elif corruption == 'wrong_ppi_formula':
        model.metabolites.get_by_id('MAM02759n').formula = 'P2O7'
    elif corruption == 'missing_ntp':
        model.remove_metabolites([model.metabolites.get_by_id('MAM03130n')])
    else:
        model.metabolites.get_by_id('MAM01623n').compartment = 'c'
    with pytest.raises(ValueError):
        build_rna_task(model, dict(A=1, C=1, G=1, U=1), label='BAD', compartment='n')


def test_duplicate_accounting_task_is_rejected():
    model, _ = build_rna_task(toy_model(), {'A': 1}, label='SAME', compartment='n')
    with pytest.raises(ValueError):
        build_rna_task(model, {'A': 1}, label='SAME', compartment='n')


def test_compartment_is_explicit_and_limited_to_audited_locations():
    with pytest.raises(ValueError):
        build_rna_task(toy_model(), {'A': 1}, label='BAD', compartment='m')
