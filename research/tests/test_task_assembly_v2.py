"""Tiny chemistry only: exact naive/assembled equality with all solves forbidden."""
from copy import deepcopy

import cobra
from cobra.util.array import create_stoichiometric_matrix
from cobra.util.solver import linear_reaction_coefficients
import numpy as np
import pytest
from optlang.glpk_interface import Model as GlpkModel

from vhcell.biosynthesis import AA_BINDINGS, CURRENCIES, build_protein_task
from vhcell.rna_biosynthesis import NTP_BINDINGS, PPI_BINDING, build_rna_task
from vhcell.task_assembly_v2 import assemble_reference_tasks


@pytest.fixture(autouse=True)
def no_optimization(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('No optimization is authorized in assembly fixtures')
    monkeypatch.setattr(cobra.Model, 'optimize', forbidden)
    monkeypatch.setattr(GlpkModel, 'optimize', forbidden)


def native_fixture():
    model = cobra.Model('tiny_native_with_unrelated_chemistry')
    for symbol, formula, charge, charged_formula, charged_charge in [
            ('A', 'C3H7NO2', 0, 'C3H7NOR', 1),
            ('K', 'C6H15N2O2', 1, 'C6H15N2OR', 2)]:
        free, charged, empty, name = AA_BINDINGS[symbol]
        model.add_metabolites([
            cobra.Metabolite(free, name=name, formula=formula, charge=charge, compartment='c'),
            cobra.Metabolite(charged, formula=charged_formula, charge=charged_charge, compartment='c'),
            cobra.Metabolite(empty, formula='RH', charge=0, compartment='c')])
    for identifier, formula, charge in CURRENCIES.values():
        model.add_metabolites([cobra.Metabolite(identifier, formula=formula, charge=charge, compartment='c')])
    for identifier, name, formula, charge in [*NTP_BINDINGS.values(), PPI_BINDING]:
        model.add_metabolites([cobra.Metabolite(identifier+'n', name=name, formula=formula, charge=charge, compartment='n')])
    extra = cobra.Metabolite('native_only', name='untouched', formula='H2O', charge=0, compartment='c')
    extra.annotation = {'fixture': 'native annotation'}
    model.add_metabolites([extra])
    for identifier, bounds, coefficient in [('MAR13082', (.25, 5), -1), ('MAR10062', (-2, 9), 1)]:
        reaction = cobra.Reaction(identifier, name='real background '+identifier,
            lower_bound=bounds[0], upper_bound=bounds[1])
        reaction.add_metabolites({extra: coefficient})
        model.add_reactions([reaction])
    feed = cobra.Reaction('native_feed', lower_bound=-3, upper_bound=17)
    feed.add_metabolites({extra: 2})
    model.add_reactions([feed]); model.objective = feed
    model.notes = {'native': 'must remain'}
    return model


def references(count=80, protein_first=False):
    refs = []
    for i in range(count):
        rna = (i % 2 == 0) != protein_first
        refs.append({'event': 'owner_'+str(i), 'kind': 'RNA' if rna else 'protein',
            'counts': {'A': i % 4+1, 'C': i % 3, 'G': 1, 'U': 2} if rna else {'A': 2, 'K': i % 3}})
    return refs


def naive(native, refs):
    audits = []
    for i, ref in enumerate(refs):
        if ref['kind'] == 'RNA':
            native, audit = build_rna_task(native, ref['counts'], label='CYTO80_'+str(i), compartment='n')
            audit = {'translation_reaction': audit['polymerization_reaction'], **audit}
        else:
            native, audit = build_protein_task(native, ref['counts'], label='CYTO80_'+str(i))
        audits.append({'event': ref['event'], **audit})
    return native, audits


def model_signature(model):
    return {'metabolites': [(m.id, m.name, m.formula, m.charge, m.compartment,
        deepcopy(m.notes), deepcopy(m.annotation)) for m in model.metabolites],
        'reactions': [(r.id, r.name, r.bounds, r.gene_reaction_rule, r.subsystem,
            deepcopy(r.notes), deepcopy(r.annotation)) for r in model.reactions],
        'objective': {r.id: v for r, v in linear_reaction_coefficients(model).items()},
        'notes': deepcopy(model.notes)}


@pytest.mark.parametrize('protein_first', [False, True])
def test_mixed_eighty_matches_naive_every_field_and_audit(protein_first):
    refs = references(protein_first=protein_first)
    expected, expected_audits = naive(native_fixture(), refs)
    actual = native_fixture(); original = actual
    actual, audits = assemble_reference_tasks(actual, refs)
    assert actual is original
    assert model_signature(actual) == model_signature(expected)
    np.testing.assert_array_equal(create_stoichiometric_matrix(actual), create_stoichiometric_matrix(expected))
    assert audits == expected_audits
    assert audits[0]['disabled_background'][0]['old_bounds'] == [.25, 5]
    assert audits[0]['disabled_background'][1]['old_bounds'] == [-2, 9]
    assert all(change['old_bounds'] == [0, 0] for a in audits[1:] for change in a['disabled_background'])


def test_never_copies_native_or_accumulates_tasks_in_template(monkeypatch):
    native = native_fixture(); original_copy = cobra.Model.copy; sizes = []
    def checked_copy(model):
        assert model is not native, 'Full owned native must never be copied'
        assert not any(m.id.startswith('VHC_') for m in model.metabolites)
        assert [r.id for r in model.reactions] == ['MAR13082', 'MAR10062']
        sizes.append((len(model.metabolites), len(model.reactions)))
        return original_copy(model)
    monkeypatch.setattr(cobra.Model, 'copy', checked_copy)
    assemble_reference_tasks(native, references())
    assert len(sizes) == 80 and len(set(sizes)) == 1


@pytest.mark.parametrize('kind', ['metabolite', 'task', 'drain'])
def test_late_identifier_collision_rejected_before_native_mutation(kind):
    native = native_fixture()
    if kind == 'metabolite':
        native.add_metabolites([cobra.Metabolite('VHC_CYTO80_78_RNA5PPP_n')])
    else:
        suffix = 'translation' if kind == 'task' else 'delivery'
        native.add_reactions([cobra.Reaction('VHC_CYTO80_79_'+suffix)])
    before = model_signature(native); matrix = create_stoichiometric_matrix(native)
    with pytest.raises(ValueError):
        assemble_reference_tasks(native, references())
    assert model_signature(native) == before
    np.testing.assert_array_equal(create_stoichiometric_matrix(native), matrix)


@pytest.mark.parametrize('corruption', ['missing_background', 'wrong_RNA_charge', 'wrong_protein_charge',
    'wrong_AA_name', 'missing_tRNA', 'invalid_late_counts'])
def test_native_or_reference_guards_leave_owned_model_unchanged(corruption):
    native = native_fixture(); refs = references()
    if corruption == 'missing_background':
        native.remove_reactions(['MAR10062'])
    elif corruption == 'wrong_RNA_charge':
        native.metabolites.get_by_id('MAM01371n').charge = -3
    elif corruption == 'wrong_protein_charge':
        native.metabolites.get_by_id(CURRENCIES['GTP'][0]).charge = None
    elif corruption == 'wrong_AA_name':
        native.metabolites.get_by_id(AA_BINDINGS['A'][0]).name = 'not alanine'
    elif corruption == 'missing_tRNA':
        native.remove_metabolites([native.metabolites.get_by_id(AA_BINDINGS['K'][2])])
    else:
        refs[-1]['counts'] = {'A': True}
    before = model_signature(native)
    with pytest.raises(ValueError):
        assemble_reference_tasks(native, refs)
    assert model_signature(native) == before


def test_fresh_tokens_and_reactions_are_owned_by_native():
    native, audits = assemble_reference_tasks(native_fixture(), references(2))
    for audit in audits:
        for name in (audit['translation_reaction'], audit['delivery_reaction']):
            reaction = native.reactions.get_by_id(name)
            assert reaction.model is native
            assert all(m.model is native for m in reaction.metabolites)
    assert native.metabolites.get_by_id('native_only').annotation == {'fixture': 'native annotation'}


def test_empty_and_oversize_reference_lists():
    native = native_fixture(); before = model_signature(native)
    result, audits = assemble_reference_tasks(native, [])
    assert result is native and audits == [] and model_signature(native) == before
    with pytest.raises(ValueError):
        assemble_reference_tasks(native, references(81))
