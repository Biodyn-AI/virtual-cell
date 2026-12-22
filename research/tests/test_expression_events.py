"""Native RNA and protein births have independent cumulative amount owners."""

import antimony
import libsbml
import numpy as np
import pytest

from vhcell.expression_events import BirthEvent, NativeBirthEvents, simulate_birth_events


def fixture():
    text = '''model regulated()
      compartment Cytoplasm=2;
      species Signal in Cytoplasm, m_X in Cytoplasm, Protein in Cytoplasm;
      Signal=5; m_X=3; Protein=10;
      kr=0.4; kp=0.5; ds=0.2; dr=0.1; dp=0.3;
      RNA_birth: -> m_X; kr*Signal*Cytoplasm;
      protein_birth: -> Protein; kp*m_X*Cytoplasm;
      signal_decay: Signal ->; ds*Signal*Cytoplasm;
      RNA_decay: m_X ->; dr*m_X*Cytoplasm;
      protein_decay: Protein ->; dp*Protein*Cytoplasm;
    end'''
    assert antimony.loadAntimonyString(text) >= 0, antimony.getLastError()
    document = libsbml.readSBMLFromString(antimony.getSBMLString('regulated'))
    model = document.getModel()
    definition = model.createUnitDefinition()
    definition.setId('nanomole')
    unit = definition.createUnit()
    unit.setKind(libsbml.UNIT_KIND_MOLE)
    unit.setExponent(1)
    unit.setScale(-9)
    unit.setMultiplier(1)
    model.setSubstanceUnits('nanomole')
    model.setTimeUnits('second')
    model.setVolumeUnits('litre')
    model.getCompartment('Cytoplasm').setUnits('litre')
    for species in model.getListOfSpecies():
        species.setSubstanceUnits('nanomole')
    for reaction in model.getListOfReactions():
        reaction.setReversible(False)
    return document


EVENTS = (BirthEvent('RNA', 'RNA_birth', 'm_X'), BirthEvent('protein', 'protein_birth', 'Protein'))


def test_all_native_derivatives_are_bitwise_unchanged_and_gross_birth_is_separate():
    rhs = NativeBirthEvents(libsbml.writeSBMLToString(fixture()), {}, EVENTS)
    evaluated = rhs(0, rhs.initial_state)
    np.testing.assert_array_equal(evaluated[:-2], rhs.base(0, rhs.initial_state[:-2]))
    np.testing.assert_allclose(evaluated[-2:], [2, 1.5])
    assert evaluated[rhs.base.species.index('Protein')] < 0


def test_signal_driven_RNA_and_repeated_translation_match_independent_analytic_integrals():
    times = np.linspace(0, 20, 81)
    trace = simulate_birth_events(libsbml.writeSBMLToString(fixture()), {}, times, EVENTS, rtol=1e-9)
    rna = 3*np.exp(-.1*times) + 2*(np.exp(-.2*times)-np.exp(-.1*times))/(.1-.2)
    integrated_rna_birth = 2*(-np.expm1(-.2*times))/.2
    integrated_rna_stock = 3*(-np.expm1(-.1*times))/.1 + 2/(.1-.2)*(
        (-np.expm1(-.2*times))/.2 - (-np.expm1(-.1*times))/.1)
    np.testing.assert_allclose(trace['native_concentrations'][:, trace['species'].index('m_X')], rna, rtol=2e-8)
    np.testing.assert_allclose(trace['cumulative_birth_mol'][:, 0], integrated_rna_birth*2e-9, rtol=2e-8, atol=1e-18)
    np.testing.assert_allclose(trace['cumulative_birth_mol'][:, 1], .5*integrated_rna_stock*2e-9, rtol=2e-8, atol=1e-18)
    assert trace['cumulative_birth_mol'][-1, 1] != trace['cumulative_birth_mol'][-1, 0]


@pytest.mark.parametrize('corruption', ['wrong_unit', 'wrong_extent_unit', 'nuclear_product',
    'two_products', 'consumes_resource', 'double_product', 'clamped_product', 'reversible_birth'])
def test_unreviewed_or_already_resource_paying_births_are_rejected(corruption):
    document = fixture()
    model = document.getModel()
    if corruption == 'wrong_unit':
        model.getSpecies('Signal').setSubstanceUnits('mole')
    elif corruption == 'wrong_extent_unit':
        model.setExtentUnits('mole')
    elif corruption == 'nuclear_product':
        model.getSpecies('m_X').setCompartment('Nucleus')
    elif corruption == 'two_products':
        extra = model.getReaction('RNA_birth').createProduct()
        extra.setSpecies('Signal')
        extra.setStoichiometry(1)
        extra.setConstant(True)
    elif corruption == 'consumes_resource':
        extra = model.getReaction('RNA_birth').createReactant()
        extra.setSpecies('Signal')
        extra.setStoichiometry(1)
        extra.setConstant(True)
    elif corruption == 'double_product':
        model.getReaction('RNA_birth').getProduct(0).setStoichiometry(2)
    elif corruption == 'clamped_product':
        model.getSpecies('m_X').setBoundaryCondition(True)
    else:
        model.getReaction('RNA_birth').setReversible(True)
    with pytest.raises(ValueError):
        NativeBirthEvents(libsbml.writeSBMLToString(document), {}, EVENTS)


def test_duplicate_owners_and_invalid_arrays_are_rejected_before_native_evaluation(monkeypatch):
    text = libsbml.writeSBMLToString(fixture())
    with pytest.raises(ValueError):
        NativeBirthEvents(text, {}, (EVENTS[0], EVENTS[0]))
    rhs = NativeBirthEvents(text, {}, EVENTS)
    monkeypatch.setattr(rhs, 'base', lambda *args: pytest.fail('Invalid state reached native evaluation'))
    for state in [np.zeros(2), np.zeros((1, 5)), np.full(5, np.nan)]:
        with pytest.raises(ValueError):
            rhs(0, state)
    with pytest.raises(ValueError):
        rhs(np.inf, rhs.initial_state)


@pytest.mark.parametrize('event', [BirthEvent('one', [], 'm_X'), BirthEvent('one', 'RNA_birth', None)])
def test_event_identifiers_must_be_nonempty_strings(event):
    with pytest.raises(ValueError):
        NativeBirthEvents(libsbml.writeSBMLToString(fixture()), {}, (event,))


@pytest.mark.parametrize('law_owner', ['RNA_birth', 'RNA_decay'])
def test_hidden_reaction_rate_dependencies_are_rejected(law_owner):
    document = fixture()
    document.getModel().getReaction(law_owner).getKineticLaw().setMath(libsbml.parseL3Formula('signal_decay'))
    with pytest.raises(ValueError, match='reaction-rate'):
        NativeBirthEvents(libsbml.writeSBMLToString(document), {}, EVENTS)
