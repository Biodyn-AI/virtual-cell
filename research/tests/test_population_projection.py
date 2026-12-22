"""Fixed identical-cell projection keeps medium concentration intensive."""

import hashlib

import antimony
import libsbml
import numpy as np
import pytest
import roadrunner

from vhcell.population_projection import (
    extracellular_amounts, project_native_population, project_population,
)


def fixture():
    source = '''model population_toy()
      compartment Cytoplasm=2, Extracellular=8;
      species E in Extracellular, R in Cytoplasm, C in Cytoplasm;
      E=3; R=4; C=1; kf=.5; kr=.2;
      bind: E+R -> C; kf*E*R*Cytoplasm;
      release: C -> E+R; kr*C*Cytoplasm;
    end'''
    assert antimony.loadAntimonyString(source) >= 0, antimony.getLastError()
    document = libsbml.readSBMLFromString(antimony.getSBMLString('population_toy'))
    model = document.getModel()
    definition = model.createUnitDefinition(); definition.setId('nanomole')
    unit = definition.createUnit(); unit.setKind(libsbml.UNIT_KIND_MOLE)
    unit.setExponent(1); unit.setScale(-9); unit.setMultiplier(1)
    model.setSubstanceUnits('nanomole'); model.setTimeUnits('second'); model.setVolumeUnits('litre')
    for compartment in model.getListOfCompartments(): compartment.setUnits('litre')
    for species in model.getListOfSpecies(): species.setSubstanceUnits('nanomole')
    for reaction in model.getListOfReactions(): reaction.setReversible(False)
    return document


def xml(document):
    return libsbml.writeSBMLToString(document)


def test_only_extracellular_volume_changes_and_canonical_restoration_is_exact():
    source = xml(fixture()); before = hashlib.sha256(source.encode()).hexdigest()
    candidate, metadata = project_population(source, cells=2, medium_volume_litre=8)
    transformed = libsbml.readSBMLFromString(candidate); model = transformed.getModel()
    assert model.getCompartment('Extracellular').getSize() == 4
    assert model.getCompartment('Cytoplasm').getSize() == 2
    assert model.getId() == 'population_toy'
    model.getCompartment('Extracellular').setSize(8)
    assert xml(transformed) == source
    assert hashlib.sha256(source.encode()).hexdigest() == before == metadata['source_sha256']
    assert hashlib.sha256(candidate.encode()).hexdigest() == metadata['candidate_sha256']
    assert metadata['only_extracellular_size_changed'] is True
    assert metadata['source_relative_extracellular_RHS_scale'] == 2


def test_equal_density_controls_return_original_source_bytes():
    source = xml(fixture())
    for cells, volume in [(1, 8), (2, 16)]:
        candidate, metadata = project_population(source, cells=cells, medium_volume_litre=volume)
        assert candidate == source
        assert metadata['candidate_sha256'] == metadata['source_sha256']
        assert metadata['effective_extracellular_volume_litre'] == 8


def test_fixed_state_extents_and_cell_rows_preserve_closed_ligand_receptor_balance():
    source = xml(fixture())
    candidate, metadata = project_population(source, cells=2, medium_volume_litre=8)
    original, projected = roadrunner.RoadRunner(source), roadrunner.RoadRunner(candidate)
    ids = list(original.model.getFloatingSpeciesIds())
    assert ids == list(projected.model.getFloatingSpeciesIds())
    np.testing.assert_array_equal(original.model.getReactionRates(), projected.model.getReactionRates())
    before, after = [np.asarray(rr.model.getFloatingSpeciesConcentrationRates()) for rr in [original, projected]]
    for name in ['R', 'C']: assert after[ids.index(name)] == before[ids.index(name)]
    assert after[ids.index('E')] == 2*before[ids.index('E')]
    # One shared medium plus N copies of intracellular bound ligand. Neither
    # this identity nor the receptor identity requires a trajectory solve.
    assert 8*after[ids.index('E')]+2*2*after[ids.index('C')] == 0
    assert 2*(after[ids.index('R')]+after[ids.index('C')]) == 0
    assert metadata['external_amount_ownership'] == 'per-cell allocated share of one shared well'


def test_allocated_amount_is_distinct_from_the_true_shared_well_amount():
    _, metadata = project_population(xml(fixture()), cells=2, medium_volume_litre=8)
    amounts = extracellular_amounts({'E': 3}, metadata)
    assert amounts['per_cell_allocated_mol']['E'] == pytest.approx(12e-9)
    assert amounts['shared_well_mol']['E'] == pytest.approx(24e-9)
    assert amounts['shared_well_mol']['E'] == 2*amounts['per_cell_allocated_mol']['E']
    assert amounts['shared_concentration_nM'] == {'E': 3}


@pytest.mark.parametrize('cells, volume', [
    (0, 8), (-1, 8), (True, 8), (1., 8), (np.nan, 8),
    (1, 0), (1, -1), (1, np.inf), (1, np.nan), (1, True), (1, '8'),
    (10**1000, 8), (2, 1e-323),
])
def test_explicit_finite_resolved_population_context_is_required(cells, volume):
    with pytest.raises(ValueError): project_population(xml(fixture()), cells=cells, medium_volume_litre=volume)


@pytest.mark.parametrize('mutation', [
    'volume_kinetics', 'rate_of', 'delay', 'rule', 'event', 'initial_assignment', 'function',
    'external_initial_amount', 'external_amount_symbol', 'external_clamp',
    'variable_volume', 'conversion_factor', 'dynamic_stoichiometry', 'wrong_units',
])
def test_hidden_or_incompatible_volume_semantics_are_rejected(mutation):
    document = fixture(); model = document.getModel()
    if mutation == 'volume_kinetics':
        model.getReaction('bind').getKineticLaw().setMath(libsbml.parseL3Formula('kf*E*R*Extracellular'))
    elif mutation in {'rate_of', 'delay'}:
        if mutation == 'rate_of': document.setLevelAndVersion(3, 2)
        formula = 'rateOf(E)' if mutation == 'rate_of' else 'delay(E,1)'
        model.getReaction('release').getKineticLaw().setMath(libsbml.parseL3Formula(formula))
    elif mutation in {'rule', 'event', 'initial_assignment'}:
        parameter = model.createParameter(); parameter.setId('hidden'); parameter.setValue(1); parameter.setConstant(False)
        if mutation == 'rule':
            assignment = model.createAssignmentRule(); assignment.setVariable('hidden')
            assignment.setMath(libsbml.parseL3Formula('Extracellular'))
        elif mutation == 'initial_assignment':
            assignment = model.createInitialAssignment(); assignment.setSymbol('hidden')
            assignment.setMath(libsbml.parseL3Formula('Extracellular'))
        else:
            event = model.createEvent(); event.setUseValuesFromTriggerTime(True)
            trigger = event.createTrigger(); trigger.setInitialValue(False); trigger.setPersistent(True)
            trigger.setMath(libsbml.parseL3Formula('time > 1'))
            assignment = event.createEventAssignment(); assignment.setVariable('hidden')
            assignment.setMath(libsbml.parseL3Formula('Extracellular'))
    elif mutation == 'function':
        definition = model.createFunctionDefinition(); definition.setId('identity')
        definition.setMath(libsbml.parseL3Formula('lambda(x,x)'))
    elif mutation == 'external_initial_amount':
        model.getSpecies('E').unsetInitialConcentration(); model.getSpecies('E').setInitialAmount(24)
    elif mutation == 'external_amount_symbol': model.getSpecies('E').setHasOnlySubstanceUnits(True)
    elif mutation == 'external_clamp': model.getSpecies('E').setBoundaryCondition(True)
    elif mutation == 'variable_volume': model.getCompartment('Extracellular').setConstant(False)
    elif mutation == 'conversion_factor':
        model.getSpecies('E').setConversionFactor('kf')
    elif mutation == 'dynamic_stoichiometry': model.getReaction('bind').getReactant(0).setConstant(False)
    else: model.getCompartment('Extracellular').setUnits('metre')
    with pytest.raises(ValueError): project_population(xml(document), cells=2, medium_volume_litre=8)


def test_native_profile_requires_the_immutable_source_not_a_gene_or_model_label():
    with pytest.raises(ValueError, match='native'):
        project_native_population(xml(fixture()), cells=1, medium_volume_litre=8)


def test_quantity_conversion_rejects_unowned_names_bad_values_or_modified_context():
    _, metadata = project_population(xml(fixture()), cells=2, medium_volume_litre=8)
    for concentrations in [{}, {'R': 3}, {'E': -1}, {'E': np.inf}, {'E': True}]:
        with pytest.raises(ValueError): extracellular_amounts(concentrations, metadata)
    changed = {**metadata, 'effective_extracellular_volume_litre': 8}
    with pytest.raises(ValueError): extracellular_amounts({'E': 3}, changed)
