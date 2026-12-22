"""The intervention removes synthesis, while retaining PIP3 redistribution."""

import libsbml
import pytest

from vhcell.pip3_intervention import PIP3_WEIGHTS, ablate_pip3_generation


def fixture():
    document = libsbml.SBMLDocument(3, 1)
    model = document.createModel()
    model.setId('pip3_fixture')
    compartment = model.createCompartment()
    compartment.setId('Cytoplasm')
    compartment.setConstant(True)
    compartment.setSize(1)
    for identifier in [*PIP3_WEIGHTS, 'PIP2']:
        species = model.createSpecies()
        species.setId(identifier)
        species.setCompartment('Cytoplasm')
        species.setInitialConcentration(1)
        species.setBoundaryCondition(False)
        species.setHasOnlySubstanceUnits(False)
        species.setConstant(False)
    for index in range(30):
        rid = 'vRP30_' + str(index + 1) if index < 29 else 'vP183'
        pid = 'k' + str(index + 1507) if index < 29 else 'k1811'
        parameter = model.createParameter()
        parameter.setId(pid)
        parameter.setValue(2)
        parameter.setConstant(True)
        reaction = model.createReaction()
        reaction.setId(rid)
        reaction.setReversible(False)
        for factory, name in [(reaction.createReactant, 'PIP2'), (reaction.createProduct, 'PIP3')]:
            reference = factory()
            reference.setSpecies(name)
            reference.setStoichiometry(1)
            reference.setConstant(True)
        reaction.createKineticLaw().setMath(libsbml.parseL3Formula(pid + ' * PIP2 * Cytoplasm'))
    release = model.createReaction()
    release.setId('release_bound_PIP3')
    release.setReversible(False)
    for factory, name in [(release.createReactant, 'PIP3_PTEN'), (release.createProduct, 'PIP3')]:
        reference = factory()
        reference.setSpecies(name)
        reference.setStoichiometry(1)
        reference.setConstant(True)
    release.createKineticLaw().setMath(libsbml.parseL3Formula('PIP3_PTEN * Cytoplasm'))
    clearance = model.createParameter()
    clearance.setId('k_clear')
    clearance.setValue(1)
    clearance.setConstant(True)
    sink = model.createReaction()
    sink.setId('clear_PIP3')
    sink.setReversible(False)
    reference = sink.createReactant()
    reference.setSpecies('PIP3')
    reference.setStoichiometry(1)
    reference.setConstant(True)
    sink.createKineticLaw().setMath(libsbml.parseL3Formula('k_clear * PIP3 * Cytoplasm'))
    return document


def test_changes_only_thirty_unique_parameters_and_retains_release():
    original = fixture()
    text = libsbml.writeSBMLToString(original)
    changed, audit = ablate_pip3_generation(text)
    candidate = libsbml.readSBMLFromString(changed)
    assert len(audit['changes']) == 30
    assert 'release_bound_PIP3' not in audit['positive_moiety_reactions']
    for change in audit['changes']:
        assert candidate.getModel().getParameter(change['parameter']).getValue() == 0
        candidate.getModel().getParameter(change['parameter']).setValue(change['old_value'])
    assert libsbml.writeSBMLToString(candidate) == libsbml.writeSBMLToString(original)
    assert libsbml.writeSBMLToString(original) == text


@pytest.mark.parametrize('corruption', ['extra_generation', 'shared_parameter', 'wrong_moiety',
    'dynamic_parameter', 'nonfinite_parameter', 'local_shadow', 'reversible_sink', 'negative_sink_rate'])
def test_unreviewed_topology_or_parameter_reuse_is_rejected(corruption):
    document = fixture()
    model = document.getModel()
    if corruption == 'extra_generation':
        reaction = model.getReaction('release_bound_PIP3')
        reaction.getReactant(0).setSpecies('PIP2')
    elif corruption == 'shared_parameter':
        model.getReaction('release_bound_PIP3').getKineticLaw().setMath(libsbml.parseL3Formula('k1507 * PIP3_PTEN'))
    elif corruption == 'wrong_moiety':
        model.getSpecies('PIP3_AKT_PIP3_PDK1').setCompartment('Elsewhere')
    elif corruption == 'dynamic_parameter':
        model.getParameter('k1507').setConstant(False)
    elif corruption == 'nonfinite_parameter':
        model.getParameter('k1507').setValue(float('inf'))
    elif corruption == 'local_shadow':
        local = model.getReaction('vRP30_1').getKineticLaw().createLocalParameter()
        local.setId('k1507')
        local.setValue(3)
    elif corruption == 'reversible_sink':
        model.getReaction('clear_PIP3').setReversible(True)
    else:
        model.getParameter('k_clear').setValue(-1)
    with pytest.raises(ValueError):
        ablate_pip3_generation(libsbml.writeSBMLToString(document))
