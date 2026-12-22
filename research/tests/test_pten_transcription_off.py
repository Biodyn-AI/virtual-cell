"""PTEN-specific transcription-off changes one parameter and retains existing RNA."""

import importlib.util
from pathlib import Path

import antimony
import libsbml
import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location('pten_transcription_off', Path(__file__).parents[1]/'scripts/run_pten_transcription_off.py')
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def fixture():
    text = '''model fixture()
      compartment Cytoplasm = 2;
      species ag_PTEN in Cytoplasm, m_PTEN in Cytoplasm;
      ag_PTEN=3; m_PTEN=4;
      k2822_1=.5; k2822_2=.1;
      vTC102: -> m_PTEN; (k2822_1*ag_PTEN+k2822_2*ag_PTEN*0)*Cytoplasm;
    end'''
    assert antimony.loadAntimonyString(text) >= 0, antimony.getLastError()
    return antimony.getSBMLString('fixture')


def test_candidate_changes_only_owned_constant_and_restores_entire_source():
    original = fixture()
    candidate, proof = runner.transcription_off_candidate(original)
    assert original == fixture()
    assert proof['parameter_usage'] == ['vTC102']
    assert proof['old_value'] == .5 and proof['new_value'] == 0
    assert proof['all_other_structure_preserved']
    document = libsbml.readSBMLFromString(candidate)
    model = document.getModel()
    assert model.getSpecies('m_PTEN').getInitialConcentration() == 4
    assert model.getId() == 'fixture'
    model.getParameter('k2822_1').setValue(.5)
    assert libsbml.writeSBMLToString(document) == libsbml.writeSBMLToString(libsbml.readSBMLFromString(original))


@pytest.mark.parametrize('mutation', ['shared', 'nonconstant', 'assignment'])
def test_hidden_writes_and_nonunique_parameter_use_rejected(mutation):
    document = libsbml.readSBMLFromString(fixture())
    model = document.getModel()
    if mutation == 'shared':
        reaction = model.createReaction()
        reaction.setId('other')
        reaction.setReversible(False)
        reaction.createKineticLaw().setMath(libsbml.parseL3Formula('k2822_1'))
    elif mutation == 'nonconstant':
        model.getParameter('k2822_1').setConstant(False)
    else:
        assignment = model.createInitialAssignment()
        assignment.setSymbol('m_PTEN')
        assignment.setMath(libsbml.parseL3Formula('7'))
    with pytest.raises(ValueError):
        runner.transcription_off_candidate(libsbml.writeSBMLToString(document))


def test_source_analytic_bounds_count_initial_rna_and_remain_above_fixed_gate_case():
    times = np.linspace(0, 86400, 241)
    bound = runner.analytic_bounds(times, rna0_nM=.007273705, rna_decay=1.62e-5,
        translation=.0006577276, volume=5.25e-12)
    np.testing.assert_allclose(bound['rna_nM'], .007273705*np.exp(-1.62e-5*times), rtol=1e-15)
    expected = .0006577276*.007273705*5.25e-12*1e-9
    assert bound['birth_ceiling_mol_s'][0] == expected
    assert bound['cumulative_birth_ceiling_mol'][0] == 0
    assert bound['cumulative_birth_ceiling_mol'][-1] > 0
    gate = 236/336
    # The two positive quantities are gross births, not the net protein change.
    assert np.all(gate*bound['birth_ceiling_mol_s'] <= bound['birth_ceiling_mol_s'])
    assert bound['cumulative_birth_ceiling_mol'][-1] == pytest.approx(1.1679598326250492e-21)


@pytest.mark.parametrize('level', [2, 3])
def test_reaction_local_parameter_cannot_shadow_global_transcription_switch(level):
    document = libsbml.readSBMLFromString(fixture())
    if level == 2:
        assert document.setLevelAndVersion(2, 4)
    law = document.getModel().getReaction('vTC102').getKineticLaw()
    local = law.createParameter() if level == 2 else law.createLocalParameter()
    local.setId('k2822_1')
    local.setValue(.5)
    text = libsbml.writeSBMLToString(document)
    parsed = libsbml.readSBMLFromString(text)
    assert not any(parsed.getError(i).getSeverity() >= libsbml.LIBSBML_SEV_ERROR for i in range(parsed.getNumErrors()))
    with pytest.raises(ValueError, match='local'):
        runner.transcription_off_candidate(text)
