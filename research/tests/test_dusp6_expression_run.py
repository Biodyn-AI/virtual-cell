"""The DUSP6 control preserves basal transcription and compares every counter."""

import importlib.util
from pathlib import Path

import antimony
import libsbml
import numpy as np
import pytest

SPEC=importlib.util.spec_from_file_location('dusp6_run',Path(__file__).parents[1]/'scripts/run_dusp6_expression.py')
runner=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def fixture():
    text='''model toy()
      compartment Cytoplasm=2;
      species ag_DUSP6 in Cytoplasm, m_DUSP6 in Cytoplasm, Signal in Cytoplasm;
      ag_DUSP6=3; m_DUSP6=4; Signal=2;
      k2812_1=.5; k2812_2=.1;
      vTC92: -> m_DUSP6; (k2812_1+k2812_2*Signal)*ag_DUSP6*Cytoplasm;
    end'''
    assert antimony.loadAntimonyString(text)>=0,antimony.getLastError()
    return antimony.getSBMLString('toy')


def test_only_induced_parameter_changes_with_full_source_restoration():
    original=fixture()
    candidate,proof=runner.induced_off_candidate(original)
    assert proof['parameter_usage']==['vTC92']
    assert proof['old_induced_coefficient']==.1 and proof['new_induced_coefficient']==0
    assert proof['basal_coefficient_preserved']==.5
    assert proof['all_other_structure_preserved']
    document=libsbml.readSBMLFromString(candidate)
    model=document.getModel()
    assert model.getSpecies('m_DUSP6').getInitialConcentration()==4
    model.getParameter('k2812_2').setValue(.1)
    assert libsbml.writeSBMLToString(document)==libsbml.writeSBMLToString(libsbml.readSBMLFromString(original))


@pytest.mark.parametrize('level,target',[(2,'k2812_1'),(2,'k2812_2'),(3,'k2812_1'),(3,'k2812_2')])
def test_global_baseline_and_induced_coefficients_cannot_be_locally_shadowed(level,target):
    document=libsbml.readSBMLFromString(fixture())
    if level==2:assert document.setLevelAndVersion(2,4)
    law=document.getModel().getReaction('vTC92').getKineticLaw()
    local=law.createParameter() if level==2 else law.createLocalParameter()
    local.setId(target);local.setValue(.8)
    with pytest.raises(ValueError,match='local'):
        runner.induced_off_candidate(libsbml.writeSBMLToString(document))


@pytest.mark.parametrize('mutation',['shared','initial_assignment','zero_basal'])
def test_ownership_hidden_write_and_nonzero_baseline_guards(mutation):
    document=libsbml.readSBMLFromString(fixture());model=document.getModel()
    if mutation=='shared':
        reaction=model.createReaction();reaction.setId('other');reaction.setReversible(False)
        reaction.createKineticLaw().setMath(libsbml.parseL3Formula('k2812_2'))
    elif mutation=='initial_assignment':
        assignment=model.createInitialAssignment();assignment.setSymbol('m_DUSP6')
        assignment.setMath(libsbml.parseL3Formula('7'))
    else:model.getParameter('k2812_1').setValue(0)
    with pytest.raises(ValueError):runner.induced_off_candidate(libsbml.writeSBMLToString(document))


def synthetic_trace():
    return {'times':np.array([0.,1.]),'species':['X','c0','c1','c2','c3'],
        'events':runner.EVENTS,'native_concentrations':np.zeros((2,5)),
        'cumulative_birth_mol':np.zeros((2,4))}


def test_convergence_detects_the_fourth_counter_and_time_or_identity_mismatches():
    left,right=synthetic_trace(),synthetic_trace()
    assert runner.convergence(left,right)['cumulative_maximum_normalized_error']==0
    right['cumulative_birth_mol'][-1,-1]=1e-24
    assert runner.convergence(left,right)['cumulative_maximum_normalized_error']>1
    right=synthetic_trace();right['times'][-1]=2
    with pytest.raises(ValueError):runner.convergence(left,right)
    right=synthetic_trace();right['species'][0]='other'
    with pytest.raises(ValueError):runner.convergence(left,right)


def test_reaction_rate_symbols_cannot_hide_indirect_parameter_owners():
    document=libsbml.readSBMLFromString(fixture());model=document.getModel()
    reaction=model.createReaction();reaction.setId('other');reaction.setReversible(False)
    reaction.createKineticLaw().setMath(libsbml.parseL3Formula('vTC92'))
    with pytest.raises(ValueError,match='Reaction-rate'):
        runner.induced_off_candidate(libsbml.writeSBMLToString(document))


def test_source_rate_replay_accepts_actual_list_of_named_rate_vectors():
    observed=np.array([[1e-27,2e-27,3e-27,4e-27],[2e-27,3e-27,4e-27,5e-27]])
    replayed=[row.copy() for row in observed]
    assert runner.source_rate_replay_error(observed,replayed)==0
    replayed[-1][-1]*=1.01
    assert runner.source_rate_replay_error(observed,replayed)>1
    assert runner.source_rate_replay_error(np.zeros((2,4)),[np.zeros(4),np.zeros(4)])==0


@pytest.mark.parametrize('replayed',[
    [[1e-27]*4], [1e-27]*4, [[],[]],
    [[np.nan]*4,[1e-27]*4], [[np.inf]*4,[1e-27]*4],
])
def test_source_rate_replay_rejects_shape_broadcasting_empty_and_nonfinite_values(replayed):
    with pytest.raises(ValueError):
        runner.source_rate_replay_error(np.ones((2,4))*1e-27,replayed)


def test_source_rate_replay_rejects_nonfinite_observed_matrix():
    with pytest.raises(ValueError):
        runner.source_rate_replay_error(np.full((2,4),np.nan),[np.zeros(4),np.zeros(4)])
