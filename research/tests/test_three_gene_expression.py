"""Pure retention, parser/ownership, and stub-observer tests; no SPARCED calls."""
import io
from unittest.mock import Mock

import antimony
import libsbml
import numpy as np
import pytest

from vhcell import three_gene_expression as extension
from vhcell.expression_events import NativeBirthEvents


def fixture():
    forms='\n'.join('species '+name+' in Cytoplasm; '+name+'=0;' for name in extension.SPRY2_FORMS)
    losses='\n'.join(f'death{i}: {name} ->; decay*{name}*Cytoplasm;' for i,name in enumerate(extension.SPRY2_FORMS))
    text=f'''model toy()
      compartment Cytoplasm=2;
      {forms}
      species ag_SPRY2 in Cytoplasm, m_SPRY2 in Cytoplasm, Signal in Cytoplasm;
      ag_SPRY2=3; m_SPRY2=4; Signal=2;
      k2788_1=.5; k2788_2=.1; k70_1=.2; decay=.03;
      vTC68: -> m_SPRY2; (k2788_1+k2788_2*Signal)*ag_SPRY2*Cytoplasm;
      RNAdeath: m_SPRY2 ->; decay*m_SPRY2*Cytoplasm;
      vTL68: -> Sp; k70_1*m_SPRY2*Cytoplasm;
      binding: Sp -> {extension.SPRY2_FORMS[1]}; Sp*Cytoplasm;
      {losses}
    end'''
    assert antimony.loadAntimonyString(text)>=0,antimony.getLastError()
    document=libsbml.readSBMLFromString(antimony.getSBMLString('toy'))
    for reaction in document.getModel().getListOfReactions():
        reaction.setReversible(False)
        law=reaction.getKineticLaw()
        law.setMath(libsbml.parseL3Formula(libsbml.formulaToL3String(law.getMath())))
    return libsbml.writeSBMLToString(document)


def test_two_transcription_coefficients_only_and_initial_RNA_preserved():
    original=fixture();candidate,proof=extension.transcription_off(original)
    model=libsbml.readSBMLFromString(candidate).getModel()
    assert [model.getParameter(k).getValue() for k in ['k2788_1','k2788_2']]==[0,0]
    assert model.getParameter('k70_1').getValue()==.2
    assert model.getSpecies('m_SPRY2').getInitialConcentration()==4
    assert proof['usage']=={'k2788_1':['vTC68'],'k2788_2':['vTC68']}
    assert proof['all_other_structure_preserved']


@pytest.mark.parametrize('level,parameter',[(2,'k2788_1'),(2,'k2788_2'),(3,'k2788_1'),(3,'k2788_2')])
def test_local_shadow_fails(level,parameter):
    document=libsbml.readSBMLFromString(fixture())
    if level==2:assert document.setLevelAndVersion(2,4)
    law=document.getModel().getReaction('vTC68').getKineticLaw()
    p=law.createParameter() if level==2 else law.createLocalParameter();p.setId(parameter);p.setValue(7)
    with pytest.raises(ValueError,match='local'):extension.transcription_off(libsbml.writeSBMLToString(document))


@pytest.mark.parametrize('mutation',['shared','reaction_alias','hidden_write'])
def test_hidden_owners_reject(mutation):
    document=libsbml.readSBMLFromString(fixture());model=document.getModel()
    if mutation=='hidden_write':
        assignment=model.createInitialAssignment();assignment.setSymbol('k2788_1');assignment.setMath(libsbml.parseL3Formula('7'))
    else:
        r=model.createReaction();r.setId('other');r.setReversible(False)
        r.createKineticLaw().setMath(libsbml.parseL3Formula('k2788_2' if mutation=='shared' else 'vTC68'))
    with pytest.raises(ValueError):extension.transcription_off(libsbml.writeSBMLToString(document))


def test_complete_thirty_form_balance_and_common_loss():
    answer=extension.audit_pool(fixture())
    assert answer['form_count']==30 and answer['common_decay']==.03
    assert answer['positive_columns']=={'vTL68':1} and len(answer['losses'])==30
    document=libsbml.readSBMLFromString(fixture());model=document.getModel()
    model.getReaction('death1').getKineticLaw().setMath(libsbml.parseL3Formula('2*decay*'+extension.SPRY2_FORMS[1]+'*Cytoplasm'))
    with pytest.raises(ValueError):extension.audit_pool(libsbml.writeSBMLToString(document))


def test_retained_format_has_value_independent_bound_and_preserves_failure_values():
    assert len(extension.RETAINED_STATES)==43 and len(extension.EVENTS)==6
    records=[{'states':np.zeros((10,43)),'births':np.zeros((10,6)),'rates':np.zeros((10,6))} for _ in range(6)]
    plain=extension.pack_records(records)
    records[-1]['states'][2,0]=np.nan
    failed=extension.pack_records(records)
    assert len(plain)==len(failed)==extension.raw_size()<=32768
    with np.load(io.BytesIO(failed),allow_pickle=False) as saved:
        assert np.isnan(saved['states'][-1,2,0])
        assert saved['state_labels'].astype(str).tolist()==list(extension.RETAINED_STATES)
        assert saved['event_ids'].tolist()==list(range(6))
    with pytest.raises(ValueError):extension.pack_records(records[:-1])


def test_existing_observer_slices_native_rows_and_has_no_counter_feedback():
    # Exercise the real wrapper on a stub, without its native parser/JIT constructor.
    observer=NativeBirthEvents.__new__(NativeBirthEvents)
    observer.events=extension.EVENTS;observer.volume_litre=2;observer.calls=0
    observer.initial_state=np.r_[np.array([1.,2.,3.]),np.zeros(6)]
    native=np.array([4.,5.,6.]);base=Mock(return_value=native)
    base.roadrunner.model.getReactionRates.return_value=np.arange(6,dtype=float)
    observer.base=base;observer.reaction_indices=list(range(6))
    a=observer(7,observer.initial_state)
    b=observer(7,np.r_[observer.initial_state[:3],np.arange(6)*100.])
    assert np.array_equal(a[:3],native) and np.array_equal(a,b)
    assert np.array_equal(base.call_args.args[1],np.array([1.,2.,3.]))
    assert np.array_equal(a[3:],np.arange(6)/2)
