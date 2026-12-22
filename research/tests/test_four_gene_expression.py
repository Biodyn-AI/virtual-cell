"""Synthetic source ownership and observation tests; no native cell engine."""
from unittest.mock import Mock

import antimony
import libsbml
import numpy as np
import pytest

from vhcell import four_gene_expression as extension
from vhcell.expression_events import NativeBirthEvents
from vhcell.three_gene_expression import EVENTS as OLD_EVENTS


def fixture():
    rows=['model toy()', 'compartment Cytoplasm=2;']
    for name in (*extension.PIK3C2A_FORMS,'ag_PIK3C2A','ig_PIK3C2A','m_PIK3C2A','EIF4E','PIP','PI3P'):
        rows.append(f'species {name} in Cytoplasm; {name}=1;')
    rows.extend(['ag_PIK3C2A=1; ig_PIK3C2A=10;',
        'k2519=.0005; k2660=.005; k2801_1=.000709769; k2801_2=.1; k2942=.0000258;',
        'k83_1=.01395976; k83_2=100;',
        'vGac81: ig_PIK3C2A -> ag_PIK3C2A; k2519*ig_PIK3C2A;',
        'vGin81: ag_PIK3C2A -> ig_PIK3C2A; k2660*ag_PIK3C2A;',
        'vTC81: -> m_PIK3C2A; (k2801_1*ag_PIK3C2A+k2801_2*ag_PIK3C2A*0)*Cytoplasm;',
        'vTCd81: m_PIK3C2A ->; k2942*m_PIK3C2A*Cytoplasm;',
        'vTL81: -> PI3K2; k83_1*m_PIK3C2A*(EIF4E/(k83_2+EIF4E))*Cytoplasm;'])
    for i,(bound,lipid) in enumerate(zip(extension.RECEPTOR_FORMS,extension.LIPID_FORMS),1):
        rows.extend([f'vRP17_{i}: PI3K2 -> {bound}; PI3K2*Cytoplasm;',
            f'vRP18_{i}: {bound} -> PI3K2; {bound}*Cytoplasm;',
            f'vRP31_{i}: {bound}+PIP -> {lipid}; {bound}*PIP*Cytoplasm;',
            f'vRP32_{i}: {lipid} -> {bound}+PIP; {lipid}*Cytoplasm;',
            f'vRP33_{i}: {lipid} -> {bound}+PI3P; {lipid}*Cytoplasm;'])
    for i,name in enumerate(extension.PIK3C2A_FORMS):
        death='vTLCd71' if name=='PI3K2' else ('vRPd10_'+str(i) if i<=29 else 'vRPd16_'+str(i-29))
        rows.extend([f'loss{i}={.01*(i+1)};',f'{death}: {name} ->; loss{i}*{name}*Cytoplasm;'])
    rows.append('end')
    assert antimony.loadAntimonyString('\n'.join(rows))>=0,antimony.getLastError()
    document=libsbml.readSBMLFromString(antimony.getSBMLString('toy'))
    for reaction in document.getModel().getListOfReactions():reaction.setReversible(False)
    return libsbml.writeSBMLToString(document)


def test_exact_old_owner_order_and_eight_counter_nonfeedback():
    assert extension.EVENTS[:6]==OLD_EVENTS
    assert [(e.name,e.reaction,e.product) for e in extension.EVENTS[6:]]==[
        ('PIK3C2A_RNA','vTC81','m_PIK3C2A'),('PIK3C2A_protein','vTL81','PI3K2')]
    observer=NativeBirthEvents.__new__(NativeBirthEvents)
    observer.events=extension.EVENTS;observer.volume_litre=2.;observer.calls=0
    observer.initial_state=np.r_[np.array([1.,2.]),np.zeros(8)]
    observer.base=Mock(return_value=np.array([3.,4.]));observer.reaction_indices=list(range(8))
    observer.base.roadrunner.model.getReactionRates.return_value=np.arange(8,dtype=float)
    a=observer(0,observer.initial_state);b=observer(0,np.r_[[1.,2.],np.arange(8)])
    assert np.array_equal(a,b) and np.array_equal(a[:2],[3.,4.])
    assert np.array_equal(observer.base.call_args.args[1],[1.,2.])


def test_complete_pool_source_laws_and_nonnegative_conditional_bound():
    proof=extension.audit_pik3c2a(fixture())
    assert proof['form_count']==59 and proof['zero_transfer_columns']==145
    assert proof['positive_columns']=={'vTL81':1} and len(proof['losses'])==59
    assert proof['decay_min']==.01 and proof['decay_max']==.59
    assert proof['promoter']['stationary_initial_decimal'] is True
    assert proof['bound_proof']['conditional_on_nonnegative_source_inputs'] is True
    t=np.array([0.,1.,2.]);rna,births=extension.pik_rna_reference(proof,t)
    assert rna[0]==1 and births[0]==0 and np.all(np.diff(births)>0)
    assert np.array_equal(births,t*proof['RNA_birth_constant_mol_s'])


def test_binary_initializer_reference_retains_general_promoter_transient():
    proof=extension.audit_pik3c2a(fixture())
    proof['promoter']['inactive0_nM']=10.2
    times=np.array([0.,1.,1000.]);rna,births=extension.pik_rna_reference(proof,times)
    p=proof['parameters'];G=11.2;aeq=G*p['k2519']/(p['k2519']+p['k2660'])
    q=(p['k2519']+p['k2660'])/proof['volume_litre']
    independent=p['k2801_1']*(aeq*times+(1-aeq)*(1-np.exp(-q*times))/q)*proof['volume_litre']*1e-9
    assert np.allclose(births,independent,rtol=1e-14,atol=0) and rna[0]==1
    assert births[-1]!=times[-1]*proof['RNA_birth_constant_mol_s']


@pytest.mark.parametrize('mutation',['extra_form','second_birth','nonlinear_loss','wrong_TC','promoter_writer','RNA_writer','local'])
def test_changed_ownership_or_literal_source_law_rejects(mutation):
    document=libsbml.readSBMLFromString(fixture());model=document.getModel()
    if mutation=='extra_form':
        s=model.createSpecies();s.setId('hidden_PI3K2');s.setCompartment('Cytoplasm');s.setInitialConcentration(0)
    elif mutation=='nonlinear_loss':model.getReaction('vTLCd71').getKineticLaw().setMath(libsbml.parseL3Formula('loss0*PI3K2*PI3K2*Cytoplasm'))
    elif mutation=='wrong_TC':model.getReaction('vTC81').getKineticLaw().setMath(libsbml.parseL3Formula('k2801_1*ag_PIK3C2A*Cytoplasm'))
    elif mutation=='local':
        p=model.getReaction('vTL81').getKineticLaw().createLocalParameter();p.setId('k83_1');p.setValue(7)
    else:
        r=model.createReaction();r.setId('hidden');r.setReversible(False)
        r.createProduct().setSpecies({'second_birth':'PI3K2','promoter_writer':'ag_PIK3C2A','RNA_writer':'m_PIK3C2A'}[mutation])
        r.getProduct(0).setStoichiometry(1);r.getProduct(0).setConstant(True)
        r.createKineticLaw().setMath(libsbml.parseL3Formula('1'))
    with pytest.raises(ValueError):extension.audit_pik3c2a(libsbml.writeSBMLToString(document))


def test_signed_pool_diagnostics_preserve_values_and_do_not_claim_envelope():
    proof=extension.audit_pik3c2a(fixture());values=np.ones((2,59));values[0,1]=-7e-27
    original=values.copy();report=extension.pik_pool_diagnostics(values,proof)
    assert report['negative_component_cells']==1 and report['component_minimum_nM']==-7e-27
    assert report['aggregate_minimum_nM']>0 and not report['all_components_exactly_nonnegative']
    assert report['continuous_envelope_certified'] is False
    assert len(report['weighted_loss_nM_s'])==2 and np.array_equal(values,original)
    values[:]=-1e-12
    with pytest.raises(ValueError,match='aggregate'):extension.pik_pool_diagnostics(values,proof)
