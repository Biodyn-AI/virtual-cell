"""Eight-owner accounting and evidence tests; no metabolic model or LP solve."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.sparse import csr_matrix

ROOT=Path(__file__).parents[1]
spec=importlib.util.spec_from_file_location('eight_resources',ROOT/'scripts/run_four_gene_resources_v1.py')
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)


def references():
    return [{'event':n,'kind':'RNA' if n.endswith('_RNA') else 'protein','reference':n,
        'length':2,'counts':dict(A=2,C=0,G=0,U=0) if n.endswith('_RNA') else {'A':2},
        'sequence_sha256':'a'*64} for n in worker.NAMES[:6]]


def encoded():return json.loads((ROOT/'results/pik3c2a_encoding_v1.json').read_text())


def test_old_six_are_copied_and_exact_pik_reference_is_appended():
    old=references();before=copy.deepcopy(old);new=worker.reference_contracts(old,encoded())
    assert new[:6]==old==before and [r['event'] for r in new]==list(worker.NAMES)
    assert new[6]['length']==8428 and new[7]['length']==1686
    assert worker.objective_scale(new[6])==8428 and worker.objective_scale(new[7])==1
    new[0]['counts']['A']=9;assert old==before
    for key in ['passed','source_cell_isoform_assigned']:
        bad=encoded();bad[key]=not bad[key]
        with pytest.raises(ValueError):worker.reference_contracts(old,bad)
    bad=encoded();bad['facts']['AA_counts']['A']-=1;bad['facts']['AA_counts']['C']+=1
    with pytest.raises(ValueError):worker.reference_contracts(old,bad)


def test_costs_and_requests_do_not_pair_rna_and_protein_births():
    refs=worker.reference_contracts(references(),encoded());births=np.zeros(8);births[6]=2;births[7]=3
    report=worker.ledger(refs,births)
    assert report['total_NTP_mol']=={b:2*n for b,n in refs[6]['counts'].items()}
    assert report['charging_ATP_to_AMP_mol']==3*1686 and report['elongation_GTP_to_GDP_mol']==3*3370
    assert report['PPi_mol']==2*8427
    assert np.array_equal(worker.requests(np.ones(8)),np.full(8,3.6e16))


def synthetic_source():
    model=ET.Element('model',timeUnits='second');pars=ET.SubElement(model,'listOfParameters')
    for i in range(8):ET.SubElement(pars,'parameter',id='k'+str(i),value=str(i+1),constant='true')
    for n in ['k2788_1','k2788_2']:ET.SubElement(pars,'parameter',id=n,value='1',constant='true')
    comps=ET.SubElement(model,'listOfCompartments');ET.SubElement(comps,'compartment',id='Cytoplasm',size='2')
    reactions=ET.SubElement(model,'listOfReactions')
    for i,event in enumerate(worker.EVENTS):
        rx=ET.SubElement(reactions,'reaction',id=event['reaction']);law=ET.SubElement(rx,'kineticLaw');math=ET.SubElement(law,'math')
        app=ET.SubElement(math,'apply');ET.SubElement(app,'times')
        for value in [('k2788_1' if i==4 else 'k'+str(i)),'x'+str(i),'Cytoplasm']:
            ET.SubElement(app,'ci').text=value
    return ET.tostring(model,encoding='unicode')


def test_literal_replay_definition_and_hash_bind_all_eight_requests():
    helper=worker.load(ROOT/worker.MATH_HELPER,'synthetic_literal_math')
    names=['x'+str(i) for i in range(8)];values=np.ones((10,8))
    basal=worker.replay_birth_rates(synthetic_source(),names,values,{'transcription_off':False},helper.calculate)
    assert basal.shape==(10,8)
    assert np.array_equal(basal[0],np.array([2,4,6,8,2,12,14,16])*1e-9)
    off=worker.replay_birth_rates(synthetic_source(),names,values,{'transcription_off':True},helper.calculate)
    assert np.all(off[:,4]==0) and np.array_equal(off[:,5],basal[:,5])
    grids=np.stack([basal]*6);hashes={n:hashlib.sha256(basal.astype('<f8').tobytes()).hexdigest() for n in worker.CONDITIONS}
    worker.verify_rate_hashes(grids,hashes);grids[1,3,7]+=1e-20
    with pytest.raises(ValueError,match='hash'):worker.verify_rate_hashes(grids,hashes)


def test_dense_return_budget_has_32_arrays_and_no_compression_assumption():
    report=worker.journal_budget([12764,6678])
    assert report['vectors']==16*((128+8*12764)+(128+8*6678))
    assert report['total']<=3*1048576
    with pytest.raises(ValueError):worker.journal_budget([65535,65535])


@pytest.mark.parametrize('bad',['normal','nonfinite','shape','dtype'])
def test_every_exposed_numeric_return_is_saved_before_validation(tmp_path,bad):
    prefix=tmp_path/'journal';prefix.mkdir(mode=0o700)
    endpoint={'capacity':1.,'certificate_status':'numerical_endpoint_certificate',
        '_zero_fluxes':np.zeros(5),'_capacity_fluxes':np.ones(5)}
    if bad=='nonfinite':endpoint['_capacity_fluxes'][2]=np.nan
    if bad=='shape':endpoint['_capacity_fluxes']=np.ones((1,5))
    if bad=='dtype':endpoint['_capacity_fluxes']=np.ones(5,dtype=np.float32)
    worker.save_endpoint(prefix,worker.CONTEXTS[0],0,endpoint)
    for kind,key in [('zero','_zero_fluxes'),('peak','_capacity_fluxes')]:
        saved=np.load(prefix/(worker.CONTEXTS[0]+'_0_'+kind+'.npy'),allow_pickle=False)
        assert saved.dtype==endpoint[key].dtype and np.array_equal(saved,endpoint[key],equal_nan=True)
    if bad=='normal':worker.validate_endpoint(endpoint,5)
    else:
        with pytest.raises(ValueError):worker.validate_endpoint(endpoint,5)


def test_eight_axis_certificate_checks_70_witnesses_and_literal_zero_owners():
    from vhcell.joint_resources import prepare_joint_certificate
    n=8;matrix=np.zeros((9,17))
    for i in range(n):matrix[i,i]=1;matrix[i,n+i]=-1;matrix[8,i]=-1
    matrix[8,-1]=1;matrix=csr_matrix(matrix);bounds=np.array([[0.,8.]]*17)
    ids=[f'v{i}' for i in range(17)];endpoints=[]
    for i in range(n):
        peak=np.zeros(17);peak[[i,n+i,-1]]=1
        endpoints.append({'capacity':1.,'certificate_status':'numerical_endpoint_certificate',
            'translation_reaction':ids[i],'delivery_reaction':ids[n+i],'_reaction_ids':ids,
            '_stoichiometry':matrix,'_zero_fluxes':np.zeros(17),'_capacity_fluxes':peak})
    certificate=prepare_joint_certificate(endpoints,matrix,bounds)
    report=worker.admissions(certificate,np.full((6,10,8),.01),np.full(8,.05))
    assert report['passed'] and report['witnesses']==70
    endpoints[0]['_capacity_fluxes'][1]=1e-30
    with pytest.raises(ValueError):prepare_joint_certificate(endpoints,matrix,bounds)


def test_draft_and_wrong_schema_cannot_reach_a_model_loader():
    with pytest.raises(ValueError):worker.require_plan({'status':'DRAFT'})
    plan={**worker.profile_contract(),'status':'FROZEN','input_sha256':dict.fromkeys(worker.INPUTS,'a'*64),
        'references':worker.reference_contracts(references(),encoded()),'birth_rate_ceiling_mol_s':dict.fromkeys(worker.NAMES,1e-25)}
    worker.require_plan(plan);plan['schema']='six_owner_resources_v1'
    with pytest.raises(ValueError):worker.require_plan(plan)


def test_bounded_failure_receipt_does_not_repeat_the_failed_memory_guard(tmp_path,monkeypatch):
    monkeypatch.setattr(worker,'ROOT',tmp_path)
    def unavailable(*args,**kwargs):raise RuntimeError('memory floor')
    monkeypatch.setattr(worker,'resources',unavailable)
    plan={'phase_files':['summary.json'],'maximum_code_bytes':163840}
    worker.write_project(tmp_path/'summary.json',{'passed':False,'failure':'memory floor'},plan)
    assert json.loads((tmp_path/'summary.json').read_text())['passed'] is False


def test_pure_axis_keeps_own_bounds_and_restores_other_seven_even_on_failure():
    class Reaction:
        def __init__(self,name):self.id=name;self.bounds=(0.,1000.)
    class Reactions(list):
        def get_by_id(self,name):return next(r for r in self if r.id==name)
    class Union:
        def __init__(self):self.reactions=Reactions(Reaction(f'{k}{i}') for i in range(8) for k in ['t','d'])
        def __enter__(self):self.saved=[r.bounds for r in self.reactions];return self
        def __exit__(self,*args):
            for r,b in zip(self.reactions,self.saved):r.bounds=b
    union=Union();audits=[dict(translation_reaction=f't{i}',delivery_reaction=f'd{i}') for i in range(8)]
    initial=[r.bounds for r in union.reactions]
    def solve(model,audit,*,objective_scale,compute_upper_bound):
        assert model is union and audit is audits[6] and objective_scale==8428 and compute_upper_bound is False
        for i,a in enumerate(audits):
            for key in ['translation_reaction','delivery_reaction']:
                assert model.reactions.get_by_id(a[key]).bounds==((0.,1000.) if i==6 else (0,0))
        return {'capacity':1.}
    assert worker.pure_endpoint(union,audits,6,8428,solve)=={'capacity':1.}
    assert [r.bounds for r in union.reactions]==initial
    def failed(*args,**kwargs):raise RuntimeError('synthetic endpoint failure')
    with pytest.raises(RuntimeError):worker.pure_endpoint(union,audits,3,1,failed)
    assert [r.bounds for r in union.reactions]==initial
