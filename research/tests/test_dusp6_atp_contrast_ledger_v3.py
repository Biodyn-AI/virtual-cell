"""RAM-only jointly integrated paired-zero fixtures; no biological values."""
import importlib.util
import io
import math
import zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.integrate import solve_ivp
ROOT=Path(__file__).resolve().parents[1]
REACTIONS=('HK1','PFKP','PGK','PKM2','AK','NDPK','CK','ATPase')
COEFFICIENTS=(-1,-1,1,1,1,-1,-1,-1)
@pytest.fixture
def worker():
 p=ROOT/'scripts/run_dusp6_atp_contrast_ledger_v3.py'
 spec=importlib.util.spec_from_file_location('manufactured_paired_contrast',p)
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def core_fixture():
    names=('ATP','ADP','AMP','NTP','NDP','Phosphate','NAD','NADH','Phosphocreatine','Creatine',
        'G6P','F6P','F16BP','GAP','DHAP','BPG','ThreePG','TwoPG','PEP','F26BP',
        'Glucose_media','Lactate_media','Glucose','Pyruvate','Lactate','Citrate','Phenylalanine')
    rates=(*REACTIONS,*(f'R{i}' for i in range(9)))
    matrix=tuple(tuple(COEFFICIENTS[rates.index(rate)] if rate in REACTIONS else 0 for rate in rates)
        if name=='ATP' else (0,)*17 for name in names)
    def reaction_values(state,parameters):
        return {name:parameters.get(name,0.)*state['ATP'] for name in rates}
    return SimpleNamespace(STATE_NAMES=names,RATE_NAMES=rates,STOICHIOMETRY=matrix,rates=reaction_values)


def state():
    values=np.ones(29,dtype=np.float64);values[27:]=0.
    return values



def paired_state():return np.concatenate((state(),state(),np.zeros(8)))

def test_registered_variable_shapes_and_partition(worker):
 assert len(worker.PHASE_FILES)==17 and len(worker.raw_names())==51
 assert worker.state_rows('coarse_baseline')==worker.state_rows('fine_zero')==29
 assert worker.state_rows('fine_EGF_1nM')==66
 assert worker.raw_forecast()['maximum_expanded_NPY_bytes']==172648
 assert worker.raw_forecast()['maximum_STORED_equivalent_ZIP_bytes']==185704
 assert sum(worker.PARTITION.values())==1048576

def test_dual_callbacks_keep29_bits_and_ledger_difference(worker):
 core=core_fixture();values=paired_state();values[29]=2.
 a=[float(i) for i in range(29)];a[2]=-0.;b=[-float(i) for i in range(29)]
 result=worker.make_rhs(core,{'HK1':.1},lambda t,y:a,lambda t,y:b)(0.,values)
 assert np.array_equal(np.asarray(result[:29]).view(np.uint64),np.asarray(a).view(np.uint64))
 assert np.array_equal(np.asarray(result[29:58]).view(np.uint64),np.asarray(b).view(np.uint64))
 assert result[58]==pytest.approx(.1) and result[59:]==[0.]*7
 with pytest.raises(ValueError):worker.make_rhs(core,{},lambda t,y:a,lambda t,y:b)(0.,np.ones(65))
 values[58]=np.nan
 with pytest.raises(ValueError):worker.make_rhs(core,{},lambda t,y:a,lambda t,y:b)(0.,values)

def test_joint_synthetic_invariant_removes_external_bad_interpolant(worker):
 core=core_fixture();k=.2;debit=.1;times=np.linspace(0.,2.,10)
 def loaded(t,y):
  answer=[0.]*29;answer[0]=-k*y[0]-debit;answer[28]=60.*debit;return answer
 def zero(t,y):
  answer=[0.]*29;answer[0]=-k*y[0];return answer
 solution=solve_ivp(worker.make_rhs(core,{'HK1':k},loaded,zero),(0.,2.),paired_state(),
  method='BDF',t_eval=times,rtol=1e-11,atol=1e-13,first_step=1e-8)
 assert solution.success
 residual=worker.balance_residuals(solution.y[0],solution.y[29],solution.y[58:],solution.y[28],381.*60.)
 assert max(map(abs,residual))<1e-12
 bad_reference=solution.y[29]+1e-9*times
 old_residual=worker.balance_residuals(solution.y[0],bad_reference,solution.y[58:],solution.y[28],381.*60.)
 assert max(map(abs,old_residual))>1e-9
 assert worker.EXTERNAL_ZERO_INTERPOLATION_USED is False


class MemoryJournal:
    def __init__(self):self.arrays={}
    def append(self,arrays):
        assert not set(arrays)&set(self.arrays)
        self.arrays.update({name:np.asarray(value).copy() for name,value in arrays.items()})


def fake_solver(fun,span,initial,*,t_eval,dense_output=False,**kwargs):
    fun(0.,initial)
    values=np.repeat(np.asarray(initial)[:,None],len(t_eval),axis=1)
    class Dense:
        ts=np.asarray([0.,float(span[1])])
        def __call__(self,time):return np.asarray(initial).copy()
    return SimpleNamespace(t=np.asarray(t_eval).copy(),y=values,success=True,message='manufactured success',
        nfev=1,njev=0,nlu=0,sol=Dense() if dense_output else None)


def assessment_fixture(worker):
 core=core_fixture();initial=state();grid=np.asarray(worker.SOURCE_SECONDS)/60.;traces={};parent_arrays={'initial':initial.copy()}
 for label in worker.segment_labels():
  times=np.r_[0.,np.geomspace(1e-5,100.,19)] if label.endswith('_baseline') else grid.copy()
  start=initial if worker.state_rows(label)==29 else paired_state()
  trace=SimpleNamespace(t=times,y=np.repeat(start[:,None],len(times),axis=1),observed_rates=np.zeros((17,len(times))),observed_q=np.zeros(len(times)))
  traces[label]=trace;parent_arrays[label+'_times']=times.copy();parent_arrays[label+'_states']=trace.y[:29].copy();parent_arrays[label+'_rates']=trace.observed_rates.copy()
 source=SimpleNamespace(amounts={case:np.zeros(9) for case in worker.SOURCE_CASES})
 def legacy_assessor(np,model,views,old_initial,source):
  assert old_initial.shape==(29,) and all(t.y.shape[0]==29 for t in views.values())
  result={key:0. for key in ('state_max_scaled','rate_max_scaled','meter_precision_max_scaled','four_pool_drift_max_scaled','extended_formal_P_drift_max_scaled','meter_vs_source_quad_max_scaled','meter_cumulative_source_max_scaled')}
  result.update(passed=True,metabolic_precision={},ATP_contrasts_vs_own_zero={},source_precision_max_absolute_M={},source_precision_is_separate=True);return result
 return core,traces,initial,source,parent_arrays,{},legacy_assessor


def test_complete_fake_schedule_dual_bitcopies_12_140_51(worker):
 core=core_fixture();core.nominal_parameters=lambda:{};core.nominal_initial_state=lambda:{n:1. for n in core.STATE_NAMES}
 journal=MemoryJournal();journal.append({'shared_recipe':np.zeros(1,dtype=np.uint8),'source_request':np.zeros(1,dtype=np.uint8)})
 source=SimpleNamespace(curves={case:(lambda time:0.) for case in worker.SOURCE_CASES})
 calls=[]
 def solve(*args,**kwargs):
  assert kwargs['dense_output'] is False;calls.append(len(args[2]));return fake_solver(*args,**kwargs)
 record={'segments':[]}
 traces,initial,parameters=worker.execute(np,solve,core,journal,record,source,volume=worker.TARGET_VOLUME,
  legacy_factory=lambda *args,**kwargs:lambda time,y:[0.]*29)
 assert calls==[24]*4+[56]*8 and len(journal.arrays)==51
 assert sum(t.y.shape[1] for t in traces.values())==140 and initial.shape==(29,)
 assert tuple(row['label'] for row in record['segments'])==worker.EXECUTION_ORDER
 for accuracy in worker.ACCURACIES:
  tail=traces[accuracy+'_baseline'].y[:,-1]
  for case in worker.SOURCE_CASES:
   child=traces[accuracy+'_'+case].y
   assert np.array_equal(child[:29,0].view(np.uint64),tail.view(np.uint64))
   assert np.array_equal(child[29:58,0].view(np.uint64),tail.view(np.uint64))
   assert (child[58:,0].view(np.uint64)==0).all()


def test_assessment_pair_gate_drift_and_unchanged_parent_rules(worker):
 args=assessment_fixture(worker);args[4]['fine_EGF_1nM_rates'][0,1]=1e6
 result=worker.assess(np,*args[:6],legacy_assessor=args[6])
 assert result['passed'] and result['parent_rate_max_scaled']>1
 assert set(result)==set(worker.ASSESSMENT_FIELDS)
 checks=result['paired_zero_checks'];assert checks['passed'] and checks['auxiliaries_numeric_zero_verified']
 assert checks['external_zero_interpolation_used'] is False
 args[1]['fine_EGF_1nM'].y[29,1]+=2e-12
 result=worker.assess(np,*args[:6],legacy_assessor=args[6]);assert not result['passed']
 assert result['ATP_contrast_balance_max_absolute_M']>1e-12
 assert result['paired_zero_reference_drift']['EGF_1nM']['fine_delta_M'][1]>0
 args=assessment_fixture(worker);args[1]['fine_EGF_1nM'].y[57,1]=1e-30
 assert not worker.assess(np,*args[:6],legacy_assessor=args[6])['paired_zero_checks']['auxiliaries_numeric_zero_verified']


def test_two_domains_and_signed_auxiliaries(worker):
 core=core_fixture()
 def strict(t,y):
  if (y[:27]<0).any():raise ValueError('manufactured kinetic domain')
  return [0.]*29
 callback=worker.make_rhs(core,{},strict,strict)
 for index in (0,29):
  values=paired_state();values[index]=-1.
  with pytest.raises(ValueError):callback(0.,values)
 values=paired_state();values[58:]=-1.;assert callback(0.,values)[58:]==[0.]*8


def test_paired_state_or_ledger_error_is_not_repaired(worker):
 args=assessment_fixture(worker);trace=args[1]['fine_no_EGF'];trace.y[58,1]=2e-12
 assert worker.assess(np,*args[:6],legacy_assessor=args[6])['passed'] is False
 args=assessment_fixture(worker);args[1]['fine_no_EGF'].y[29,1]=1.1
 result=worker.assess(np,*args[:6],legacy_assessor=args[6]);assert result['paired_zero_checks']['vs_standalone_first28_max_scaled']>1

def fake_main(worker,monkeypatch,case='success'):
    memory={};calls=[];directory=False;core=core_fixture()
    core.nominal_parameters=lambda:{};core.nominal_initial_state=lambda:{name:1. for name in core.STATE_NAMES}
    core.rhs_minutes=lambda values,parameters:{name:0. for name in core.STATE_NAMES}
    source=SimpleNamespace(curves={name:(lambda time:0.) for name in worker.SOURCE_CASES},
        amounts={name:np.zeros(9) for name in worker.SOURCE_CASES},headers={},qconstants={},identities={'manufactured':{}})
    admitted={'identities':source.identities,'source_protocol_sha256':'s'*64,'source_metadata_contract_sha256':'m'*64,
        'parent_metabolic':{'raw':dict(worker.PARENT_RAW)}}
    params=assessment_fixture(worker);parent_arrays=params[4];old_assessor=params[6]
    plan={'metadata_contract_sha256':'m'*64,'input_sha256':{name:worker.FIXED_PINS.get(name,'a'*64)
        for name in worker.INPUTS},'approval_sha256':{}}
    class FakePath:
        def __init__(self,name):self.value=name
        def __eq__(self,other):return isinstance(other,FakePath) and self.value==other.value
        @property
        def parent(self):return FakePath(self.value.rsplit('/',1)[0])
        def resolve(self):return self
        def exists(self):return directory if self.value==worker.RAW.rsplit('/',1)[0] else self.value in memory
        def mkdir(self,mode):
            nonlocal directory
            assert mode==0o700;directory=True;calls.append('authorize_raw')
    class FakeRoot:
        def __truediv__(self,name):return FakePath(name)
    class Inner:
        def __init__(self,np,path,maximum_bytes):
            assert maximum_bytes==262144 and directory
            memory[worker.RAW]=b'PREFIX'
            if case=='constructor_failure':raise OSError('manufactured constructor after prefix')
        def append(self,arrays):memory[worker.RAW]+=b'APPEND'
    library_calls=[]
    def libraries(packages):
        calls.append('libraries');library_calls.append(True)
        if case=='late_library_failure' and len(library_calls)>1:raise RuntimeError('manufactured late library')
        return {'numpy':{'sha256':'f'*64}}
    def legacy_factory(core,parameters,curve,*,volume):return lambda time,values:[0.]*29
    parent=SimpleNamespace(shared_metadata=lambda:{},library_snapshot=libraries,
        numerical_modules=lambda packages:(np,'manufactured_scipy',fake_solver,{}),
        source_snapshot=lambda identities:calls.append('native_bytes') or source.identities,
        make_source=lambda *args:source,compile_recipe_source=lambda:{'schema':'dusp6_continuous_recipe_v1'},
        load_core=lambda:calls.append('core') or core,continuous_rhs=legacy_factory,assess=old_assessor,
        module_origins=lambda packages,numpy,scipy:{})
    def authenticate(*args,**kwargs):
        calls.append('authenticate')
        if case=='authentication_failure':raise ValueError('manufactured public gate failure')
    def graph(plan):calls.append('graph');return admitted
    def parent_snapshot():calls.append('parent_bytes');return {'sha256':'p'*64}
    def parent_data(np):calls.append('parent_decode');return parent_arrays
    def helpers(name,names):
        if name==worker.HELPER:return SimpleNamespace(ArrayJournal=Inner)
        assert name==worker.FORCING;return SimpleNamespace()
    def raw(authorized,journal):
        if not authorized:raise ValueError('RAW_NAMESPACE_UNAVAILABLE')
        calls.append('owned_raw_read')
        body=memory.get(worker.RAW)
        return {'path':worker.RAW,'present':body is not None,'bytes':0 if body is None else len(body),
            'sha256':None if body is None else worker.hashlib.sha256(body).hexdigest(),'mode':384,
            'member_accounting_available':journal is not None,
            'completed_append_members':None if journal is None else sorted(journal.keys),
            'expanded_NPY_bytes':None if journal is None else journal.expanded}
    def write(name,body,cap,guard):
        assert name not in memory and len(body)<=cap;guard(len(body));memory[name]=body
    monkeypatch.setattr(worker,'ROOT',FakeRoot());monkeypatch.setattr(worker,'read',lambda name:plan)
    monkeypatch.setattr(worker,'require_plan',lambda *args,**kwargs:None)
    monkeypatch.setattr(worker,'verify_approvals',lambda *args:None);monkeypatch.setattr(worker,'authenticate',authenticate)
    monkeypatch.setattr(worker,'source_graph',graph);monkeypatch.setattr(worker,'load_parent',lambda:parent)
    monkeypatch.setattr(worker,'source_snapshot',lambda identities:calls.append('native_bytes') or source.identities)
    monkeypatch.setattr(worker,'parent_raw_snapshot',parent_snapshot);monkeypatch.setattr(worker,'load_parent_arrays',parent_data)
    monkeypatch.setattr(worker,'held_functions',helpers);monkeypatch.setattr(worker,'phase_inventory',lambda:{})
    monkeypatch.setattr(worker,'resources',lambda *args,**kwargs:{})
    monkeypatch.setattr(worker,'owned_raw_record',raw);monkeypatch.setattr(worker,'write_exclusive',write)
    monkeypatch.setattr(worker.resource,'setrlimit',lambda *args:None)
    return memory,calls


def test_RAM_main_success_binds_variable_shapes_and_source_scope(worker,monkeypatch):
    memory,calls=fake_main(worker,monkeypatch)
    assert worker.main('f'*64,'e'*64) is True
    result=worker.strict_json(memory[worker.RESULT])
    assert result['passed'] and result['scope']=='solver_integrated_contrast_ledgers'
    assert result['individual_continuous_integrals_certified'] is result['offgrid_zero_interpolation_certified'] is False
    assert result['raw']['member_accounting_available'] and len(result['raw']['completed_append_members'])==51
    assert set(result['preservation_checks'])=={'public','source','parent','libraries','raw','resources','whole_wall'}
    assert calls.index('authenticate')<calls.index('parent_decode')<calls.index('core')


@pytest.mark.parametrize('case',('authentication_failure','constructor_failure','late_library_failure'))
def test_RAM_main_failure_never_promotes_or_loses_constructor_prefix(worker,monkeypatch,case):
    memory,calls=fake_main(worker,monkeypatch,case)
    assert worker.main('f'*64,'e'*64) is False
    result=worker.strict_json(memory[worker.RESULT]);assert result['passed'] is False and result['failure']
    if case=='authentication_failure':
        assert not set(calls)&{'graph','native_bytes','parent_bytes','parent_decode','libraries','core','owned_raw_read'}
        assert 'raw' not in result and not all(result['preservation_checks'].values())
    elif case=='constructor_failure':
        assert memory[worker.RAW]==b'PREFIX' and result['raw']['bytes']==6
        assert result['raw']['member_accounting_available'] is False
        assert result['raw']['completed_append_members'] is None
    else:
        assert result['assessment']['passed'] is True and result['preservation_checks']['libraries'] is False
        assert result['preservation_checks']['raw'] is True and len(result['raw']['completed_append_members'])==51


def test_result_cap_preserves_primary_failure_and_complete_candidate(worker):
    report={'schema':worker.PHASE+'_result','passed':False,'failure':{'code':'PRIMARY'},'oversized':'x'*140000}
    complete=worker.encoded(report);result=worker.strict_json(worker.bounded_result(report))
    assert result['passed'] is False and result['failure']['code']=='RESULT_CAP'
    assert result['pre_publication_failure']==report['failure']
    assert result['candidate_bytes']==len(complete)
    assert result['candidate_sha256']==worker.hashlib.sha256(complete).hexdigest()


@pytest.mark.parametrize('fail_initial',(True,False))
def test_acquired_parameters_survive_initial_or_first_solver_failure(worker,fail_initial):
    core=core_fixture();parameters={'manufactured_parameter':-0.0}
    core.nominal_parameters=lambda:parameters
    def initial():
        if fail_initial:raise RuntimeError('manufactured initial constructor')
        return {name:1. for name in core.STATE_NAMES}
    core.nominal_initial_state=initial
    def failed_solve(*args,**kwargs):raise RuntimeError('manufactured first solve')
    record={'segments':[]};source=SimpleNamespace(curves={})
    with pytest.raises(RuntimeError):
        worker.execute(np,failed_solve,core,MemoryJournal(),record,source,volume=worker.TARGET_VOLUME,
            legacy_factory=lambda *args,**kwargs:lambda time,y:[0.]*29)
    assert record['nominal_parameters'] is parameters
    assert math.copysign(1.,record['nominal_parameters']['manufactured_parameter'])==-1.


def test_complete_RAM_result_width_with_long_finite_parameters(worker,monkeypatch):
    memory,_=fake_main(worker,monkeypatch)
    assert worker.main('f'*64,'e'*64) is True
    report=worker.strict_json(memory[worker.RESULT])
    maximum=-float.fromhex('0x1.fffffffffffffp+1023')
    report['nominal_parameters']={f'manufactured_parameter_{index:03}':maximum for index in range(145)}
    def wide(value):
        if type(value) is float:return maximum
        if isinstance(value,list):return [wide(item) for item in value]
        if isinstance(value,dict):return {key:wide(item) for key,item in value.items()}
        return value
    report['assessment']=wide(report['assessment'])
    complete=worker.encoded(report)
    assert len(complete)<131072
    assert worker.bounded_result(report)==complete
    print('complete manufactured result with145 long finite parameters:',len(complete),'bytes')


def test_complete_variable_shape_max_document_RAW_forecast(worker):
 arrays={'initial':state(),'shared_recipe':np.full(65536,255,dtype=np.uint8),'source_request':np.full(16384,255,dtype=np.uint8)}
 for label in worker.segment_labels():
  n=20 if label.endswith('_baseline') else 10
  arrays.update({label+'_times':np.arange(n,dtype=np.float64),label+'_states':np.ones((worker.state_rows(label),n)),label+'_rates':np.ones((17,n)),label+'_q':np.zeros((1,n))})
 memory=io.BytesIO();np.savez(memory,**arrays)
 with zipfile.ZipFile(io.BytesIO(memory.getvalue())) as archive:
  assert len(archive.infolist())==51
  expanded=sum(i.file_size for i in archive.infolist());assert expanded<=172648
 assert len(memory.getvalue())<=185704
 print('variable29/66 maxdoc RAW',len(memory.getvalue()),'expanded',expanded)


def test_metadata_plan_is_exact_and_does_not_call_defaults(worker,monkeypatch):
    core=core_fixture()
    parent=SimpleNamespace(static_core_names=lambda:(core.STATE_NAMES,core.RATE_NAMES),
        shared_metadata=lambda:{'numpy':{'version':'manufactured'},'scipy':{'version':'manufactured'}})
    monkeypatch.setattr(worker,'load_parent',lambda:parent)
    contract=worker.contracts();assert contract['state_order'][-8:]==list(worker.LEDGER_NAMES)
    assert len(contract['parent_RAW_numeric_readset'])==37
    assert contract['new_private_bytes_scope']=='outside_exact17_phase_paths'
    profile=worker.profile_contract()
    plan={**profile,'status':'DRAFT','created_UTC':'manufactured',
        'input_sha256':{name:worker.FIXED_PINS.get(name,'a'*64) for name in worker.INPUTS},'approval_sha256':{}}
    assert worker.require_plan(plan,frozen=False) is None
    assert len(worker.INPUTS)==len(set(worker.INPUTS))==46
    bad={**plan,'status':'FROZEN','approval_sha256':{worker.PEER_REVIEW:'b'*64,worker.ROOT_REVIEW:'c'*64,'../bad':'d'*64}}
    with pytest.raises(ValueError):worker.require_plan(bad,frozen=True)



def test_exact_component_pending_caps_use_new_phase_allocation(worker):
    present={worker.SELF:122880,worker.ROOT_PRODUCER:40960}
    worker.component_pending(present,worker.RAW,262144)
    with pytest.raises(ValueError):worker.component_pending(present,worker.SELF,1)
    with pytest.raises(ValueError):worker.component_pending(present,worker.ROOT_PRODUCER,1)
    with pytest.raises(ValueError):worker.component_pending({},worker.RAW,262145)
    with pytest.raises(ValueError):worker.component_pending({},worker.RESULT,131073)
    with pytest.raises(ValueError):worker.component_pending({},'unregistered',0)



@pytest.mark.parametrize('metric',('state_max_scaled','rate_max_scaled','four_pool_drift_max_scaled','extended_formal_P_drift_max_scaled'))
def test_each_paired_biological_metric_remains_a_strict_gate(worker,metric):
 args=assessment_fixture(worker);calls=[]
 def audit(*values):
  calls.append(values[2]);answer=args[6](*values)
  if len(calls)==2:answer[metric]=2.
  return answer
 result=worker.assess(np,*args[:6],legacy_assessor=audit)
 assert len(calls)==2 and calls[0]['fine_EGF_1nM'].y.shape[0]==29
 assert result['paired_zero_checks'][metric]==2. and not result['passed']


def test_both_blocks_share_tolerances_without_zero_reconstruction(worker):
 core=core_fixture();core.nominal_parameters=lambda:{};core.nominal_initial_state=lambda:{n:1. for n in core.STATE_NAMES}
 source=SimpleNamespace(curves={case:(lambda t:0.) for case in worker.SOURCE_CASES});seen=[]
 def solve(*args,**kwargs):
  if len(args[2])==56:
   atol=kwargs['atol'];assert np.array_equal(atol[:24],atol[24:48])
   assert atol[23]==atol[47]==1e-32;assert (atol[48:]==atol[0]).all()
  seen.append(kwargs['first_step']);return fake_solver(*args,**kwargs)
 worker.execute(np,solve,core,MemoryJournal(),{'segments':[]},source,volume=worker.TARGET_VOLUME,
  legacy_factory=lambda *a,**k:lambda t,y:[0.]*29)
 assert seen==[1e-8]*12


@pytest.mark.parametrize('bad_offset',(0,29))
def test_failed_return_preserves_both_state_blocks_and_observation_prefixes(worker,bad_offset):
 core=core_fixture();original=core.rates
 def rates(values,parameters):
  if values['ATP']<0:raise ValueError('manufactured primary rate failure')
  return original(values,parameters)
 core.rates=rates;journal=MemoryJournal();records=[];grid=np.asarray([0.,1.,2.])
 def failed(*args,**kwargs):
  answer=fake_solver(*args,**kwargs);active,_=worker.reduction_indices(core.STATE_NAMES,66);answer.y[active.index(bad_offset),1]=-1.;answer.success=False;return answer
 with pytest.raises(ValueError):
  worker.solve_segment(np,failed,core,{},lambda t,y:[0.]*66,paired_state(),'coarse_no_EGF',grid,
   {'rtol':1e-10,'atol':np.ones(66)*1e-13},lambda t:0.,journal,records)
 assert journal.arrays['coarse_no_EGF_states'].shape==(66,3)
 assert journal.arrays['coarse_no_EGF_states'][bad_offset,1]==-1.
 assert journal.arrays['coarse_no_EGF_rates'].shape==(17,1 if bad_offset==0 else 3)
 assert journal.arrays['coarse_no_EGF_q'].shape==(1,3)


def graph_fixture(worker,monkeypatch):
 pins=dict(worker.FIXED_PINS);raw=dict(worker.PARENT_RAW);reads=[]
 prior={'schema':'dusp6_atp_contrast_ledger_saved_review_v1','protocol_sha256':pins[worker.FAILED_V1_PUBLIC[0]],
  'source_result_sha256':pins[worker.FAILED_V1_PUBLIC[1]],'passed':False,'source_stage_passed':False,
  'preservation_passed':True,'replay_complete':True,'numerical_criteria_passed':False}
 closed={'schema':'dusp6_atp_contrast_ledger_preservation_v1','preservation_passed':True,'source_stage_passed':False,
  'saved_review_passed':False,'external_monitor_passed':False,'numerical_criteria_passed':False,'replay_complete':True,
  'protocol_sha256':pins[worker.FAILED_V1_PUBLIC[0]],'source_sha256':pins[worker.FAILED_V1_PUBLIC[1]],
  'saved_review_sha256':pins[worker.FAILED_V1_PUBLIC[2]],'failed_metric':'ATP_contrast_balance_max_absolute_M',
  'registered_limit_M':1e-12,'failed_metric_value_M':7e-12,'complete_metabolic_solves':12,'published_observations':140,
  'RAW_members':51,'all_other_registered_numerical_gates_passed':True}
 saved={'schema':'dusp6_continuous_metabolism_saved_review_v1','protocol_sha256':pins[worker.PARENT_PUBLIC[0]],
  'source_result_sha256':pins[worker.PARENT_PUBLIC[1]],'failure':None,'raw':raw,
  'published_state_columns':140,'rate_columns_replayed':140,'q_columns_replayed':140}
 for key in ('passed','source_stage_passed','source_stage_accepted','preservation_passed','replay_complete',
  'numerical_criteria_passed','complete_protocol_replayed','all_published_rows_replayed'):saved[key]=True
 monitor={'schema':'dusp6_continuous_metabolism_exit_v1','protocol_sha256':pins[worker.PARENT_PUBLIC[0]],
  'source_result_sha256':pins[worker.PARENT_PUBLIC[1]],'saved_review_sha256':pins[worker.PARENT_PUBLIC[2]],
  'passed':True,'source_stage_passed':True,'saved_review_passed':True,'controller_returncode':0,'stop_reason':None,
  'owned_descendants_remaining_at_exit':[],'raw_artifact':raw}
 closure={'schema':'dusp6_continuous_metabolism_preservation_v1','protocol_sha256':pins[worker.PARENT_PUBLIC[0]],
  'source_sha256':pins[worker.PARENT_PUBLIC[1]],'saved_review_sha256':pins[worker.PARENT_PUBLIC[2]],
  'monitor_sha256':pins[worker.PARENT_PUBLIC[3]],'future_writes':0,'source_dataset_admission_sha256':pins[worker.SOURCE_PUBLIC[1]],'raw_artifact':raw}
 for key in ('preservation_passed','source_stage_passed','saved_review_passed','external_monitor_passed',
  'numerical_criteria_passed','source_and_saved_library_audits_passed'):closure[key]=True
 rows={worker.FAILED_V1_PUBLIC[2]:prior,worker.FAILED_V1_PUBLIC[3]:closed,worker.PARENT_PUBLIC[2]:saved,
  worker.PARENT_PUBLIC[3]:monitor,worker.PARENT_PUBLIC[4]:closure}
 prior_v2={'schema':'dusp6_atp_contrast_ledger_saved_review_v2','protocol_sha256':pins[worker.FAILED_V2_PUBLIC[0]],
  'source_result_sha256':pins[worker.FAILED_V2_PUBLIC[1]],'passed':False,'source_stage_passed':False,
  'numerical_criteria_passed':False,'preservation_passed':True,'replay_complete':False,'all_published_rows_replayed':True,
  'published_state_columns':80,'rate_columns_replayed':80,'q_columns_replayed':80,'paired_zero_rate_vectors_recomputed':20}
 closed_v2={'schema':'dusp6_atp_contrast_ledger_preservation_v2','protocol_sha256':pins[worker.FAILED_V2_PUBLIC[0]],
  'source_sha256':pins[worker.FAILED_V2_PUBLIC[1]],'saved_review_sha256':pins[worker.FAILED_V2_PUBLIC[2]],
  'preservation_passed':True,'all_published_rows_replayed':True,'source_stage_passed':False,'saved_review_passed':False,
  'external_monitor_passed':False,'numerical_criteria_passed':False,'replay_complete':False,'paired_zero_grid_verified':False,
  'ATP_balance_assessed':False,'complete_metabolic_solves':6,'attempted_metabolic_solves':7,'published_observations':80,
  'RAW_members':27,'paired_zero_rate_vectors_recomputed':20,'future_writes':0}
 rows.update({worker.FAILED_V2_PUBLIC[2]:prior_v2,worker.FAILED_V2_PUBLIC[3]:closed_v2})
 def read(name):reads.append(name);return rows[name]
 monkeypatch.setattr(worker,'read',read);monkeypatch.setattr(worker,'public_identity',lambda *a:None)
 monkeypatch.setattr(worker,'load_parent',lambda:SimpleNamespace(source_graph=lambda plan:{'identities':{}}))
 return {'input_sha256':pins},rows,reads


def test_failed_V1_public_history_stays_false_without_source_parameter_read(worker,monkeypatch):
 plan,rows,reads=graph_fixture(worker,monkeypatch);admitted=worker.source_graph(plan)
 assert admitted['failed_V1']['source_stage_passed'] is False
 assert worker.FAILED_V1_PUBLIC[0] not in reads and worker.FAILED_V1_PUBLIC[1] not in reads
 assert worker.PARENT_PUBLIC[1] not in reads
 assert worker.FAILED_V2_PUBLIC[0] not in reads and worker.FAILED_V2_PUBLIC[1] not in reads
 assert admitted['failed_V2']['source_stage_passed'] is False and admitted['failed_V2']['replay_complete'] is False
 rows[worker.FAILED_V1_PUBLIC[3]]['source_stage_passed']=True
 with pytest.raises(ValueError):worker.source_graph(plan)


def test_exact_five_clamps_have_zero_rows_and_no_forcing(worker):
 core=core_fixture();worker.validate_reduction(core)
 assert worker.CONSTANT_CORE_COORDINATES==('Glucose_media','Lactate_media','F26BP','Citrate','Phenylalanine')
 for rows,wanted in ((29,24),(66,56)):
  active,omitted=worker.reduction_indices(core.STATE_NAMES,rows)
  assert len(active)==wanted and tuple(sorted(active))==active
  assert len(omitted)==rows-wanted and 27 in active and 28 in active
  if rows==66:assert 56 in active and 57 in active and set(range(58,66))<=set(active)
 changed=[list(row) for row in core.STOICHIOMETRY];changed[core.STATE_NAMES.index('F26BP')][0]=1
 core.STOICHIOMETRY=tuple(map(tuple,changed))
 with pytest.raises(ValueError):worker.validate_reduction(core)


@pytest.mark.parametrize('rows',(29,66))
def test_pack_expand_inverse_preserves_active_and_constant_bits(worker,rows):
 core=core_fixture();active,omitted=worker.reduction_indices(core.STATE_NAMES,rows)
 template=state() if rows==29 else paired_state()
 for index,value in zip(omitted,(-0.,0.,2.,3.,4.)*2):template[index]=value
 reduced=template[list(active)].copy();reduced[0]=-0.
 expanded=worker.expand_state(np,reduced,template,active)
 assert np.array_equal(expanded[list(active)].view(np.uint64),reduced.view(np.uint64))
 assert np.array_equal(expanded[list(omitted)].view(np.uint64),template[list(omitted)].view(np.uint64))
 batch=np.repeat(reduced[:,None],3,axis=1);batch[0,1]=np.nan;batch[1,2]=-1.
 full=worker.expand_state(np,batch,template,active)
 assert np.array_equal(full[list(active)].view(np.uint64),batch.view(np.uint64))
 for column in full.T:assert np.array_equal(column[list(omitted)].view(np.uint64),template[list(omitted)].view(np.uint64))


def test_reduced_callback_keeps_strict_dynamic_domain_and_zero_derivative_assertion(worker):
 core=core_fixture();active,omitted=worker.reduction_indices(core.STATE_NAMES,66);template=paired_state();context={}
 def strict(t,y):
  if y[0]<0:raise ValueError('manufactured strict ATP domain')
  assert (y[list(omitted)]==template[list(omitted)]).all();return np.zeros(66)
 callback=worker.make_reduced_rhs(np,strict,template,active,omitted,context,'coarse_no_EGF',core.STATE_NAMES)
 reduced=template[list(active)].copy();assert callback(0.,reduced).shape==(56,)
 reduced[0]=-1.
 with pytest.raises(ValueError):callback(.5,reduced)
 assert context['first_domain_failure']['block']=='loaded' and context['first_domain_failure']['coordinate']=='ATP'
 assert context['first_domain_failure']['value_hex']==(-1.).hex()
 def not_constant(t,y):
  values=np.zeros(66);values[omitted[0]]=1.;return values
 callback=worker.make_reduced_rhs(np,not_constant,template,active,omitted,{},'coarse_no_EGF',core.STATE_NAMES)
 with pytest.raises(ValueError):callback(0.,template[list(active)])


def test_source_method_scope_is_present_on_early_failure(worker,monkeypatch):
 memory,_=fake_main(worker,monkeypatch,'authentication_failure');assert worker.main('f'*64,'e'*64) is False
 result=worker.strict_json(memory[worker.RESULT]);assert result['constant_core_coordinates_eliminated'] is True
 assert result['internal_state_counts']=={'control':24,'loaded':56}


def test_failed_V2_partial_history_is_bound_without_replaying_it(worker,monkeypatch):
 plan,rows,reads=graph_fixture(worker,monkeypatch);assert worker.source_graph(plan)['failed_V2']['all_published_rows_replayed']
 rows[worker.FAILED_V2_PUBLIC[3]]['replay_complete']=True
 with pytest.raises(ValueError):worker.source_graph(plan)


def test_rejected_reduced_return_is_lifted_without_bit_repair(worker):
 core=core_fixture();journal=MemoryJournal();records=[];grid=np.asarray([0.,1.,2.]);full=paired_state()
 active,_=worker.reduction_indices(core.STATE_NAMES,66)
 def returned(*args,**kwargs):
  answer=fake_solver(*args,**kwargs);answer.y[active.index(1),1]=np.nan;answer.y[active.index(2),2]=-1.;return answer
 with pytest.raises(ValueError):worker.solve_segment(np,returned,core,{},lambda t,y:[0.]*66,full,'coarse_no_EGF',grid,
  {'rtol':1e-10,'atol':np.ones(66)*1e-13},lambda t:0.,journal,records)
 saved=journal.arrays['coarse_no_EGF_states'];assert saved.shape==(66,3)
 assert np.isnan(saved[1,1]) and saved[2,2]==-1.
 assert records[-1]['internal_state_shape']==[56,3] and records[-1]['state_representation']=='full_exact_constant_expansion'


def test_reduced56_synthetic_BDF_preserves_joint_balance_and_constants(worker):
 core=core_fixture();template=paired_state();active,omitted=worker.reduction_indices(core.STATE_NAMES,66)
 template[core.STATE_NAMES.index('F26BP')]=-0.;template[29+core.STATE_NAMES.index('F26BP')]=-0.
 k=.2;debit=.1;grid=np.linspace(0.,2.,10)
 def loaded(t,y):
  answer=[0.]*29;answer[0]=-k*y[0]-debit;answer[28]=60.*debit;return answer
 def zero(t,y):
  answer=[0.]*29;answer[0]=-k*y[0];return answer
 full_rhs=worker.make_rhs(core,{'HK1':k},loaded,zero)
 reduced_rhs=worker.make_reduced_rhs(np,full_rhs,template,active,omitted,{},'synthetic',core.STATE_NAMES)
 solved=solve_ivp(reduced_rhs,(0.,2.),template[list(active)],method='BDF',t_eval=grid,
  rtol=1e-11,atol=1e-13,first_step=1e-8)
 assert solved.success and solved.y.shape==(56,10)
 full=worker.expand_state(np,solved.y,template,active)
 assert np.max(np.abs(full[58]-debit*(grid-(1.-np.exp(-k*grid))/k)))<1e-10
 residual=worker.balance_residuals(full[0],full[29],full[58:],full[28],381.*60.)
 assert max(map(abs,residual))<1e-12
 for column in full.T:assert np.array_equal(column[list(omitted)].view(np.uint64),template[list(omitted)].view(np.uint64))


def test_malformed_reduced_return_retains_opaque_matrix_without_full_claim(worker):
 core=core_fixture();journal=MemoryJournal();records=[];grid=np.asarray([0.,1.])
 def malformed(*args,**kwargs):
  result=fake_solver(*args,**kwargs);result.y=result.y[:-1];return result
 with pytest.raises(ValueError):worker.solve_segment(np,malformed,core,{},lambda t,y:[0.]*66,paired_state(),
  'coarse_no_EGF',grid,{'rtol':1e-10,'atol':np.ones(66)*1e-13},lambda t:0.,journal,records)
 assert journal.arrays['coarse_no_EGF_states'].shape==(55,2)
 assert records[-1]['state_representation']=='unexpanded_invalid_reduced_return'
 assert records[-1]['state_shape']==[55,2]
