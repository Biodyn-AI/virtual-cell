"""RAM-only contrast ledger fixtures; no accepted arrays or defaults are read."""

import importlib.util
import io
import zipfile
import math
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
    path=ROOT/'scripts/run_dusp6_atp_contrast_ledger_v1.py'
    specification=importlib.util.spec_from_file_location('manufactured_contrast_ledger',path)
    module=importlib.util.module_from_spec(specification);specification.loader.exec_module(module)
    return module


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
    values=np.ones(37,dtype=np.float64);values[27:]=0.
    return values


def test_registered_schedule_shapes_and_fixed_partition(worker):
    assert len(worker.PHASE_FILES)==len(set(worker.PHASE_FILES))==17
    assert len(worker.segment_labels())==12 and len(worker.raw_names())==51
    assert worker.LEDGER_NAMES==tuple('delta_I_'+name+'_M' for name in REACTIONS)
    assert worker.LEDGER_COEFFICIENTS==COEFFICIENTS
    assert worker.raw_forecast()['maximum_expanded_NPY_bytes']==157992
    assert sum(worker.PARTITION.values())==1048576
    assert worker.LIMITS['work_wall_seconds']==70 and worker.LIMITS['whole_wall_seconds']==90


def test_unchanged_29_rhs_bits_and_eight_signed_rate_differences(worker):
    core=core_fixture();values=state();values[29:]=-3.
    base=[float(i) for i in range(29)];base[2]=-0.
    times=[]
    class Reference:
        def rates(self,accuracy,time):
            times.append((accuracy,time));return {name:.25 for name in core.RATE_NAMES}
    parameters={name:float(i+1) for i,name in enumerate(core.RATE_NAMES)}
    rhs=worker.make_rhs(core,parameters,lambda time,y:list(base),Reference(),'fine')
    actual=np.asarray(rhs(2.,values))
    assert np.array_equal(actual[:29].view(np.uint64),np.asarray(base).view(np.uint64))
    assert times==[('fine',2.)]
    assert np.array_equal(actual[29:],np.asarray([a*(parameters[name]-.25) for name,a in zip(REACTIONS,COEFFICIENTS)]))
    assert (values[29:]==-3.).all()


def test_control_ledgers_are_zero_and_no_reference_is_queried(worker):
    core=core_fixture();base=[-0.]*29
    rhs=worker.make_rhs(core,{},lambda time,y:list(base),None,'coarse')
    actual=np.asarray(rhs(0.,state()))
    assert np.array_equal(actual[:29].view(np.uint64),np.asarray(base).view(np.uint64))
    assert (actual[29:]==0).all()
    broken=state();broken[35]=math.nan
    with pytest.raises(ValueError):rhs(0.,broken)


def test_only_the_registered_eight_ATP_coefficients_are_allowed(worker):
    core=core_fixture();assert worker.validate_ATP_row(core)==COEFFICIENTS
    changed=[list(row) for row in core.STOICHIOMETRY];changed[0][-1]=1
    with pytest.raises(ValueError):worker.validate_ATP_row(SimpleNamespace(**{**vars(core),'STOICHIOMETRY':changed}))


def zero_traces(coarse=None,fine=None,grid=None):
    grid=np.asarray([0.,2.] if grid is None else grid,dtype=np.float64)
    output={}
    for accuracy,function in (('coarse',coarse),('fine',fine)):
        function=(lambda time:state()) if function is None else function
        class Dense:
            ts=np.asarray([0.,2.])
            def __init__(self,fn):self.fn=fn
            def __call__(self,time):return self.fn(float(time)).copy()
        output[accuracy]=SimpleNamespace(t=grid.copy(),y=np.column_stack([function(t) for t in grid]),sol=Dense(function))
    return output,grid


def test_zero_reference_key_is_global_accuracy_plus_exact_hex(worker):
    def coarse(time):
        values=state();values[0]+=1e-8;return values
    zeros,grid=zero_traces(coarse=coarse)
    reference=worker.ZeroReference(np,core_fixture(),{'HK1':1.},zeros,grid,maximum_queries=20)
    left=reference.rates('coarse',.5)['HK1'];right=reference.rates('fine',.5)['HK1']
    assert left!=right and reference.summary()['unique_query_keys']==8
    assert reference.summary()['query_key_definition']=='(metabolic_accuracy,float(t_minutes).hex())'
    reference.rates('fine',.5)
    assert reference.summary()['unique_query_keys']==8
    reference.rates('fine',-0.)
    assert reference.summary()['unique_query_keys']==10


def test_zero_reference_domain_extrapolation_and_global_cap(worker):
    def interior_negative(time):
        values=state()
        if time==.25:values[0]=-1.
        return values
    zeros,grid=zero_traces(coarse=interior_negative)
    reference=worker.ZeroReference(np,core_fixture(),{},zeros,grid,maximum_queries=8)
    with pytest.raises(ValueError):reference.rates('coarse',-.1)
    with pytest.raises(ValueError):reference.rates('fine',2.1)
    with pytest.raises(ValueError):reference.rates('coarse',.25)
    zeros,grid=zero_traces();reference=worker.ZeroReference(np,core_fixture(),{},zeros,grid,maximum_queries=6)
    with pytest.raises(ValueError,match='ZERO_REFERENCE_QUERY_CAP'):reference.rates('fine',.5)


def test_scalar_dense_vs_grid_uses_original_solver_scales(worker):
    zeros,grid=zero_traces();zeros['fine'].y[0,1]=np.nextafter(1.,2.)
    assert worker.ZeroReference(np,core_fixture(),{},zeros,grid).summary()['zero_node_agreement_max_scaled']<=1.
    zeros['fine'].y[0,1]=1.01
    with pytest.raises(ValueError,match='ZERO_NODE_AGREEMENT'):
        worker.ZeroReference(np,core_fixture(),{},zeros,grid)


def test_one_reaction_analytic_contrast_and_direct_debit(worker):
    core=core_fixture();k=.2;debit=.1;initial=state();times=np.linspace(0.,2.,10)
    class ExactZero:
        def rates(self,accuracy,time):
            return {name:(k*math.exp(-k*time) if name=='HK1' else 0.) for name in core.RATE_NAMES}
    def base(time,values):
        result=[0.]*29;result[0]=-k*values[0]-debit;result[28]=60.*debit
        return result
    solution=solve_ivp(worker.make_rhs(core,{'HK1':k},base,ExactZero(),'fine'),(0.,2.),initial,
        method='BDF',t_eval=times,rtol=1e-11,atol=1e-13,first_step=1e-8)
    assert solution.success
    expected=debit*(times-(1.-np.exp(-k*times))/k)
    assert np.max(np.abs(solution.y[29]-expected))<1e-10
    assert np.max(np.abs(solution.y[30:]))==0.
    zero=np.exp(-k*times)
    # Manufactured V=381*60 gives direct debit381*meter/V=debit*t.
    residual=[math.fsum([float(a),-float(z),-float(i),381.*float(m)/(381.*60.)])
        for a,z,i,m in zip(solution.y[0],zero,solution.y[29],solution.y[28])]
    assert max(map(abs,residual))<1e-10


def test_balance_is_flat_signed_sum_and_compensation_is_not_certification(worker):
    actual=np.asarray([1.,1.+1e-10]);zero=np.asarray([1.,1.]);ledgers=np.zeros((8,2));ledgers[0]=actual-zero
    meter=np.zeros(2)
    assert worker.balance_residuals(actual,zero,ledgers,meter,5.25e-12)==[0.,0.]
    corrupted=ledgers.copy();corrupted[0,1]+=2e-12
    assert max(map(abs,worker.balance_residuals(actual,zero,corrupted,meter,5.25e-12)))>1e-12
    compensated=ledgers.copy();compensated[0,1]+=1e-4;compensated[1,1]-=1e-4
    assert max(map(abs,worker.balance_residuals(actual,zero,compensated,meter,5.25e-12)))<1e-12
    assert worker.INDEPENDENT_SCOPE=='saved_grid_only'
    assert worker.INDIVIDUAL_CONTINUOUS_INTEGRALS_CERTIFIED is False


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


def test_full_fake_schedule_has_12_solves_140_nodes_and_51_durable_members(worker):
    core=core_fixture();core.nominal_parameters=lambda:{}
    core.nominal_initial_state=lambda:{name:1. for name in core.STATE_NAMES}
    core.rhs_minutes=lambda values,parameters:{name:0. for name in core.STATE_NAMES}
    journal=MemoryJournal();journal.append({'shared_recipe':np.zeros(1,dtype=np.uint8),'source_request':np.zeros(1,dtype=np.uint8)})
    source=SimpleNamespace(curves={case:(lambda time:0.) for case in worker.SOURCE_CASES},
        amounts={case:np.zeros(9) for case in worker.SOURCE_CASES})
    calls=[]
    def solve(*args,**kwargs):calls.append(kwargs.get('dense_output',False));return fake_solver(*args,**kwargs)
    def legacy_factory(core,parameters,curve,*,volume):
        def base(time,values):
            assert values.shape==(29,);return [0.]*29
        return base
    record={'segments':[]}
    traces,initial,parameters,reference=worker.execute(np,solve,core,journal,record,source,
        volume=5.25e-12,legacy_factory=legacy_factory)
    assert len(calls)==12 and sum(calls)==2 and sum(trace.y.shape[1] for trace in traces.values())==140
    assert len(journal.arrays)==51 and set(journal.arrays)==set(worker.raw_names())
    assert initial.shape==(37,) and reference.summary()['passed']
    assert all((trace.y[29:]==0).all() for trace in traces.values())
    for accuracy in worker.ACCURACIES:
        baseline=traces[accuracy+'_baseline']
        for case in ('zero',*worker.SOURCE_CASES):
            child=traces[accuracy+'_'+case]
            assert np.array_equal(child.y[:29,0].view(np.uint64),baseline.y[:29,-1].view(np.uint64))
            assert (child.y[29:,0].view(np.uint64)==0).all()


def test_failed_solver_returns_and_separate_rate_q_prefixes_are_preserved(worker):
    core=core_fixture();original=core.rates
    def rates(values,parameters):
        if values['ATP']<0:raise ValueError('manufactured returned-rate domain')
        return original(values,parameters)
    core.rates=rates;grid=np.asarray([0.,1.,2.]);initial=state();journal=MemoryJournal();records=[]
    def failed(*args,**kwargs):
        result=fake_solver(*args,**kwargs);result.y[0,1]=-1.;result.success=False;result.message='manufactured failed solve'
        return result
    with pytest.raises(ValueError):worker.solve_segment(np,failed,core,{},lambda time,y:[0.]*37,initial,
        'coarse_zero',grid,{'rtol':1e-10,'atol':np.ones(37)*1e-13},lambda time:0.,journal,records,dense=False)
    assert journal.arrays['coarse_zero_states'].shape==(37,3)
    assert journal.arrays['coarse_zero_states'][0,1]==-1.
    assert journal.arrays['coarse_zero_rates'].shape==(17,1)
    assert journal.arrays['coarse_zero_q'].shape==(1,3)


def test_exact_component_pending_caps_use_new_phase_allocation(worker):
    present={worker.SELF:114688,worker.ROOT_PRODUCER:32768}
    worker.component_pending(present,worker.RAW,262144)
    with pytest.raises(ValueError):worker.component_pending(present,worker.SELF,1)
    with pytest.raises(ValueError):worker.component_pending(present,worker.ROOT_PRODUCER,1)
    with pytest.raises(ValueError):worker.component_pending({},worker.RAW,262145)
    with pytest.raises(ValueError):worker.component_pending({},worker.RESULT,131073)
    with pytest.raises(ValueError):worker.component_pending({},'unregistered',0)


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
    assert len(worker.INPUTS)==len(set(worker.INPUTS))==38
    bad={**plan,'status':'FROZEN','approval_sha256':{worker.PEER_REVIEW:'b'*64,worker.ROOT_REVIEW:'c'*64,'../bad':'d'*64}}
    with pytest.raises(ValueError):worker.require_plan(bad,frozen=True)


def assessment_fixture(worker):
    core=core_fixture();initial=state();grid=np.asarray(worker.SOURCE_SECONDS)/60.
    traces={};parent_arrays={'initial':initial[:29].copy()}
    for label in worker.segment_labels():
        times=np.r_[0.,np.geomspace(1e-5,100.,19)] if label.endswith('_baseline') else grid.copy()
        trace=SimpleNamespace(t=times,y=np.repeat(initial[:,None],len(times),axis=1),
            observed_rates=np.zeros((17,len(times))),observed_q=np.zeros(len(times)))
        traces[label]=trace
        parent_arrays[label+'_times']=times.copy();parent_arrays[label+'_states']=trace.y[:29].copy()
        parent_arrays[label+'_rates']=trace.observed_rates.copy()
    source=SimpleNamespace(amounts={case:np.zeros(9) for case in worker.SOURCE_CASES})
    reference=SimpleNamespace(summary=lambda:{'passed':True,'unique_query_keys':2})
    def legacy_assessor(np,model,views,old_initial,source):
        assert old_initial.shape==(29,) and all(trace.y.shape[0]==29 for trace in views.values())
        result={key:0. for key in ('state_max_scaled','rate_max_scaled','meter_precision_max_scaled',
            'four_pool_drift_max_scaled','extended_formal_P_drift_max_scaled',
            'meter_vs_source_quad_max_scaled','meter_cumulative_source_max_scaled')}
        result.update(passed=True,metabolic_precision={},ATP_contrasts_vs_own_zero={},
            source_precision_max_absolute_M={},source_precision_is_separate=True)
        return result
    return core,traces,initial,source,parent_arrays,reference,legacy_assessor


def test_parent_rate_is_descriptive_but_parent29_and_balance_are_strict(worker):
    arguments=assessment_fixture(worker);parent_arrays=arguments[4]
    parent_arrays['fine_EGF_1nM_rates'][0,1]=1e6
    result=worker.assess(np,*arguments[:6],legacy_assessor=arguments[6])
    assert result['passed'] and result['parent_rate_max_scaled']>1.
    assert set(result)==set(worker.ASSESSMENT_FIELDS)
    parent_arrays['fine_EGF_1nM_states'][0,1]+=1e-2
    assert worker.assess(np,*arguments[:6],legacy_assessor=arguments[6])['passed'] is False
    arguments=assessment_fixture(worker);arguments[1]['fine_EGF_1nM'].y[29,1]=2e-12
    result=worker.assess(np,*arguments[:6],legacy_assessor=arguments[6])
    assert result['ATP_contrast_balance_max_absolute_M']>1e-12 and result['passed'] is False


def test_signed_direct_debit_and_native_precision_axes_are_not_clipped(worker):
    arguments=assessment_fixture(worker);traces=arguments[1]
    for accuracy in worker.ACCURACIES:
        trace=traces[accuracy+'_EGF_1nM'];trace.y[28]=np.linspace(0.,1e-30,10)
        trace.y[33]=381.*trace.y[28]/worker.TARGET_VOLUME
    traces['fine_EGF_1nM_tight'].y[33,1]=4e-14
    result=worker.assess(np,*arguments[:6],legacy_assessor=arguments[6])
    assert result['passed']
    diagnostic=result['ATP_ledger_diagnostics']['EGF_1nM']
    assert diagnostic['fine_direct_debit_M'][0]==0.
    assert all(value<0 for value in diagnostic['fine_direct_debit_M'][1:])
    precision=result['source_precision']['fine']['EGF_1nM']
    assert precision['contributions_max_absolute_M'][4]>0.
    assert precision['direct_contribution_max_absolute_M']>0.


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


def test_RAM_main_success_binds_all_37_state_members_and_source_scope(worker,monkeypatch):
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


def test_zero_interpolant_defect_is_not_assigned_to_a_reaction(worker):
    # Actual zero dynamics z'=0 but retained synthetic zero polynomial is
    # z~=1+epsilon*t. With all net reaction contrasts0 the balance residual
    # is -epsilon*t. Reporting it as residual preserves this discrepancy.
    grid=np.linspace(0.,2.,10);epsilon=4e-13
    loaded=np.ones(10);reference=1.+epsilon*grid
    residual=worker.balance_residuals(loaded,reference,np.zeros((8,10)),np.zeros(10),worker.TARGET_VOLUME)
    assert np.allclose(residual,loaded-reference,rtol=0.,atol=0.)
    assert 0.<max(map(abs,residual))<=1e-12
    assert not np.any(np.zeros((8,10)))


def test_complete_max_document_RAW_forecast_is_RAM_only(worker):
    arrays={'initial':state(),
        'shared_recipe':np.full(65536,255,dtype=np.uint8),
        'source_request':np.full(16384,255,dtype=np.uint8)}
    for label in worker.segment_labels():
        columns=20 if label.endswith('_baseline') else 10
        arrays.update({label+'_times':np.arange(columns,dtype=np.float64),
            label+'_states':np.full((37,columns),-float.fromhex('0x1.fffffffffffffp+1023')),
            label+'_rates':np.full((17,columns),float.fromhex('0x1.fffffffffffffp+1023')),
            label+'_q':np.zeros((1,columns))})
    assert set(arrays)==set(worker.raw_names())
    archive=io.BytesIO();np.savez(archive,**arrays)
    with zipfile.ZipFile(io.BytesIO(archive.getvalue())) as reader:
        expanded=sum(item.file_size for item in reader.infolist())
        assert len(reader.infolist())==51 and expanded<=157992
        assert max(item.file_size for item in reader.infolist())<=131072
    assert len(archive.getvalue())<=worker.raw_forecast()['maximum_STORED_equivalent_ZIP_bytes']<=262144
    print('complete maximum-document manufactured RAW:',len(archive.getvalue()),'bytes; expanded',expanded)
