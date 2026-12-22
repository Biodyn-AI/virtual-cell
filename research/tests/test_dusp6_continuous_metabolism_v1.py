"""Manufactured-only continuous-demand tests; no real source or kinetic defaults."""

import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


PATH = Path(__file__).resolve().parents[1]/'scripts/run_dusp6_continuous_metabolism_v1.py'


@pytest.fixture
def worker():
    spec = importlib.util.spec_from_file_location('manufactured_continuous_worker', PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_core():
    names = ('ATP','ADP','AMP','NTP','NDP','Phosphate','NAD','NADH',
        'Phosphocreatine','Creatine',*(f'other{i}' for i in range(17)))
    def rhs(state, parameters):
        if set(state)!=set(names) or any(not math.isfinite(v) or v<0 for v in state.values()):
            raise ValueError('STRICT_CORE_DOMAIN')
        return {name:0. for name in names}
    return SimpleNamespace(STATE_NAMES=names,RATE_NAMES=tuple(f'r{i}' for i in range(17)),
        rhs_minutes=rhs,rates=lambda state,parameters:{f'r{i}':float(i) for i in range(17)},
        nominal_parameters=lambda:{'manufactured':1.},
        nominal_initial_state=lambda:{name:1. for name in names})


class MemoryJournal:
    def __init__(self): self.arrays={}
    def append(self, arrays):
        assert not set(arrays)&set(self.arrays)
        self.arrays.update({name:np.asarray(value).copy() for name,value in arrays.items()})


def fake_solve(derivative, span, initial, **options):
    times=np.asarray(options['t_eval'],dtype=float)
    slope=np.asarray(derivative(0.,initial.copy()))
    states=np.asarray(initial)[:,None]+slope[:,None]*times
    return SimpleNamespace(t=times,y=states,success=True,message='manufactured',nfev=1,njev=0,nlu=0)


def fake_source(worker):
    curves={case:(lambda t,q=(i+1)*1e-10:q) for i,case in enumerate(worker.SOURCE_CASES)}
    return SimpleNamespace(curves=curves,
        amounts={case:np.diff(worker.SOURCE_SECONDS)*(i+1)*1e-10
            for i,case in enumerate(worker.SOURCE_CASES)})


def test_schedule_and_unique_paths(worker):
    assert len(worker.segment_labels())==12
    assert len(set(worker.segment_labels()))==12
    assert len(worker.INPUTS)==len(set(worker.INPUTS))
    assert len(worker.PHASE_FILES)==len(set(worker.PHASE_FILES))==17
    assert len(worker.raw_names())==51
    assert sum(20 if label.endswith('_baseline') else 10 for label in worker.segment_labels())==140


def test_time_aware_common_vector_and_units(worker):
    core=fake_core(); q_times=[]
    def curve(time): q_times.append(time); return 2e-10
    rhs=worker.continuous_rhs(core,{},curve,volume=2.)
    y=np.ones(29); y[27:]=0
    derivative=rhs(3.,y)
    assert q_times==[180.]
    rate=60.*2e-10/2.
    expected={'ATP':-381,'AMP':381,'NTP':-760,'NDP':760,'Phosphate':760}
    for name,n in expected.items(): assert derivative[core.STATE_NAMES.index(name)]==n*rate
    assert derivative[27]==381*rate and derivative[28]==60.*2e-10
    assert derivative[core.STATE_NAMES.index('ADP')]==0
    assert worker.formal_phosphate_change(core.STATE_NAMES,derivative[:28])==0
    np.testing.assert_array_equal(y,np.r_[np.ones(27),0.,0.])


def test_no_hidden_nM_conversion(worker):
    core=fake_core(); y=np.ones(29)
    derivative=worker.continuous_rhs(core,{},lambda t:1.,volume=2.)(0.,y)
    assert derivative[28]==60. and derivative[0]==-381.*30.


def test_internal_aux_extension_is_explicit_and_feedback_free(worker):
    core=fake_core(); rhs=worker.continuous_rhs(core,{},lambda t:0.,volume=2.)
    a=np.ones(29); b=a.copy(); b[27:]=[-1e-300,-1e-300]
    np.testing.assert_array_equal(rhs(0.,a),rhs(0.,b))
    for value in (math.nan,math.inf):
        b[27]=value
        with pytest.raises(ValueError): rhs(0.,b)


def test_strict_core_newton_abort_is_not_starvation(worker):
    core=fake_core(); y=np.ones(29); y[2]=-1e-300
    with pytest.raises(ValueError,match='STRICT_CORE_DOMAIN'):
        worker.continuous_rhs(core,{},lambda t:0.,volume=2.)(0.,y)


def test_funding_zero_products_and_zero_source(worker):
    core=fake_core(); y=np.ones(29)
    for name in ('AMP','NDP','Phosphate'): y[core.STATE_NAMES.index(name)]=0.
    y[27:]=0.
    worker.continuous_rhs(core,{},lambda t:1e-20,volume=2.)(0.,y)
    for name in ('ATP','NTP'):
        z=y.copy(); z[core.STATE_NAMES.index(name)]=0.
        with pytest.raises(ValueError,match='UNSUPPORTED_FUNDED_DOMAIN'):
            worker.continuous_rhs(core,{},lambda t:1e-20,volume=2.)(0.,z)
        worker.continuous_rhs(core,{},lambda t:0.,volume=2.)(0.,z)


@pytest.mark.parametrize('bad',[math.nan,math.inf,-1.,True])
def test_invalid_source_rate(worker,bad):
    with pytest.raises((ValueError,TypeError)):
        worker.continuous_rhs(fake_core(),{},lambda t:bad,volume=2.)(0.,np.ones(29))


def test_preserve_returned_prefix_before_bad_domain(worker):
    journal=MemoryJournal(); records=[]; core=fake_core()
    def failed(*args,**kw):
        state=np.ones((29,2)); state[27,1]=-1.
        return SimpleNamespace(t=np.asarray([0.,1.]),y=state,success=False,message='exposed failure',nfev=2,njev=0,nlu=0)
    with pytest.raises(ValueError):
        worker.solve_segment(np,failed,core,{},np.ones(29),'fine_zero',np.asarray([0.,1.]),
            {'rtol':1e-12,'atol':np.ones(29)*1e-15},lambda t:0.,2.,journal,records)
    assert set(journal.arrays)=={'fine_zero_times','fine_zero_states','fine_zero_rates','fine_zero_q'}
    assert journal.arrays['fine_zero_states'][27,1]==-1.
    assert records[0]['solver']['message']=='exposed failure'


def test_independent_rate_and_q_prefixes(worker):
    journal=MemoryJournal(); records=[]; core=fake_core(); calls=[]
    def curve(t):
        calls.append(t)
        if t==60.: raise ValueError('manufactured query failure')
        return 0.
    def returned(*args,**kw):
        return SimpleNamespace(t=np.asarray([0.,1.]),y=np.ones((29,2)),success=True,
            message='returned',nfev=0,njev=0,nlu=0)
    with pytest.raises(ValueError,match='manufactured query failure'):
        worker.solve_segment(np,returned,core,{},np.ones(29),'coarse_zero',np.asarray([0.,1.]),
            {'rtol':1e-10,'atol':np.ones(29)*1e-13},curve,2.,journal,records)
    assert journal.arrays['coarse_zero_rates'].shape==(17,2)
    assert journal.arrays['coarse_zero_q'].shape==(1,1)
    assert journal.arrays['coarse_zero_states'].shape==(29,2)


def test_full_manufactured_packet_12_solves_140_records(worker):
    core=fake_core(); journal=MemoryJournal(); report={'segments':[]}
    trajectories,initial,parameters=worker.execute(np,fake_solve,core,journal,report,fake_source(worker),volume=2.)
    assert len(trajectories)==12 and len(report['segments'])==12
    assert sum(value.y.shape[1] for value in trajectories.values())==140
    assert set(journal.arrays)==set(worker.raw_names())-{'shared_recipe','source_request'}
    assert all(value.y.shape[0]==29 for value in trajectories.values())
    for accuracy in worker.ACCURACIES:
        base=trajectories[accuracy+'_baseline'].y[:,-1]
        for case in ('zero',*worker.SOURCE_CASES):
            np.testing.assert_array_equal(trajectories[accuracy+'_'+case].y[:,0],base)
    assert parameters=={'manufactured':1.} and initial.shape==(29,)
    assessment=worker.assess(np,core,trajectories,initial,fake_source(worker))
    assert assessment['passed'] is True
    assert assessment['meter_vs_source_quad_max_scaled']<1e-5
    assert sum(array.nbytes for array in journal.arrays.values())<262144


def test_symmetric_comparison_boundary(worker):
    a=np.asarray([1.]); b=np.asarray([1.+1e-5])
    assert worker.scaled_error(np,a,b,0.,1e-5)==worker.scaled_error(np,b,a,0.,1e-5)
    assert worker.scaled_error(np,a,b,0.,1e-5)<1.


def test_fallback_preserves_failure_and_never_promotes(worker):
    report={'passed':False,'failure':{'code':'ORIGINAL'},'padding':'x'*70000}
    fallback=worker.bounded_result(report)
    assert len(fallback)<=65536
    import json
    value=json.loads(fallback)
    assert value['passed'] is False and value['failure']['code']=='RESULT_CAP'
    assert value['pre_publication_failure']=={'code':'ORIGINAL'}


def test_exact_current_phase_credit(worker):
    assert worker.project_bound(1000,200,300,50)==1000+1048576+300
    assert worker.project_bound(1037,200,300,50)==1037+1048576+300
    with pytest.raises(ValueError): worker.project_bound(1000,1048576,300,1)


def test_stream_basis_crc_padding_and_context(worker):
    import json
    import struct
    import zlib
    header={'schema':'native_dusp6_dense_stream_v1','case':'no_EGF','protocol_sha256':'a'*64,
        'metadata_contract_sha256':'b'*64,'coordinates':['m_DUSP6','EIF4E'],
        'coordinate_scales':[2.,3.],'amount_basis':'retained_native_amount_coordinates',
        'concentration_unit':'nM','clock_unit':'source_second','provenance':'native_dusp6_dense_source_v1/no_EGF',
        'record_format':'<ddB3x5d5d12dI','record_bytes':200,'t_start':0.,'t_stop':86400.}
    body=(json.dumps(header,sort_keys=True,separators=(',',':'))+'\n').encode()
    prefix=struct.pack('<ddB3x5d5d12d',0.,86400.,1,86400.,0.,0.,0.,0.,
        86400.,0.,0.,0.,0.,2.,3.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.)
    packet=b'VHCDBF1\n'+struct.pack('<I',len(body))+body+prefix+struct.pack('<I',zlib.crc32(prefix))
    class Step:
        def __init__(self,**kw): self.__dict__.update(kw)
    steps=worker.decode_stream(packet,header,Step)
    assert len(steps)==1 and steps[0].D==[[2.,3.],[0.,0.]]
    broken=bytearray(packet);broken[-1]^=1
    with pytest.raises(ValueError,match='CRC'):worker.decode_stream(bytes(broken),header,Step)
    with pytest.raises(ValueError,match='HEADER'):
        worker.decode_stream(packet,dict(header,case='EGF_1nM'),Step)


def test_only_four_quadrature_arrays_are_decoded(worker):
    import io
    import zipfile
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w') as archive:
        for case in worker.SOURCE_CASES:
            member=io.BytesIO();np.save(member,np.arange(9,dtype=float),allow_pickle=False)
            archive.writestr(case+'_quadrature_amounts.npy',member.getvalue())
        archive.writestr('DO_NOT_DECODE_STATES.npy',b'poison')
    values=worker.select_quadrature(np,stream.getvalue())
    assert set(values)==set(worker.SOURCE_CASES)
    for value in values.values():np.testing.assert_array_equal(value,np.arange(9))


def test_recipe_net_validation_full_boundary_ownership(worker):
    amino=[f'AA_{i}' for i in range(20)]
    currencies={role:[role,'c'] for role in (*worker.ROLE_VECTOR,'water','proton')}
    counts={name:19 for name in amino};counts[amino[0]]=20
    net={**{role:n for role,n in worker.ROLE_VECTOR.items()},'water':-761,'proton':1141,
        'VHC_DUSP6_signal_replay_chain_c':1,**{name:-count for name,count in counts.items()}}
    recipe={'reference':{'event':'DUSP6_protein','length':381},'currencies':currencies,
        'net_terms':sorted(net.items()),'free_amino_ids':amino,'counts':dict(zip(worker.AA,counts.values())),
        'tRNA_cancellation_verified':True,'chargers':[{}]*20}
    document=worker.recipe_document(recipe)
    assert len(document['boundary_terms'])==23
    assert document['boundary_supply_or_acceptance_proven'] is False
    recipe['net_terms'].append(['EXTRA_UNOWNED',1])
    with pytest.raises(ValueError):worker.recipe_document(recipe)


def test_public_source_admission_gate_before_raw(worker,monkeypatch):
    pins={name:str(i%10)*64 for i,name in enumerate(worker.SOURCE_PUBLIC)}
    source={'passed':False,'protocol_sha256':pins[worker.SOURCE_FINAL],
        'metadata_contract_sha256':'b'*64,'raw_artifacts':{name:{'bytes':100,'sha256':'c'*64}
            for name in worker.SOURCE_ARTIFACTS}}
    admission={'schema':'native_dusp6_dense_source_saved_review_v1d','passed':True,'saved_dataset_accepted':True,
        'protocol_sha256':pins[worker.SOURCE_ADMISSION_PLAN],'original_source_stage_passed':False,
        'source_protocol_success_claimed':False,'qualified_failure':True,'preservation_passed':True,
        'replay_complete':True,'numerical_criteria_passed':True,'all_eight_operation_trees_verified':True,
        'metadata_copy_scope_verified':True,'prior_V1b_failure_preserved':True,
        'raw_mode_owner_links_verified_before_after':True,'constructor_reference_verified':True,
        'coordinate_scale_reference_verified':True,'bindings_copy_scope_verified':True,'failure':None,
        'raw_artifacts':{name:{**row,'mode':384} for name,row in source['raw_artifacts'].items()}}
    monitor={'schema':'native_dusp6_dense_source_saved_exit_v1d','passed':True,
        'protocol_sha256':pins[worker.SOURCE_ADMISSION_PLAN],'review_sha256':pins[worker.SOURCE_ADMISSION],
        'controller_returncode':0,'stop_reason':None,'owned_descendants_remaining_at_exit':[]}
    closure={'schema':'native_dense_saved_preservation_v1d','preservation_passed':True,
        'saved_dataset_accepted':True,'protocol_sha256':pins[worker.SOURCE_ADMISSION_PLAN],
        'review_sha256':pins[worker.SOURCE_ADMISSION],'monitor_sha256':pins[worker.SOURCE_ADMISSION_MONITOR],
        'source_raw_artifacts':admission['raw_artifacts']}
    records={worker.SOURCE_RESULT:source,worker.SOURCE_ADMISSION:admission,
        worker.SOURCE_ADMISSION_MONITOR:monitor,worker.SOURCE_ADMISSION_CLOSURE:closure}
    monkeypatch.setattr(worker,'read',lambda name:records[name])
    answer=worker.source_graph({'input_sha256':pins})
    assert set(answer['identities'])==set(worker.SOURCE_ARTIFACTS)
    assert answer['original_source_stage_passed'] is False
    for key in ('passed','saved_dataset_accepted','raw_mode_owner_links_verified_before_after',
        'constructor_reference_verified','coordinate_scale_reference_verified','bindings_copy_scope_verified'):
        admission[key]=False
        with pytest.raises(ValueError):worker.source_graph({'input_sha256':pins})
        admission[key]=True
    monitor['passed']=False
    with pytest.raises(ValueError):worker.source_graph({'input_sha256':pins})


def test_final_checks_keep_first_failure_and_never_promote(worker):
    report={'passed':False,'failure':{'code':'ORIGINAL'}};calls=[]
    worker.finish_checks(report,{'a':lambda:calls.append('a'),'b':lambda:calls.append('b')})
    assert calls==['a','b'] and report['passed'] is False and report['failure']['code']=='ORIGINAL'
    report={'passed':True,'failure':None}
    def bad():raise ValueError('LATE')
    worker.finish_checks(report,{'bad':bad,'after':lambda:calls.append('after')})
    assert report['passed'] is False and report['failure']['code']=='LATE' and calls[-1]=='after'


def test_main_early_failure_never_reads_source_or_installed_libraries(worker,monkeypatch):
    import json
    outputs=[];calls=[]
    plan={'metadata_contract_sha256':'a'*64,'input_sha256':{},'approval_sha256':{}}
    monkeypatch.setattr(worker,'read',lambda name:plan)
    monkeypatch.setattr(worker,'require_plan',lambda *a,**k:None)
    monkeypatch.setattr(worker,'verify_approvals',lambda *a:None)
    def bad_auth(*args,**kw):raise ValueError('PUBLIC_AUTH_FAILED')
    monkeypatch.setattr(worker,'authenticate',bad_auth)
    for name in ('source_graph','source_snapshot','library_snapshot','load_core','numerical_modules'):
        monkeypatch.setattr(worker,name,lambda *a,label=name,**k:calls.append(label))
    monkeypatch.setattr(worker,'resources',lambda *a,**kw:{})
    monkeypatch.setattr(worker,'write_exclusive',lambda name,payload,cap,guard:outputs.append(json.loads(payload)))
    monkeypatch.setattr(worker.signal,'signal',lambda *a:None)
    monkeypatch.setattr(worker.signal,'setitimer',lambda *a:None)
    monkeypatch.setattr(worker.resource,'setrlimit',lambda *a:None)
    assert worker.main('b'*64,'c'*64) is False
    assert not calls and outputs[0]['failure']['code']=='PUBLIC_AUTH_FAILED'
    assert outputs[0]['preservation_checks']['source'] is False


def test_full_raw_width_forecast_in_RAM(worker):
    import io
    import zipfile
    buffers={};arrays={'initial':np.ones(29),'shared_recipe':np.zeros(65536,dtype=np.uint8),
        'source_request':np.zeros(16384,dtype=np.uint8)}
    for label in worker.segment_labels():
        n=20 if label.endswith('_baseline') else 10
        arrays.update({label+'_times':np.arange(n,dtype=float),label+'_states':np.ones((29,n)),
            label+'_rates':np.ones((17,n)),label+'_q':np.ones((1,n))})
    for name,array in arrays.items():
        stream=io.BytesIO();np.save(stream,array,allow_pickle=False);buffers[name]=stream.getvalue()
    assert sum(map(len,buffers.values()))<=worker.RAW_BOUNDS['total_expanded_bytes']
    target=io.BytesIO()
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_STORED) as archive:
        for name,body in buffers.items():archive.writestr(name+'.npy',body)
    assert len(buffers)==51 and len(target.getvalue())<262144


def test_parameter_hashes_are_exact_width(worker):
    assert all(len(value)==64 and set(value)<=set('0123456789abcdef') for value in worker.FIXED_PINS.values())


def test_independent_replay_inputs_are_explicit(worker):
    expected={
        'code_history/review_glycolysis_minute_saved_v1.py':'5650556b303fabd9088208899f9576bff2de70d6638174b1606c4e6f21d214c7',
        'code_history/review_pten_amount_impulse_saved_v1.py':'083a06e37b96c3179d2ff937d52ced95905846de20456e24b16ac8331e398890',
        'data/glycolysis_v0_7_6/src/enzyme_rates.jl':'743581f2836471986243a81cfeaea5a40642d7a872106da2375b96399df4996b',
        'data/glycolysis_v0_7_6/src/model_parameters.jl':'1bb7ed565d75ab026b03b359b9b09ef19259bdf0d07f1dad4d3ac100e962546c',
        'data/glycolysis_v0_7_6/src/ODEs.jl':'0379437469a3bdd9dcf2a676bba9c0ad592627c8df89bdccea9206574147fc3c',
    }
    assert len(worker.INPUTS)==len(set(worker.INPUTS))==31
    assert {name:worker.FIXED_PINS[name] for name in expected}==expected
    assert set(expected)<=set(worker.INPUTS)


def test_whole_recipe_has_exact_integer_phosphate_identity(worker):
    assert 3*(-381)+381+2*381+3*(-760)+2*760+760==0
    assert 'ADP' not in worker.ROLE_STATES.values()


def test_json_file_kind_is_checked_before_body_read(worker,monkeypatch):
    import stat
    reads=[]
    class FakePath:
        def __truediv__(self,name):return self
        def lstat(self):return SimpleNamespace(st_mode=stat.S_IFIFO|0o600,st_size=10,st_nlink=1)
        def resolve(self):return self
        def is_symlink(self):return False
        def read_bytes(self):reads.append('body');return b'{}'
    monkeypatch.setattr(worker,'ROOT',FakePath())
    with pytest.raises(ValueError):worker.read('manufactured.json')
    assert reads==[]


def test_zero_source_retains_core_derivative_signed_zero(worker):
    core=fake_core()
    core.rhs_minutes=lambda state,parameters:{name:-0. for name in core.STATE_NAMES}
    actual=worker.continuous_rhs(core,{},lambda t:0.,volume=2.)(0.,np.ones(29))
    assert all(math.copysign(1.,value)<0 for value in actual[:27])


def test_exact_carryover_includes_signed_zero(worker):
    journal=MemoryJournal();core=fake_core();initial=np.r_[np.ones(27),0.,0.]
    def wrong(*args,**kw):
        states=np.repeat(initial[:,None],2,axis=1);states[27,0]=-0.
        return SimpleNamespace(t=np.asarray([0.,1.]),y=states,success=True,message='manufactured sign change',
            nfev=0,njev=0,nlu=0)
    with pytest.raises(ValueError,match='OWN_BASELINE_EXACT_CARRY'):
        worker.solve_segment(np,wrong,core,{},initial,'fine_zero',np.asarray([0.,1.]),
            {'rtol':1e-12,'atol':np.ones(29)*1e-15},lambda t:0.,2.,journal,[])
    assert math.copysign(1.,journal.arrays['fine_zero_states'][27,0])<0


def test_constructor_failure_retains_owned_raw_even_without_journal(worker,monkeypatch):
    import ast
    import hashlib
    import os
    import stat
    storage={};touches=[]
    class FakePath:
        def exists(self):return 'body' in storage
        def is_symlink(self):return False
        def resolve(self):return self
        def lstat(self):return SimpleNamespace(st_mode=stat.S_IFREG|0o600,st_size=len(storage['body']),
            st_uid=os.getuid(),st_nlink=1,st_dev=1,st_ino=2,st_mtime_ns=3)
    path=FakePath()
    class FakeRoot:
        def __truediv__(self,name):touches.append(name);return path
    monkeypatch.setattr(worker,'ROOT',FakeRoot())
    monkeypatch.setattr(worker,'digest',lambda value:hashlib.sha256(storage['body']).hexdigest())
    def broken_constructor(*args,**kwargs):
        storage['body']=b'PK\x05\x06'+b'\0'*18
        raise OSError('failure after exposing raw prefix')
    journal=None
    with pytest.raises(OSError):journal=worker.CheckedJournal(np,path,broken_constructor,lambda extra:None)
    assert journal is None
    tree=ast.parse(Path(worker.__file__).read_text())
    main=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='main')
    owned=next(node for node in ast.walk(main) if isinstance(node,ast.FunctionDef) and node.name=='raw_after')
    context={**vars(worker),'report':{},'journal':None,'raw_authorized':True}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[owned],type_ignores=[])),'owned_raw_witness','exec'),context)
    context['raw_after']()
    observed=context['report']['raw']
    assert observed['bytes']==22 and observed['sha256']==hashlib.sha256(storage['body']).hexdigest()
    assert observed['member_accounting_available'] is False and observed['completed_append_members'] is None
    touches.clear();context['raw_authorized']=False
    with pytest.raises(ValueError,match='RAW_NAMESPACE_UNAVAILABLE'):context['raw_after']()
    assert touches==[]


def test_cumulative_meter_catches_accumulated_subthreshold_interval_bias(worker):
    core=fake_core();journal=MemoryJournal();record={'segments':[]}
    source=SimpleNamespace(curves={case:lambda t:1e-40 for case in worker.SOURCE_CASES},
        amounts={case:np.diff(worker.SOURCE_SECONDS)*1e-40 for case in worker.SOURCE_CASES})
    traces,initial,_=worker.execute(np,fake_solve,core,journal,record,source,volume=2.)
    for accuracy in worker.ACCURACIES:
        for case in worker.SOURCE_CASES:traces[accuracy+'_'+case].y[28]+=np.arange(10)*0.6e-26
    result=worker.assess(np,core,traces,initial,source)
    assert result['meter_vs_source_quad_max_scaled']<1.
    assert result['passed'] is False
    assert result['meter_cumulative_source_max_scaled']>5.
