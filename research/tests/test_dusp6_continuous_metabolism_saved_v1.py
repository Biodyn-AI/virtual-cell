"""Independent manufactured-only continuous-metabolism replay fixtures."""
import ast
import copy
import importlib.util
import io
import math
from pathlib import Path
import struct
import zipfile
import zlib

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('independent_continuous',ROOT/'code_history/review_dusp6_continuous_metabolism_saved_v1.py')
review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)


def toy_model():
    names=('ATP','ADP','AMP','NTP','NDP','Phosphate','NAD','NADH','Phosphocreatine','Creatine',
        *(f'other{i}' for i in range(17)))
    rates=tuple(f'r{i}' for i in range(17))
    return {'state_names':names,'rate_names':rates,'initial':{name:1. for name in names},
        'parameters':{'toy':1.},'expressions':{name:[('Rate',ast.Constant(0.))] for name in rates}}


def packet():
    model=toy_model();initial=np.array([1.]*27+[0.,0.]);arrays={'initial':initial};segments=[]
    amounts={case:np.diff(review.SOURCE_SECONDS)*(i+1)*1e-16 for i,case in enumerate(review.SOURCE_CASES)}
    for accuracy in ('coarse','fine'):
        for case in ('baseline','zero',*review.SOURCE_CASES):
            label=accuracy+'_'+case
            times=np.r_[0.,np.geomspace(1e-5,100.,19)] if case=='baseline' else np.array(review.SOURCE_SECONDS)/60.
            q=0. if case in ('baseline','zero') else (review.SOURCE_CASES.index(case)+1)*1e-16
            meter=q*(times*60.);values=np.tile(initial[:,None],(1,len(times)))
            for role,coefficient in review.VECTOR.items():
                index=27 if role=='PPi' else model['state_names'].index(review.ROLE_STATES[role])
                values[index]+=coefficient*meter/2.
            values[28]=meter
            arrays.update({label+'_times':times,label+'_states':values,
                label+'_rates':np.zeros((17,len(times))),label+'_q':np.full((1,len(times)),q)})
            segments.append({'label':label,'solver_returned':True,'solver':{'success':True,'message':'toy',
                'nfev':1,'njev':0,'nlu':0},'state_shape':list(values.shape),
                'rate_columns':len(times),'q_columns':len(times)})
    arrays['shared_recipe']=np.frombuffer(review.encoded({'toy':'recipe'}),dtype=np.uint8)
    arrays['source_request']=np.frombuffer(review.encoded({'toy':'request'}),dtype=np.uint8)
    return model,arrays,segments,amounts


def curves():
    return {case:(lambda time,value=(i+1)*1e-16:value) for i,case in enumerate(review.SOURCE_CASES)}


def archive(arrays):
    result=io.BytesIO()
    with zipfile.ZipFile(result,'w',compression=zipfile.ZIP_DEFLATED) as handle:
        for name,value in arrays.items():
            body=io.BytesIO();np.save(body,value,allow_pickle=False)
            handle.writestr(name+'.npy',body.getvalue())
    return result.getvalue()


def test_full51_namespace_12segments_140records_and_ratebits_are_independent():
    model,arrays,segments,amounts=packet();decoded=review.read_owned_npz(archive(arrays),complete=True)
    replay=review.audit_numeric(decoded,segments,model,amounts,curves(),source_passed=True)
    assert replay['passed'] and replay['complete_protocol_replayed'] and replay['published_state_columns']==140
    assert replay['rate_columns_replayed']==140 and replay['q_columns_replayed']==140
    assert replay['four_pool_drift_max_scaled']<1 and replay['extended_formal_P_drift_max_scaled']<1
    assert len(decoded)==51 and len(segments)==12
    mutated=copy.deepcopy(decoded)
    row=bytearray(mutated['fine_EGF_1nM_rates']['body']);row[:8]=struct.pack('<d',-0.)
    mutated['fine_EGF_1nM_rates']['body']=bytes(row)
    with pytest.raises(ValueError,match='RATE_BINARY64'):review.audit_numeric(mutated,segments,model,amounts,curves(),source_passed=True)
    mutated=copy.deepcopy(decoded)
    data=bytearray(mutated['coarse_no_EGF_q']['body']);data[:8]=struct.pack('<d',1e-30)
    mutated['coarse_no_EGF_q']['body']=bytes(data)
    with pytest.raises(ValueError,match='Q_BINARY64'):review.audit_numeric(mutated,segments,model,amounts,curves(),source_passed=True)


def test_strict_new_npy_namespace_crc_dtype_and_declared_fortran_order():
    model,arrays,segments,amounts=packet();payload=archive(arrays)
    with pytest.raises((ValueError,zipfile.BadZipFile)):review.read_owned_npz(payload[:-4],complete=True)
    bad=dict(arrays);bad['unregistered']=np.array([1.])
    with pytest.raises(ValueError):review.read_owned_npz(archive(bad),complete=True)
    fortran={key:np.asfortranarray(value) if value.ndim==2 else value.copy() for key,value in arrays.items()}
    views=review.read_owned_npz(archive(fortran),complete=True)
    assert views['coarse_zero_states']['fortran'] is True
    assert review.audit_numeric(views,segments,model,amounts,curves(),source_passed=True)['passed']
    for key in ('coarse_zero_states','fine_EGF_1nM_rates'):
        np.testing.assert_array_equal(review.numeric(views[key]),arrays[key])
    body=io.BytesIO();np.save(body,arrays['initial'],allow_pickle=False)
    malformed=body.getvalue().replace(b'False',b'    1',1)
    with pytest.raises(ValueError):review.primitives()['read_npy'](malformed)
    with pytest.raises(ValueError):review.read_owned_npz(payload+b'ignored tail',complete=True)
    bad=dict(arrays);bad['initial']=np.array([True]*29)
    with pytest.raises(ValueError):review.read_owned_npz(archive(bad),complete=True)


def test_whole_meter_is_mol_not_stateM_and_cumulative_bias_is_not_filtered():
    model,arrays,segments,amounts=packet()
    bad={key:value.copy() for key,value in arrays.items()}
    for accuracy in ('coarse','fine'):
        bad[accuracy+'_EGF_1nM_states'][28]*=1e-9
    replay=review.audit_numeric(review.read_owned_npz(archive(bad),complete=True),segments,model,amounts,curves(),source_passed=True)
    assert not replay['passed'] and replay['meter_vs_source_quad_max_scaled']>1
    # Each interval discrepancy is subthreshold at a large later increment,
    # while its accumulated prefix discrepancy exceeds the cumulative gate.
    expected=[(b-a)*1e-40 for a,b in zip(review.SOURCE_SECONDS,review.SOURCE_SECONDS[1:])]
    observed=[0.]
    for value in expected:observed.append(observed[-1]+value+0.6e-26)
    report=review.meter_comparison(observed,expected)
    assert report['interval']<1 and report['cumulative']>5


def test_exact_carry_negative_domain_partial_prefix_and_false_source_never_promote():
    model,arrays,segments,amounts=packet();decoded=review.read_owned_npz(archive(arrays),complete=True)
    assert not review.audit_numeric(decoded,segments,model,amounts,curves(),source_passed=False)['passed']
    bad={key:value.copy() for key,value in arrays.items()};bad['fine_zero_states'][27,0]=-0.
    with pytest.raises(ValueError,match='CARRY'):review.audit_numeric(review.read_owned_npz(archive(bad),complete=True),segments,model,amounts,curves(),source_passed=True)
    bad={key:value.copy() for key,value in arrays.items()};bad['fine_zero_states'][28,2]=-1e-30
    with pytest.raises(ValueError,match='NONNEGATIVE'):review.audit_numeric(review.read_owned_npz(archive(bad),complete=True),segments,model,amounts,curves(),source_passed=True)
    partial={key:value for key,value in arrays.items() if key in ('initial','shared_recipe','source_request') or key.startswith('coarse_baseline_')}
    partial['coarse_baseline_rates']=partial['coarse_baseline_rates'][:,:3]
    prefix=copy.deepcopy(segments[:1]);prefix[0]['rate_columns']=3
    report=review.audit_numeric(review.read_owned_npz(archive(partial)),prefix,model,amounts,curves(),source_passed=False)
    assert not report['passed'] and not report['complete_protocol_replayed'] and report['rate_columns_replayed']==3


def stream(header,segments):
    result=b'VHCDBF1\n';body=review.encoded(header).rstrip(b'\n');result+=struct.pack('<I',len(body))+body
    for left,right,m,E in segments:
        row=struct.pack('<ddB3x5d5d12d',left,right,1,right,0.,0.,0.,0.,right-left,0.,0.,0.,0.,
            m,E,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.)
        result+=row+struct.pack('<I',zlib.crc32(row))
    return result


def test_independent_actual_basis_q_division_right_knots_and_source_order():
    header={'schema':'native_dusp6_dense_stream_v1','case':'toy','protocol_sha256':'a'*64,
        'metadata_contract_sha256':'b'*64,'coordinates':['m_DUSP6','EIF4E'],
        'coordinate_scales':[2.,1.],'amount_basis':'retained_native_amount_coordinates',
        'concentration_unit':'nM','clock_unit':'source_second','provenance':'toy',
        'record_format':'<ddB3x5d5d12dI','record_bytes':200,'t_start':0.,'t_stop':86400.}
    steps=review.decode_stream(stream(header,[(0.,43200.,.2,.1),(43200.,86400.,.4,.1)]),header)
    constants={'kappa':.1,'Km':.2,'source_volume':2.,'concentration_unit':'nM','clock_unit':'source_second','provenance':'toy'}
    query=lambda t:review.curve_rate(steps,header,constants,t)
    expected=.1*.1*(.1/(.2+.1))*2.*1e-9
    assert struct.pack('<d',query(0.))==struct.pack('<d',expected)
    assert query(43200.)==.1*.2*(.1/(.2+.1))*2.*1e-9
    assert query(86400.)==query(43200.)
    with pytest.raises(ValueError):query(-1.)
    broken=bytearray(stream(header,[(0.,86400.,.2,.1)]));broken[-1]^=1
    with pytest.raises(ValueError):review.decode_stream(bytes(broken),header)


def test_json_parameter_adaptation_preserves_float_bits_and_rejects_lossy_values():
    assert review.binary_parameters({'x':1,'z':-0.})=={'x':1.,'z':-0.}
    assert struct.pack('<d',review.binary_parameters({'z':-0.})['z'])==struct.pack('<d',-0.)
    for value in (True,2**53+1,float('nan'),10**1000):
        with pytest.raises(ValueError):review.binary_parameters({'x':value})


def test_full381_recipe_has_all20_chargers_six_roles_and_no_omitted_boundaries():
    amino={aa:(aa+'_free',aa+'_charged',aa+'_empty',aa) for aa in review.AA}
    currencies={role:(role+'_id',role) for role in ('ATP','AMP','PPi','GTP','GDP','Pi','water','proton')}
    counts={aa:19 for aa in review.AA};counts['A']=20
    rows=[]
    for aa,(free,charged,empty,_) in amino.items():
        stoichiometry={free:-1,charged:1,empty:-1,'ATP_id':-1,'AMP_id':1,'PPi_id':1}
        producer={'reaction':'charger_'+aa,'native_charger':True,'direction':'forward','boundary':False,
            'charged_coefficient_in_direction':1,'stoichiometry':stoichiometry}
        rows.append({'aa':aa,'charged_id':charged,'empty_id':empty,'producers':[producer]})
    evidence={'models':[{'model':name,'amino_acids':copy.deepcopy(rows)} for name in ('REGP20','Human2_Ham')]}
    reference={'kind':'protein','event':'DUSP6_protein','reference':'NP_001937.2','length':381,
        'sequence_sha256':'a'*64,'counts':counts}
    result=review.expected_recipe_document(reference,amino,currencies,evidence)
    recipe=result['literal_recipe'];net=dict(recipe['net_terms'])
    assert len(recipe['chargers'])==20 and recipe['tRNA_cancellation_verified']
    assert {role:net[currencies[role][0]] for role in review.VECTOR}==review.VECTOR
    assert len(result['boundary_terms'])==23 and net['water_id']==-761 and net['proton_id']==1141
    assert sum(net[amino[aa][0]] for aa in review.AA)==-381
    assert result['boundary_supply_or_acceptance_proven'] is result['gross_tRNA_availability_proven'] is False
    broken=copy.deepcopy(evidence);broken['models'][1]['amino_acids'][-1]['producers'][0]['stoichiometry']['extra']=1
    with pytest.raises(ValueError):review.expected_recipe_document(reference,amino,currencies,broken)


def test_source_quadrature_all_four_metadata_barriers_precede_any_number(monkeypatch):
    def payload(last_count=9):
        data={case+'_quadrature_amounts':np.ones(last_count if i==3 else 9) for i,case in enumerate(review.SOURCE_CASES)}
        data.update({f'opaque{i}':np.array([i],dtype=np.uint8) for i in range(60)})
        return archive(data)
    broken=payload(8);valid=payload();decoded=[];original=np.frombuffer
    def spy(*args,**kwargs):decoded.append(True);return original(*args,**kwargs)
    monkeypatch.setattr(np,'frombuffer',spy)
    with pytest.raises(ValueError,match='METADATA_BARRIER'):review.source_quadrature(broken)
    assert decoded==[]
    result=review.source_quadrature(valid)
    assert len(decoded)==4 and set(result)==set(review.SOURCE_CASES)
    assert all(value.shape==(9,) and np.array_equal(value,np.ones(9)) for value in result.values())


def test_metadata_has_no_fresh_numpy_import_and_fifo_body_is_never_opened(monkeypatch):
    import builtins
    import stat
    from types import SimpleNamespace
    original=builtins.__import__
    def guarded(name,*args,**kwargs):
        if name=='numpy' or name.startswith('numpy.'):raise AssertionError('fresh NumPy import during metadata')
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',guarded)
    specification=importlib.util.spec_from_file_location('fresh_metadata_only',ROOT/review.SELF)
    module=importlib.util.module_from_spec(specification);specification.loader.exec_module(module)
    monkeypatch.setattr(module,'static_names',lambda:(toy_model()['state_names'],toy_model()['rate_names']))
    monkeypatch.setattr(module,'shared_metadata',lambda:{'numpy':{},'scipy':{}})
    result=module.metadata_contract()
    assert result['state_order'][-2:]==['PPi_accounting','cumulative_q_mol']
    assert len(module.INPUTS)==len(set(module.INPUTS))==31 and len(module.PHASE_FILES)==17
    opened=[]
    class FakePath:
        def __truediv__(self,_):return self
        def resolve(self):return self
        def lstat(self):return SimpleNamespace(st_mode=stat.S_IFIFO|0o600,st_nlink=1,st_size=32)
        def read_bytes(self):opened.append(True);raise AssertionError('FIFO body')
    monkeypatch.setattr(module,'ROOT',FakePath())
    with pytest.raises(ValueError):module.read(module.PLAN)
    assert opened==[]


def test_admission_verdict_requires_all_proofs_and_never_promotes_a_failed_source():
    valid={'failure':None,'published_state_columns':140}
    keys=('source_stage_passed','complete_protocol_replayed','numerical_criteria_passed','preservation_passed',
        'source_claims_verified','whole_recipe_verified','source_request_verified',
        'reader_and_source_origins_verified','parameter_source_copy_verified')
    valid.update({key:True for key in keys})
    assert review.verdict(valid)['passed'] and review.verdict(valid)['replay_complete']
    for key in keys:
        assert not review.verdict({**valid,key:False})['passed']
    assert review.verdict({**valid,'source_stage_passed':False})['preservation_passed'] is True


def test_pool_p_roundoff_matches_diagnostics_but_never_relaxes_either_gate():
    model,arrays,segments,amounts=packet()
    audit=review.audit_numeric(review.read_owned_npz(archive(arrays),complete=True),segments,model,amounts,curves(),source_passed=True)
    names=('state_max_scaled','rate_max_scaled','meter_precision_max_scaled','four_pool_drift_max_scaled',
        'extended_formal_P_drift_max_scaled','meter_vs_source_quad_max_scaled','meter_cumulative_source_max_scaled')
    published={key:audit[key] for key in names}
    published.update(passed=True,metabolic_precision=audit['metabolic_precision'],
        source_precision_max_absolute_M=audit['source_precision_max_absolute_M'],source_precision_is_separate=True,
        ATP_contrasts_vs_own_zero={case:{**row,'rule':'abs(fine_delta)>abs(fine_delta-coarse_delta) and same nonzero sign',
            'error_bound_or_required_amplitude_claimed':False} for case,row in audit['ATP_contrasts_vs_own_zero'].items()})
    published['four_pool_drift_max_scaled']+=0.5e-6
    assert review.verify_assessment(published,audit)['four_pool_drift_max_scaled']<=1e-6
    broken={**published,'four_pool_drift_max_scaled':audit['four_pool_drift_max_scaled']+2e-6}
    with pytest.raises(ValueError):review.verify_assessment(broken,audit)
    own_bad={**audit,'four_pool_drift_max_scaled':1.0000001,'numerical_criteria_passed':False}
    published['four_pool_drift_max_scaled']=1.
    assert review.verify_assessment(published,own_bad)['four_pool_drift_max_scaled']<1e-6
    source={'passed':True,'failure':None,'assessment':published,'all_inputs_unchanged_after':True,
        'source_unchanged_after':True,'libraries_unchanged_after':True,
        'preservation_checks':{key:True for key in ('public','source','libraries','raw','resources','whole_wall')}}
    with pytest.raises(ValueError):review.validate_source_claims(source,own_bad)


def test_main_parent_admission_failure_keeps_all_data_baselines_lazy(monkeypatch):
    import resource
    monkeypatch.setattr(resource,'setrlimit',lambda *args:None)
    monkeypatch.setattr(review,'identity',lambda name:{'bytes':1,'sha256':'a'*64})
    monkeypatch.setattr(review,'read',lambda name:{'metadata_contract_sha256':'b'*64})
    monkeypatch.setattr(review,'authenticate',lambda *args:({'public':{'bytes':1,'sha256':'c'*64}}, {'passed':True,'failure':None}))
    def rejected(*args):raise ValueError('UNACCEPTED_PARENT_DATASET')
    monkeypatch.setattr(review,'source_admission',rejected)
    opened=[]
    def forbidden(*args,**kwargs):opened.append(True);raise AssertionError('data baseline after failed source gate')
    for name in ('source_snapshot','raw_snapshot','library_snapshot','primary_model','recipe_from_sources'):
        monkeypatch.setattr(review,name,forbidden)
    monkeypatch.setattr(review,'resources',lambda **kwargs:{})
    class MemoryHandle:
        def __init__(self):self.body=b''
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def write(self,body):self.body=body;return len(body)
        def flush(self):pass
        def fileno(self):return 123
    handle=MemoryHandle();monkeypatch.setattr(review.os,'open',lambda *args:123)
    monkeypatch.setattr(review.os,'fdopen',lambda *args:handle);monkeypatch.setattr(review.os,'fsync',lambda *args:None)
    assert review.main('d'*64,'e'*64) is False and opened==[]
    output=review.strict_json(handle.body)
    assert output['passed'] is output['preservation_passed'] is output['replay_complete'] is False
    assert output['preservation_checks']=={'public':True,'resources':True,'source':False,'raw':False,'libraries':False}
    bounded=review.strict_json(review.bounded_result({**output,'oversized':'x'*20000}))
    assert bounded['passed'] is False and bounded['pre_publication_failure']==output['failure']


def test_full_RAM_main_success_and_failed_source_full_replay_remain_distinct(monkeypatch):
    import resource
    model,arrays,segments,amounts=packet();payload=archive(arrays)
    helpers=review.primitives();rates=review.held(review.KINETIC_HELPER,review.KINETIC_SHA,('binary_rates',))
    audit=review.audit_numeric(review.read_owned_npz(payload,complete=True),segments,model,amounts,curves(),source_passed=True)
    metrics=('state_max_scaled','rate_max_scaled','meter_precision_max_scaled','four_pool_drift_max_scaled',
        'extended_formal_P_drift_max_scaled','meter_vs_source_quad_max_scaled','meter_cumulative_source_max_scaled')
    assessment={key:audit[key] for key in metrics}
    assessment.update(passed=True,metabolic_precision=audit['metabolic_precision'],
        source_precision_max_absolute_M=audit['source_precision_max_absolute_M'],source_precision_is_separate=True,
        ATP_contrasts_vs_own_zero={case:{**row,'rule':'abs(fine_delta)>abs(fine_delta-coarse_delta) and same nonzero sign',
            'error_bound_or_required_amplitude_claimed':False} for case,row in audit['ATP_contrasts_vs_own_zero'].items()})
    source={'passed':True,'failure':None,'nominal_parameters':{'toy':1},'segments':segments,'loaded_origins':{},
        'assessment':assessment,'library_snapshot_before':{'fake':'unchanged'},'all_inputs_unchanged_after':True,
        'source_unchanged_after':True,'libraries_unchanged_after':True,
        'preservation_checks':{key:True for key in ('public','source','libraries','raw','resources','whole_wall')}}
    class FakePath:
        def __init__(self,name):self.name=name
        def read_bytes(self):
            assert self.name==review.RAW
            return payload
    class FakeRoot:
        def __truediv__(self,name):return FakePath(name)
    class MemoryHandle:
        def __init__(self):self.body=b''
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def write(self,body):self.body=body;return len(body)
        def flush(self):pass
        def fileno(self):return 123
    handle=MemoryHandle()
    monkeypatch.setattr(review,'ROOT',FakeRoot());monkeypatch.setattr(resource,'setrlimit',lambda *args:None)
    monkeypatch.setattr(review,'identity',lambda _:{'bytes':1,'sha256':'a'*64})
    monkeypatch.setattr(review,'read',lambda _:{'metadata_contract_sha256':'b'*64})
    monkeypatch.setattr(review,'authenticate',lambda *args:({'public':{'sha256':'c'*64}},source))
    monkeypatch.setattr(review,'source_admission',lambda _:{'identities':{'fake':'source'},'admission_sha256':'d'*64})
    monkeypatch.setattr(review,'source_snapshot',lambda _:{'fake':'source'})
    monkeypatch.setattr(review,'shared_metadata',lambda:{})
    monkeypatch.setattr(review,'library_snapshot',lambda _:({'fake':'unchanged'},{}))
    monkeypatch.setattr(review,'origin_membership',lambda *args:{'version':'manufactured'})
    monkeypatch.setattr(review,'source_projection',lambda _:(curves(),amounts,{'toy':'request'}))
    monkeypatch.setattr(review,'raw_snapshot',lambda _:{'present':True,'bytes':len(payload),'sha256':review.sha(payload),'mode':384})
    monkeypatch.setattr(review,'primary_model',lambda:model)
    monkeypatch.setattr(review,'recipe_from_sources',lambda:{'toy':'recipe'})
    monkeypatch.setattr(review,'primitives',lambda:helpers)
    monkeypatch.setattr(review,'held',lambda *args:rates)
    monkeypatch.setattr(review,'resources',lambda **kwargs:{})
    monkeypatch.setattr(review.os,'open',lambda *args:123);monkeypatch.setattr(review.os,'fdopen',lambda *args:handle)
    monkeypatch.setattr(review.os,'fsync',lambda *args:None)
    for source_passed in (True,False):
        source['passed']=source_passed;source['failure']=None if source_passed else {'code':'manufactured late failure'}
        assert review.main('e'*64,'f'*64) is source_passed
        result=review.strict_json(handle.body)
        assert result['schema']==review.OUTPUT_SCHEMA and result['passed'] is source_passed
        assert result['preservation_passed'] is result['replay_complete'] is result['numerical_criteria_passed'] is True
        assert result['published_state_columns']==result['rate_columns_replayed']==result['q_columns_replayed']==140
        assert type(source['nominal_parameters']['toy']) is int and result['new_solver_calls']==0


def test_early_approval_scope_rejects_unregistered_paths_before_identity(monkeypatch):
    opened=[]
    def identity(name):
        opened.append(name);return {'bytes':1,'sha256':('1' if name==review.PLAN else '2')*64}
    monkeypatch.setattr(review,'identity',identity)
    plan={'status':'FROZEN','input_sha256':{name:'a'*64 for name in review.INPUTS},
        'approval_sha256':{review.PEER:'b'*64,review.ROOT_REVIEW:'c'*64,'../private':'d'*64}}
    with pytest.raises(ValueError,match='EARLY_PUBLIC_INPUT_SCOPE'):review.authenticate(plan,'1'*64,'2'*64)
    assert opened==[review.PLAN,review.RESULT]


def test_only17_current_paths_are_credited_closed_source_and_other_reserves_charged(monkeypatch):
    import shutil
    import stat
    from types import SimpleNamespace
    sizes={name:17 for name in review.PHASE_FILES};closed=review.SOURCE_CHECKPOINTS
    sizes[closed]=1000000;sizes['ordinary-parent.data']=900000000
    inodes={name:i+1 for i,name in enumerate(sizes)}
    class FakePath:
        def __init__(self,name):self.name=name
        def exists(self):return self.name in sizes
        def is_symlink(self):return False
        def is_file(self):return self.exists()
        def resolve(self):return self
        def lstat(self):return SimpleNamespace(st_mode=stat.S_IFREG|0o600,st_nlink=1,st_dev=1,
            st_ino=inodes.setdefault(self.name,len(inodes)+1),st_size=sizes[self.name])
        stat=lstat
        def relative_to(self,_):return Path(self.name)
    class FakeRoot:
        def __truediv__(self,name):return FakePath(name)
        def rglob(self,_):return [FakePath(name) for name in sizes]
    policy={review.PHASE+'_scope':{'phase_files':list(review.PHASE_FILES),'maximum_complete_bytes':1048576},
        'open_phases':{review.PHASE:{'remaining_bytes':1048576},'primary':{'remaining_bytes':131072},
            'metadata':{'remaining_bytes':131072},'docs':{'remaining_bytes':16384}},
        'reserved_future_output_bytes':0,'new_private_caches':{},'maximum_project_path_visible_bytes':1090519040,
        'minimum_filesystem_free_bytes':1073741824}
    monkeypatch.setattr(review,'ROOT',FakeRoot());monkeypatch.setattr(review,'read',lambda _:policy)
    monkeypatch.setattr(review,'identity',lambda _:{'sha256':review.FIXED_PINS[review.POLICY]})
    monkeypatch.setattr(review,'Path',lambda _:SimpleNamespace(read_text=lambda:'MemAvailable: 9000000 kB\n'))
    monkeypatch.setattr(shutil,'disk_usage',lambda _:SimpleNamespace(free=10**10))
    expected=901000000+1048576+131072+131072+16384
    assert review.resources()['project_upper']==expected
    sizes[review.SELF]+=1000
    assert review.resources()['project_upper']==expected
    sizes[closed]+=1000000;sizes['unregistered-output']=37
    assert review.resources()['project_upper']==expected+1000037
    with pytest.raises(ValueError):review.resources(pending=8192)
    sizes[review.RAW]=262145
    with pytest.raises(ValueError):review.resources()
