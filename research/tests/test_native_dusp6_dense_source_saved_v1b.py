"""Manufactured-only tests of qualified saved-data admission; no real data reads."""
import copy
import hashlib
import importlib.util
from pathlib import Path
import runpy

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
path=ROOT/'code_history/review_native_dusp6_dense_source_saved_v1b.py'
spec=importlib.util.spec_from_file_location('native_saved_v1b',path)
review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)


def legacy_closure():
    rows=[['public_'+str(i),i,'a'*64] for i in range(22)]
    return {'schema':'phase_completion_v1','status':'PASSED source numerical checks',
        'columns':['path','bytes','sha256'],'inputs_unchanged':44,'REMOTE_entries':rows}


def source_failure():
    fault={'type':'AttributeError','message':review.FAULT_MESSAGE,
        'complete_message_sha256':review.FAULT_SHA256}
    source={'passed':False,'failure':fault,'final_check_failure':copy.deepcopy(fault),
        'all_pins_unchanged_after':True,'old_cache_unchanged_after':True,'library_state_unchanged_after':True,
        'accepted_steps':2139,'elapsed_seconds':161.,'physical_clock_validated':False,
        'new_metabolic_or_LP_solves':0,'cases':{case:{'completed':True,'quadrature_complete':True} for case in review.CASES},
        'paired_comparisons':{case:{} for case in ('no_EGF','EGF_1nM')}}
    failed={'passed':False,'failure':{'type':'ValueError','message':'PUBLIC_PARENT_PRESERVATION'},
        'replay_complete':False,'numerical_criteria_passed':False,'preservation_passed':False,
        'source_result_sha256':review.ORIGINAL_RESULT_SHA}
    ended={'passed':False,'controller_returncode':1,'stop_reason':None,
        'source_result_passed':False,'owned_descendants_remaining_at_exit':[],
        'final_check_failure':'ValueError: NATIVE_SOURCE_DID_NOT_PASS'}
    return source,failed,ended


def test_contract_has_small_outer_graph_and_keeps_original_failures_explicit():
    contract=review.contract()
    assert len(review.INPUTS)==len(set(review.INPUTS))==15
    assert len(review.PHASE_FILES)==len(set(review.PHASE_FILES))==13
    assert contract['original_source_stage_passed'] is False
    assert contract['original_checker_passed'] is False
    assert contract['historical_end_origin_check_performed'] is False
    assert contract['source_internal_resources_after_present'] is False
    assert contract['expected_accepted_steps']==2139 and contract['checkpoint_members']==64
    assert contract['new_BDF_native_metabolic_or_LP_solves']==0
    assert len(review.encoded(contract))<2500


def test_two_exact_public_closure_schemas_have_typed_descriptor_links_only():
    old=legacy_closure()
    assert review.selected_public_descriptor(old,'public_0','V5')=={'bytes':0,'sha256':'a'*64}
    for change in ({'status':True},{'inputs_unchanged':True},{'columns':['path','sha256','bytes']},
                   {'schema':'other'},{'REMOTE_entries':old['REMOTE_entries'][:-1]}):
        with pytest.raises(ValueError):review.selected_public_descriptor({**old,**change},'public_0','V5')
    analytic={'schema':'analytic_source_binding_preservation_v1','preservation_passed':True,
        'independent_review_sha256':'a'*64,'entries':[['selected.json',5,'a'*64]]}
    assert review.selected_public_descriptor(analytic,'selected.json','analytic')=={'bytes':5,'sha256':'a'*64}
    bad=copy.deepcopy(analytic);bad['entries'][0][1]=True
    with pytest.raises(ValueError):review.selected_public_descriptor(bad,'selected.json','analytic')
    # An opaque descriptor is returned, never opened or recursively traversed.
    old['REMOTE_entries'][0][0]='../unopened-ancestor-array.npz'
    assert review.selected_public_descriptor(old,'../unopened-ancestor-array.npz','V5')['bytes']==0


def test_only_exact_missing_np_fault_after_completed_source_is_qualifiable():
    source,failed,ended=source_failure()
    assert review.qualify_failure(source,failed,ended)
    assert source['passed'] is failed['passed'] is False
    for key,value in (('passed',True),('old_cache_unchanged_after',False),('resources_after',{}),
                      ('artifact_binding_failure',{'message':'another fault'})):
        bad=copy.deepcopy(source);bad[key]=value
        with pytest.raises(ValueError):review.qualify_failure(bad,failed,ended)
    bad=copy.deepcopy(source);bad['failure']['message']='another AttributeError'
    with pytest.raises(ValueError):review.qualify_failure(bad,failed,ended)
    bad=copy.deepcopy(ended);bad['stop_reason']='Resource guard'
    with pytest.raises(ValueError):review.qualify_failure(source,failed,bad)


def test_recorded_initial_origins_bind_current_record_members_not_historical_end_objects():
    names={'numpy':'numpy','scipy':'scipy','libsbml':'python-libsbml','roadrunner':'libroadrunner'}
    versions={'numpy':'2.4.6','scipy':'1.17.1','libsbml':'5.21.2','roadrunner':'2.10.0'}
    site='/home/ubuntu/virtual-human-cell/.venv/lib/python3.11/site-packages'
    origins={name:{'file':site+'/'+name+'/__init__.py','spec_origin':site+'/'+name+'/__init__.py',
        'version':versions[name]} for name in names}
    members={distribution:{origins[name]['file']} for name,distribution in names.items()}
    assert review.initial_origin_membership(origins,members)
    broken=copy.deepcopy(origins);broken['roadrunner']['file']='/unregistered/roadrunner.py'
    with pytest.raises(ValueError):review.initial_origin_membership(broken,members)
    assert review.contract()['historical_end_origin_check_performed'] is False


def test_complete_four_case_claims_are_checked_even_though_source_stage_is_false():
    helper=review.load_helper()
    oldtest=ROOT/'tests/test_native_dusp6_dense_source_saved_v1.py'
    assert hashlib.sha256(oldtest.read_bytes()).hexdigest()=='0aee3ca707f125060c497df4a75fcf2c7b9cac17d3ebe0c1d3b0b5931ae16e94'
    factory=runpy.run_path(str(oldtest),run_name='manufactured_fixture_only')['manufactured_complete_evidence']
    streams,arrays,metadata,old,bindings=factory()
    replay=helper['replay_complete'](streams,arrays,metadata,old,bindings,helper['load_oracle'](),source_passed=False)
    claims={}
    for case,own in replay['case_reports'].items():
        claims[case]={key:own[key] for key in ('accepted_steps','certificate_count','certificate_reports_sha256','coverage_source_seconds','counter_diagnostics')}
        claims[case].update(completed=True,quadrature_complete=True,
            quadrature_evaluations=arrays[case+'_quadrature_evaluations'].tolist(),
            point_check={'qprime_bitwise_equal':True,'points':11,'literal_rate_error':0.},
            projection_error=0.,projected_q_error=0.,quadrature_counter_error=0.,last_state_error=0.,
            V5_comparison={'native':0.,'counters':0.})
    source={'passed':False,'accepted_steps':4,'cases':claims,'paired_comparisons':copy.deepcopy(replay['paired_comparisons'])}
    metadata['case_diagnostics']=copy.deepcopy(claims)
    assert review.completed_claims(source,metadata,replay,arrays)
    bad=copy.deepcopy(source);bad['paired_comparisons']['no_EGF']['diagnostic_query_sha256']='f'*64
    with pytest.raises(ValueError):review.completed_claims(bad,metadata,replay,arrays)
    bad=copy.deepcopy(source);bad['cases'][review.CASES[0]]['completed']=False
    with pytest.raises(ValueError):review.completed_claims(bad,metadata,replay,arrays)


def test_new_admission_never_relabels_source_or_recovers_missing_historical_check():
    valid={'original_source_stage_passed':False,'original_checker_passed':False,
        'qualified_failure':True,'preservation_passed':True,'replay_complete':True,
        'numerical_criteria_passed':True,'accepted_steps':2139,'failure':None,
        'source_context_verified':True,'completed_source_claims_verified':True,
        'recorded_initial_origins_current_RECORD_verified':True,'current_reader_numpy_RECORD_verified':True}
    result=review.admission_verdict(valid)
    assert result['passed'] is result['saved_dataset_accepted'] is True
    assert result['original_source_stage_passed'] is result['historical_end_origin_check_performed'] is False
    assert result['source_internal_resources_after_present'] is False
    for key in ('source_context_verified','completed_source_claims_verified',
                'recorded_initial_origins_current_RECORD_verified','current_reader_numpy_RECORD_verified'):
        bad=dict(valid);del bad[key]
        assert not review.admission_verdict(bad)['passed']
        assert not review.admission_verdict({**valid,key:False})['passed']
    for key,value in (('numerical_criteria_passed',False),('preservation_passed',False),('accepted_steps',4)):
        assert not review.admission_verdict({**valid,key:value})['passed']


def test_new_freeze_graph_rejects_scope_changes_without_reading_unapproved_paths():
    draft={'schema':review.PLAN_SCHEMA,'phase':review.PHASE,'status':'DRAFT','contract':review.contract(),
        'contract_sha256':review.sha(review.encoded(review.contract())),
        'input_sha256':{name:'a'*64 for name in review.INPUTS},'approval_sha256':{}}
    approvals={review.ROOT_REVIEW:'b'*64,review.PEER:'c'*64}
    frozen={**draft,'status':'FROZEN','approval_sha256':approvals}
    peer={'passed':True,'draft_sha256':'d'*64,'contract_sha256':draft['contract_sha256']}
    root={**peer,'peer_sha256':'c'*64,'producer_sha256':'a'*64}
    assert review.check_freeze_graph(frozen,draft,root,peer,'d'*64)
    with pytest.raises(ValueError):review.check_freeze_graph({**frozen,'unexpected':'scope'},draft,root,peer,'d'*64)


def root_module():
    path=ROOT/review.ROOT_PRODUCER
    spec=importlib.util.spec_from_file_location('manufactured_root_registration',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_root_resources_credit_exact37_paths_and_charge_unregistered_bytes(monkeypatch):
    from types import SimpleNamespace
    import stat
    root=root_module();old=list(review.load_helper()['PHASE_FILES']);new=list(review.PHASE_FILES)
    sizes={name:17 for name in (*old,*new)};sizes[old[-6]]=1000000;sizes['unregistered-parent.data']=900000000
    inodes={name:index+1 for index,name in enumerate(sizes)}
    class FakePath:
        def __init__(self,name):self.name=name
        def exists(self):return self.name in sizes
        def is_symlink(self):return False
        def is_file(self):return self.exists()
        def resolve(self):return self
        def lstat(self):
            return SimpleNamespace(st_mode=stat.S_IFREG|0o600,st_nlink=1,st_dev=1,
                st_ino=inodes.setdefault(self.name,len(inodes)+1),st_size=sizes[self.name])
        stat=lstat
        def relative_to(self,_):return Path(self.name)
    class FakeRoot:
        def __truediv__(self,name):return FakePath(name)
        def rglob(self,_):return [FakePath(name) for name in sizes]
    policy={review.PHASE+'_scope':{'phase_files':new,'maximum_complete_bytes':131072},
        'native_dusp6_dense_source_v1_scope':{'phase_files':old,'maximum_complete_bytes':4194304},
        'open_phases':{review.PHASE:{'remaining_bytes':131072},'native_dusp6_dense_source_v1':{'remaining_bytes':4194304},
            'metadata':{'remaining_bytes':131072},'docs':{'remaining_bytes':16384}},
        'reserved_future_output_bytes':0,'new_private_caches':{},
        'maximum_project_path_visible_bytes':1090519040,'minimum_filesystem_free_bytes':1073741824}
    monkeypatch.setattr(root,'ROOT',FakeRoot());monkeypatch.setattr(root,'read',lambda _:policy)
    monkeypatch.setattr(root,'sha',lambda _:root.POLICY_SHA)
    monkeypatch.setattr(root.shutil,'disk_usage',lambda _:SimpleNamespace(free=10**10))
    monkeypatch.setattr(root,'Path',lambda _:SimpleNamespace(read_text=lambda:'MemAvailable: 9000000 kB\n'))
    monkeypatch.setattr(review,'ROOT',FakeRoot());monkeypatch.setattr(review,'read',lambda _:policy)
    monkeypatch.setattr(review,'identity',lambda _:{'sha256':review.POLICY_SHA})
    monkeypatch.setattr(review,'Path',lambda _:SimpleNamespace(read_text=lambda:'MemAvailable: 9000000 kB\n'))
    assert review.resources(None)['project_upper']==900000000+4194304+131072+131072+16384
    first=root.resources();expected=900000000+4194304+131072+131072+16384
    assert first['project_upper']==expected
    sizes[old[-6]]+=1000000;sizes[new[0]]+=1000
    assert root.resources()['project_upper']==expected
    sizes['unregistered-new-output']=37
    assert root.resources()['project_upper']==expected+37
    previous=sizes[root.SELF];sizes[root.SELF]=12289
    with pytest.raises(ValueError,match='COMPONENT_CAP'):root.resources()
    sizes[root.SELF]=previous
    with pytest.raises(ValueError,match='PENDING_PHASE_CAP'):root.resources(pending=131072)
    sizes[old[-6]]=4194305
    with pytest.raises(ValueError,match='PHASE_CAP'):root.resources()


def test_root_relocated_freeze_records_are_acyclic():
    root=root_module();draft={'status':'DRAFT','approval_sha256':{},'contract_sha256':'c','extra':[1,2]}
    peer={'passed':True,'draft_sha256':'d','contract_sha256':'c'}
    record,frozen=root.freeze_records(draft,'d',peer,'p','r')
    assert frozen==dict(draft,status='FROZEN',approval_sha256={root.REVIEW:hashlib.sha256(root.encoded(record)).hexdigest(),root.PEER:'p'})
    assert draft['status']=='DRAFT' and draft['approval_sha256']=={}


def test_root_relocated_freeze_records_reject_bad_peer_or_frozen_draft():
    root=root_module();draft={'status':'DRAFT','approval_sha256':{},'contract_sha256':'c'}
    for peer in ({'passed':False,'draft_sha256':'d','contract_sha256':'c'},
                 {'passed':True,'draft_sha256':'wrong','contract_sha256':'c'},
                 {'passed':True,'draft_sha256':'d','contract_sha256':'wrong'}):
        with pytest.raises(ValueError,match='PEER_DRAFT_BINDING'):root.freeze_records(draft,'d',peer,'p','r')
    with pytest.raises(ValueError,match='DRAFT_STATUS'):root.freeze_records(dict(draft,status='FROZEN'),'d',{},'p','r')


def test_current_reader_numpy_origin_is_a_distinct_explicit_provenance_gate():
    from types import SimpleNamespace
    path='/manufactured/numpy/__init__.py'
    module=SimpleNamespace(__file__=path,__spec__=SimpleNamespace(origin=path),__version__='2.4.6')
    assert review.reader_numpy_membership(module,{'numpy':{path}})['version']=='2.4.6'
    with pytest.raises(ValueError):review.reader_numpy_membership(module,{'numpy':set()})


def root_run_fakes(monkeypatch,root,*,supervisor_error=False,owned_error=False,wrong_receipt=None):
    from types import SimpleNamespace
    class FakePath:
        def __init__(self,name=''):self.name=name
        def __truediv__(self,name):return FakePath(self.name+'/'+str(name))
        def __str__(self):return '/manufactured'+self.name
        def exists(self):return False
    monkeypatch.setattr(root,'ROOT',FakePath())
    monkeypatch.setattr(root,'resources',lambda **_:None)
    monkeypatch.setattr(root,'check_final',lambda *args:None)
    monkeypatch.setattr(root.os,'umask',lambda _:None)
    monkeypatch.setattr(root.os,'sched_setaffinity',lambda *args:None)
    monkeypatch.setattr(root.resource,'setrlimit',lambda *args:None)
    usage=SimpleNamespace(ru_utime=0.,ru_stime=0.,ru_maxrss=0)
    monkeypatch.setattr(root.resource,'getrusage',lambda _:usage)
    monkeypatch.setattr(root.time,'monotonic',lambda:0.)
    monkeypatch.setattr(root,'sha',lambda path:root.SUPERVISOR_SHA if str(path).endswith(root.SUPERVISOR) else 'producer')
    plan={'contract_sha256':'contract'}
    receipt={'schema':'native_dusp6_dense_source_saved_review_v1b','protocol_sha256':'final',
        'contract_sha256':'contract','passed':True,'saved_dataset_accepted':True}
    if wrong_receipt:receipt.update(wrong_receipt)
    monkeypatch.setattr(root,'read',lambda name:plan if name==root.FINAL else receipt)
    calls=[]
    def owned():
        calls.append('owned')
        if owned_error:raise RuntimeError('manufactured traversal failure')
        return []
    def supervised(*args,**kwargs):
        if supervisor_error:raise RuntimeError('manufactured supervisor failure')
        return {'passed':True,'owned_descendants_remaining_at_exit':[]}
    monkeypatch.setattr(root.runpy,'run_path',lambda *args,**kwargs:{'owned_descendants':owned,'supervised':supervised})
    outputs=[]
    monkeypatch.setattr(root,'write',lambda name,record,cap,**kwargs:outputs.append((name,copy.deepcopy(record),cap)))
    return outputs,calls


def test_root_supervisor_exception_still_attempts_false_exit_with_unknown_descendants(monkeypatch):
    root=root_module();outputs,calls=root_run_fakes(monkeypatch,root,supervisor_error=True,owned_error=True)
    assert root.run('final')==1
    assert len(outputs)==1 and outputs[0][0]==root.EXIT and outputs[0][1]['passed'] is False
    assert outputs[0][1]['owned_descendants_remaining_at_exit'] is None
    assert 'supervisor_failure' in outputs[0][1] and calls==['owned']


@pytest.mark.parametrize('changed',({'schema':'wrong'},{'protocol_sha256':'wrong'},{'contract_sha256':'wrong'}))
def test_root_saved_receipt_must_bind_its_schema_protocol_and_contract(monkeypatch,changed):
    root=root_module();outputs,_=root_run_fakes(monkeypatch,root,wrong_receipt=changed)
    assert root.run('final')==1 and outputs[0][1]['passed'] is False
    assert 'DATASET_NOT_ACCEPTED' in outputs[0][1]['final_check_failure']


def test_root_terminal_publication_after_audits_cannot_report_passed_at_wall330(monkeypatch):
    from types import SimpleNamespace
    root=root_module()
    class FakePath:
        def __truediv__(self,_):return self
        def exists(self):return False
    class MemoryHandle:
        def __init__(self):self.payload=b''
        def __enter__(self):return self
        def __exit__(self,*_):pass
        def write(self,payload):self.payload=payload;return len(payload)
        def flush(self):pass
        def fileno(self):return 123
    handle=MemoryHandle();monkeypatch.setattr(root,'ROOT',FakePath())
    monkeypatch.setattr(root,'resources',lambda **_:None)
    monkeypatch.setattr(root.os,'open',lambda *args:123)
    monkeypatch.setattr(root.os,'fdopen',lambda *args:handle)
    monkeypatch.setattr(root.os,'fsync',lambda *_:None)
    monkeypatch.setattr(root.time,'monotonic',lambda:330.)
    monkeypatch.setattr(root.resource,'getrusage',lambda _:SimpleNamespace(ru_utime=0.,ru_stime=0.,ru_maxrss=0))
    record={'passed':True,'peak_observed':{'cpu_seconds':0.,'rss_bytes':0}}
    root.write(root.EXIT,record,5120,started=0.)
    written=__import__('json').loads(handle.payload)
    assert written['passed'] is False and written['terminal_limit_failure'] is True and written['elapsed_seconds']==330.


def test_wrapper_early_auth_failure_publishes_false_without_opening_any_data_scope(monkeypatch):
    import resource
    module=review
    monkeypatch.setattr(resource,'setrlimit',lambda *args:None)
    monkeypatch.setattr(module,'identity',lambda name:{'bytes':1,'sha256':'a'*64})
    def fail_read(_):raise ValueError('manufactured public authentication failure')
    monkeypatch.setattr(module,'read',fail_read)
    def forbidden():raise AssertionError('data helper opened before public gate')
    monkeypatch.setattr(module,'load_helper',forbidden)
    monkeypatch.setattr(module,'resources',lambda *args,**kwargs:{})
    class MemoryHandle:
        def __init__(self):self.body=b''
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def write(self,body):self.body=body;return len(body)
        def flush(self):pass
        def fileno(self):return 123
    handle=MemoryHandle()
    monkeypatch.setattr(module.os,'open',lambda *args:123)
    monkeypatch.setattr(module.os,'fdopen',lambda *args:handle)
    monkeypatch.setattr(module.os,'fsync',lambda *args:None)
    assert module.main('f'*64) is False
    record=__import__('json').loads(handle.body)
    assert record['passed'] is record['saved_dataset_accepted'] is record['preservation_passed'] is False
    assert record['failure']['message']=='manufactured public authentication failure'
    assert all(value is False for value in record['preservation_checks'].values())
