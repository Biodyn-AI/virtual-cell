"""Manufactured initializer-reference proofs; no actual model or retained data."""
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import runpy
import struct

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
path=ROOT/'code_history/review_native_dusp6_dense_source_saved_v1d.py'
spec=importlib.util.spec_from_file_location('native_saved_v1d',path)
review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)


def bits(value):return struct.pack('>d',float(value))


def factory():
    path=ROOT/'tests/test_native_dusp6_dense_source_saved_v1.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='0aee3ca707f125060c497df4a75fcf2c7b9cac17d3ebe0c1d3b0b5931ae16e94'
    return runpy.run_path(str(path),run_name='held_manufactured_factory')['manufactured_complete_evidence']()


def fixture(challenging=True):
    streams,arrays,metadata,old,bindings=factory()
    species=bindings['species'];native=species[:1196]
    compartments=['Nucleus' if name.startswith(('ag_','ig_','m_')) else 'Cytoplasm' for name in native]
    volumes={'Nucleus':.7,'Cytoplasm':.1} if challenging else {'Nucleus':2.,'Cytoplasm':2.}
    source={'species':native,'compartments':compartments,'volumes':volumes}
    for case in review.CASES:
        declared=bindings['cases'][case]['constructor_C0'].copy()
        if challenging:declared[0:2]=[1.5,.5];declared[284]=1.5
        bindings['cases'][case]['constructor_C0']=declared
        local=[volumes[compartments[index]] if index<1196 else volumes['Cytoplasm'] for index in range(1204)]
        actual=np.array([float(float(c)*float(v))/float(v) for c,v in zip(declared,local)],dtype='<f8')
        scales=[]
        for index,name in enumerate(species):
            if name.startswith('m_'):scale=volumes['Cytoplasm']*1e-9
            elif name.startswith(('ag_','ig_')):
                left=species.index('ag_'+name[3:]);right=species.index('ig_'+name[3:])
                total=float(actual[left]+actual[right]);scale=1/total if total>0 else 1.
            else:scale=local[index]*1e-9
            scales.append(scale)
        arrays[case+'_constructor_C0']=actual
        arrays[case+'_coordinate_scales']=np.array(scales,dtype='<f8')
    return streams,arrays,metadata,old,bindings,source


def test_scalar_kernel_is_multiply_then_divide_without_reciprocal_or_extent_factor():
    assert review.initializer_reference(1.5,.7).hex()=='0x1.7ffffffffffffp+0'
    concentration=float.fromhex('0x1.7ffffffffffffp+1');volume=.1
    direct=review.initializer_reference(concentration,volume)
    reciprocal=(concentration*volume)*(1/volume)
    assert bits(direct)!=bits(reciprocal)
    assert bits(review.initializer_reference(-0.,.3))==bits(-0.)
    assert bits(review.initializer_reference(0.,.3))==bits(0.)
    assert bits(review.initializer_reference(1.5,.7))!=bits(review.initializer_reference(1.5,.7*1e-9))
    for c,v in ((True,.3),(1.,False),(math.inf,.3),(1.,math.nan),(1.,0.),(1.,-.3)):
        with pytest.raises(ValueError):review.initializer_reference(c,v)


def test_initializer_local_volume_and_quantity_rna_reference_are_distinct():
    names=['ag_G','ig_G','m_X','P','counter']
    compartments=['Nucleus','Nucleus','Nucleus','Cytoplasm','Cytoplasm']
    volumes={'Nucleus':.7,'Cytoplasm':.1}
    declared=[1.5,.5,1.5,1.5,0.]
    actual=[review.initializer_reference(c,volumes[compartment]) for c,compartment in zip(declared,compartments)]
    scales=review.quantity_scale_reference(names,compartments,volumes,actual)
    assert bits(actual[2])!=bits(review.initializer_reference(declared[2],volumes['Cytoplasm']))
    assert bits(scales[2])==bits(.1*1e-9) and bits(scales[2])!=bits(.7*1e-9)
    assert bits(scales[0])==bits(1/float(actual[0]+actual[1]))
    assert bits(scales[0])!=bits(1/float(declared[0]+declared[1]))
    assert bits(scales[3])==bits(.1*1e-9) and bits(scales[4])==bits(.1*1e-9)


def test_all4_times1204_constructor_and_scales_proved_with_only_local_binding_copies():
    _,arrays,_,_,bindings,source=fixture()
    before=review.bindings_digest(bindings);untouched=copy.deepcopy(bindings)
    adapted,proof=review.adapt_bindings(source,bindings,arrays)
    assert proof['constructor_coordinates_verified']==proof['scale_coordinates_verified']==4816
    assert proof['constructor_reference_verified'] is proof['coordinate_scale_reference_verified'] is proof['bindings_copy_scope_verified'] is True
    assert review.bindings_digest(bindings)==before and adapted is not bindings
    assert review.bindings_digest(untouched)==before
    assert adapted['cases'] is not bindings['cases']
    for case in review.CASES:
        assert adapted['cases'][case]['constructor_C0'].tobytes()==arrays[case+'_constructor_C0'].tobytes()
        assert adapted['cases'][case]['coordinate_scales'].tobytes()==arrays[case+'_coordinate_scales'].tobytes()
        assert adapted['cases'][case]['qconstants']==bindings['cases'][case]['qconstants']
    for suffix in ('constructor_C0','coordinate_scales'):
        broken={key:value.copy() for key,value in arrays.items()}
        key=review.CASES[-1]+'_'+suffix;broken[key][-1]=math.nextafter(float(broken[key][-1]),math.inf)
        with pytest.raises(ValueError):review.adapt_bindings(source,bindings,broken)
        assert review.bindings_digest(bindings)==before
    missing=dict(bindings);missing['cases']=dict(bindings['cases']);missing['cases'].pop(review.CASES[-1])
    with pytest.raises(ValueError):review.adapt_bindings(source,missing,arrays)


def test_full4case_strict_old_replay_accepts_reference_bindings_without_data_edits():
    streams,arrays,metadata,old,bindings,source=fixture(challenging=False)
    api=review.load_prior();helper=api['replay']
    for case in review.CASES:
        arrays[case+'_solver_Q0']=arrays[case+'_constructor_C0']*arrays[case+'_coordinate_scales']
        arrays[case+'_entry_C0']=arrays[case+'_solver_Q0']/arrays[case+'_coordinate_scales']
    before=review.bindings_digest(bindings)
    adapted,proof=review.adapt_bindings(source,bindings,arrays)
    result=helper['replay_complete'](streams,arrays,metadata,old,adapted,helper['load_oracle'](),source_passed=False)
    assert result['replay_complete'] and result['numerical_criteria_passed'] and result['passed'] is False
    assert review.bindings_digest(bindings)==before and proof['bindings_copy_scope_verified']


def test_new_verdict_requires_all_three_reference_flags_and_preserves_all_prior_failures():
    api=review.load_prior()
    record={'original_source_stage_passed':False,'original_checker_passed':False,'qualified_failure':True,
        'preservation_passed':True,'replay_complete':True,'numerical_criteria_passed':True,'accepted_steps':2139,'failure':None,
        'source_context_verified':True,'completed_source_claims_verified':True,
        'recorded_initial_origins_current_RECORD_verified':True,'current_reader_numpy_RECORD_verified':True,
        'all_eight_operation_trees_verified':True,'metadata_copy_scope_verified':True,'prior_V1b_failure_preserved':True,
        'prior_V1c_failure_preserved':True,'constructor_reference_verified':True,'coordinate_scale_reference_verified':True,
        'bindings_copy_scope_verified':True}
    result=review.admission_verdict(record,api)
    assert result['passed'] is result['saved_dataset_accepted'] is True
    assert result['prior_V1c_saved_dataset_accepted'] is result['original_source_stage_passed'] is False
    for key in ('constructor_reference_verified','coordinate_scale_reference_verified','bindings_copy_scope_verified'):
        assert not review.admission_verdict({**record,key:False},api)['passed']


def test_contract_is_small_pure_and_has_only_new13_resource_paths():
    value=review.contract()
    assert len(review.INPUTS)==len(set(review.INPUTS))==9
    assert len(review.PHASE_FILES)==len(set(review.PHASE_FILES))==13
    assert len(review.encoded(value))<=2500
    assert value['initializer_reference']=='binary64_multiply_then_divide_LOCAL_SBML_volume'
    assert value['initializer_native_extent_factor_applied'] is False


def test_only_exact_preserved_constructor_failure_can_be_readmitted():
    false=('passed','saved_dataset_accepted','replay_complete','numerical_criteria_passed',
        'completed_source_claims_verified','original_source_stage_passed','original_checker_passed',
        'prior_V1b_saved_dataset_accepted','historical_end_origin_check_performed',
        'source_internal_resources_after_present','source_protocol_success_claimed')
    true=('qualified_failure','source_context_verified','preservation_passed',
        'recorded_initial_origins_current_RECORD_verified','current_reader_numpy_RECORD_verified',
        'all_eight_operation_trees_verified','metadata_copy_scope_verified','prior_V1b_failure_preserved',
        'raw_mode_owner_links_verified_before_after')
    record={**{key:False for key in false},**{key:True for key in true},
        'schema':'native_dusp6_dense_source_saved_review_v1c','protocol_sha256':review.PRIOR_FINAL_SHA,
        'producer_sha256':review.PRIOR_HELPER_SHA,'accepted_steps':0,
        'failure':{'type':'ValueError','message':'SOURCE_CONSTRUCTOR_OR_SCALE',
            'message_sha256':'ba037f524f397625fd9057f507e8997eab81c9e29b63f31734e22feb646a6e14'},
        'preservation_checks':{key:True for key in ('public','raw','old_cache','libraries','original_monitor','resources')}}
    assert review.qualify_prior_failure(record)
    for key in false:
        with pytest.raises(ValueError):review.qualify_prior_failure({**record,key:True})
    for key in true:
        with pytest.raises(ValueError):review.qualify_prior_failure({**record,key:False})
    with pytest.raises(ValueError):review.qualify_prior_failure({**record,'failure':{**record['failure'],'message':'different'}})


def test_outer_auth_rejects_extra_approval_before_unregistered_reads(monkeypatch):
    opened=[]
    def identity(name):opened.append(name);return {'bytes':1,'sha256':'f'*64}
    monkeypatch.setattr(review,'identity',identity)
    plan={'schema':review.PLAN_SCHEMA,'phase':review.PHASE,'status':'FROZEN',
        'input_sha256':{name:'a'*64 for name in review.INPUTS},
        'approval_sha256':{review.ROOT_REVIEW:'b'*64,review.PEER:'c'*64,'../private':'d'*64}}
    with pytest.raises(ValueError,match='EARLY_PUBLIC_SCOPE'):review.authenticate(plan,'f'*64,{})
    assert opened==[review.FINAL]


def test_root_freeze_is_acyclic_and_contract_bound():
    root=root_module();contract=review.contract();checksum=review.sha(review.encoded(contract))
    draft={'schema':review.PLAN_SCHEMA,'phase':review.PHASE,'status':'DRAFT','contract':contract,
        'contract_sha256':checksum,'input_sha256':{name:'a'*64 for name in review.INPUTS},'approval_sha256':{}}
    peer={'passed':True,'draft_sha256':'d'*64,'contract_sha256':checksum}
    signed,final=root.freeze_records(draft,'d'*64,peer,'b'*64,'a'*64)
    assert final['approval_sha256']=={review.ROOT_REVIEW:review.sha(root.encoded(signed)),review.PEER:'b'*64}
    assert review.check_graph(final,draft,signed,peer,'d'*64)
    for broken in ({**peer,'passed':False},{**peer,'contract_sha256':'0'*64}):
        with pytest.raises(ValueError):root.freeze_records(draft,'d'*64,broken,'b'*64,'a'*64)
    with pytest.raises(ValueError):root.freeze_records(final,'d'*64,peer,'b'*64,'a'*64)


def test_json_kind_and_held_helper_kind_are_authorized_before_body(monkeypatch):
    from types import SimpleNamespace
    import stat
    opened=[];mode=stat.S_IFIFO|0o600;links=1;size=32;symlink=False
    class FakePath:
        def resolve(self):return Path('/different-target') if symlink else self
        def is_symlink(self):return symlink
        def lstat(self):return SimpleNamespace(st_mode=mode,st_nlink=links,st_size=size)
        def read_bytes(self):opened.append('body');raise AssertionError('body before kind gate')
        def open(self,*args):opened.append('open');raise AssertionError('open before kind gate')
    class FakeRoot:
        def __truediv__(self,_):return FakePath()
    root=root_module()
    monkeypatch.setattr(review,'ROOT',FakeRoot());monkeypatch.setattr(root,'ROOT',FakeRoot())
    for kind in ('fifo','symlink','hardlink','oversize'):
        mode=stat.S_IFIFO|0o600 if kind=='fifo' else stat.S_IFREG|0o600
        symlink=kind=='symlink';links=2 if kind=='hardlink' else 1;size=1048577 if kind=='oversize' else 32
        for reader in (review.read,root.read):
            with pytest.raises(ValueError):reader(review.FINAL)
    mode=stat.S_IFIFO|0o600;symlink=False;links=1;size=32
    with pytest.raises(ValueError):review.load_prior(with_replay=False)
    assert opened==[]


def root_module():
    path=ROOT/review.ROOT_PRODUCER
    spec=importlib.util.spec_from_file_location('manufactured_V1d_root',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_only_new13_are_credited_closed_parents_and_all_other_future_remain_charged(monkeypatch):
    from types import SimpleNamespace
    import stat
    root=root_module();names=list(review.PHASE_FILES)
    closed='runs/native_dusp6_dense_source_v1/checkpoints.npz'
    sizes={name:17 for name in names};sizes[closed]=1000000;sizes['ordinary-parent.data']=900000000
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
    policy={review.PHASE+'_scope':{'phase_files':names,'maximum_complete_bytes':131072},
        'open_phases':{review.PHASE:{'remaining_bytes':131072},'met':{'remaining_bytes':1048576},
            'primary':{'remaining_bytes':131072},'metadata':{'remaining_bytes':131072},'docs':{'remaining_bytes':16384}},
        'reserved_future_output_bytes':0,'new_private_caches':{},
        'maximum_project_path_visible_bytes':1090519040,'minimum_filesystem_free_bytes':1073741824}
    monkeypatch.setattr(root,'ROOT',FakeRoot());monkeypatch.setattr(root,'read',lambda _:policy)
    monkeypatch.setattr(root,'sha',lambda _:root.POLICY_SHA)
    monkeypatch.setattr(root.shutil,'disk_usage',lambda _:SimpleNamespace(free=10**10))
    proc=lambda _:SimpleNamespace(read_text=lambda:'MemAvailable: 9000000 kB\n')
    monkeypatch.setattr(root,'Path',proc)
    monkeypatch.setattr(review,'ROOT',FakeRoot());monkeypatch.setattr(review,'read',lambda _:policy)
    monkeypatch.setattr(review,'identity',lambda _:{'sha256':review.POLICY_SHA});monkeypatch.setattr(review,'Path',proc)
    expected=901000000+131072+1048576+131072+131072+16384
    assert root.resources()['project_upper']==review.resources()['project_upper']==expected
    sizes[names[0]]+=1000
    assert root.resources()['project_upper']==review.resources()['project_upper']==expected
    sizes[closed]+=1000000;sizes['unregistered-output']=37
    assert root.resources()['project_upper']==review.resources()['project_upper']==expected+1000037
    for check in (root.resources,review.resources):
        with pytest.raises(ValueError):check(pending=131072)
    sizes[review.ROOT_PRODUCER]=16385
    for check in (root.resources,review.resources):
        with pytest.raises(ValueError):check()


def test_new_freeze_graph_cannot_change_contract_and_unavailable_scopes_stay_closed(monkeypatch):
    draft={'schema':review.PLAN_SCHEMA,'phase':review.PHASE,'status':'DRAFT','contract':review.contract(),
        'contract_sha256':review.sha(review.encoded(review.contract())),
        'input_sha256':{name:'a'*64 for name in review.INPUTS},'approval_sha256':{}}
    plan={**draft,'status':'FROZEN','approval_sha256':{review.ROOT_REVIEW:'b'*64,review.PEER:'c'*64}}
    peer={'passed':True,'draft_sha256':'d'*64,'contract_sha256':draft['contract_sha256']}
    root={**peer,'peer_sha256':'c'*64,'producer_sha256':'a'*64}
    assert review.check_graph(plan,draft,root,peer,'d'*64)
    with pytest.raises(ValueError):review.check_graph({**plan,'extra':'scope'},draft,root,peer,'d'*64)
    opened=[]
    def forbidden():opened.append(True);return {}
    flags,errors=review.postchecks({'raw':lambda:review.unchanged(None,forbidden),'libraries':lambda:review.unchanged(None,forbidden)})
    assert flags=={'raw':False,'libraries':False} and not opened and len(errors)==2


def test_new_root_rejects_old_receipt_and_requires_reference_flags(monkeypatch):
    oldtest=ROOT/'tests/test_native_dusp6_dense_source_saved_v1b.py'
    assert hashlib.sha256(oldtest.read_bytes()).hexdigest()=='d7396322839779fa655250d41c16bf2a0c76e5316aefae58120ec423f3ec326d'
    fake=runpy.run_path(str(oldtest),run_name='held_manufactured_root_fixture')['root_run_fakes']
    root=root_module();outputs,_=fake(monkeypatch,root)
    assert root.run('final')==1 and outputs[0][1]['passed'] is False
    assert 'DATASET_NOT_ACCEPTED' in outputs[0][1]['final_check_failure']


def test_root_supervisor_failure_still_attempts_unknown_false_exit(monkeypatch):
    oldtest=ROOT/'tests/test_native_dusp6_dense_source_saved_v1b.py'
    assert hashlib.sha256(oldtest.read_bytes()).hexdigest()=='d7396322839779fa655250d41c16bf2a0c76e5316aefae58120ec423f3ec326d'
    fake=runpy.run_path(str(oldtest),run_name='held_manufactured_failure_fixture')['root_run_fakes']
    root=root_module();outputs,calls=fake(monkeypatch,root,supervisor_error=True,owned_error=True)
    assert root.run('final')==1 and outputs[0][1]['passed'] is False
    assert outputs[0][1]['owned_descendants_remaining_at_exit'] is None and calls==['owned']


def test_early_auth_failure_keeps_data_scopes_closed_and_publishes_only_false(monkeypatch):
    import resource
    monkeypatch.setattr(resource,'setrlimit',lambda *args:None)
    monkeypatch.setattr(review,'identity',lambda name:{'bytes':1,'sha256':'a'*64})
    def failed(_):raise ValueError('manufactured public failure')
    monkeypatch.setattr(review,'read',failed)
    def forbidden(*args,**kwargs):raise AssertionError('prior data helper opened')
    monkeypatch.setattr(review,'load_prior',forbidden)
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
    assert review.main('f'*64) is False
    record=json.loads(handle.body)
    assert record['passed'] is record['saved_dataset_accepted'] is False
    assert record['raw_mode_owner_links_verified_before_after'] is False and 'raw_artifacts' not in record
    assert all(value is False for value in record['preservation_checks'].values())
    oversized=review.bounded_result({**record,'extra':'x'*20000})
    assert len(oversized)<=8192 and json.loads(oversized)['pre_publication_failure']==record['failure']
