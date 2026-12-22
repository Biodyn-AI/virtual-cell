"""Manufactured operation-tree admission tests; no actual source/retained data."""
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import runpy
import struct

import pytest

ROOT=Path(__file__).resolve().parents[1]
path=ROOT/'code_history/review_native_dusp6_dense_source_saved_v1c.py'
spec=importlib.util.spec_from_file_location('native_saved_v1c',path)
review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)


def compact(value):return json.dumps(value,sort_keys=True,separators=(',',':')).encode()


def value(tree,bindings):
    if tree[0]=='name':return bindings[tree[1]]
    if tree[0]=='number':return tree[1]
    children=[value(child,bindings) for child in tree[1:]];answer=children[0]
    for child in children[1:]:
        if tree[0]=='*':answer*=child
        elif tree[0]=='+':answer+=child
        else:raise ValueError('toy only uses addition/multiplication')
    return answer


def toy_trees():
    primary=[['*',['name','a'],['name','b'],['name','c']] for _ in range(8)]
    recorded=[['*',['*',['name','a'],['name','b']],['name','c']] for _ in range(8)]
    hashes={'recorded':hashlib.sha256(compact(recorded)).hexdigest(),
        'primary':hashlib.sha256(compact(primary)).hexdigest(),
        'canonical':hashlib.sha256(compact(recorded)).hexdigest()}
    return recorded,primary,hashes


def test_compact_contract_paths_and_original_failed_history_remain_explicit():
    contract=review.contract()
    assert len(review.INPUTS)==len(set(review.INPUTS))==10
    assert len(review.PHASE_FILES)==len(set(review.PHASE_FILES))==13
    assert contract['prior_V1b_saved_dataset_accepted'] is False
    assert contract['original_source_stage_passed'] is contract['historical_end_origin_check_performed'] is False
    assert contract['metadata_copy_changed_fields']==['literal_expressions']
    assert len(review.encoded(contract))<=2500 and review.encoded(contract).endswith(b'\n')
    assert not review.compact_json(contract).endswith(b'\n')


def test_left_fold_is_exact_but_right_nesting_and_operand_order_are_not_associative():
    recorded,primary,_=toy_trees()
    assert review.rounding_tree(recorded[0])==review.rounding_tree(primary[0])
    right=['*',['name','a'],['*',['name','b'],['name','c']]]
    bindings={'a':.1,'b':.2,'c':.3}
    assert struct.pack('>d',value(primary[0],bindings))==struct.pack('>d',value(recorded[0],bindings))
    assert struct.pack('>d',value(right,bindings))!=struct.pack('>d',value(primary[0],bindings))
    assert review.rounding_tree(right)!=review.rounding_tree(primary[0])
    assert review.rounding_tree(['*',['name','b'],['name','a']])!=review.rounding_tree(['*',['name','a'],['name','b']])
    division=['/',['name','E'],['+',['name','K'],['name','E']]]
    assert review.rounding_tree(division)==['/',['name','E'],['+',['name','K'],['name','E']]]
    assert review.rounding_tree(['-',['number',0.]])==['-',['number_bits','0000000000000000']]
    assert review.rounding_tree(['number',-0.])==['number_bits','8000000000000000']
    assert review.rounding_tree(['number',-0.])!=review.rounding_tree(['number',0.])
    power=['^',['name','a'],['number',2.]]
    assert review.rounding_tree(power)==['^',['name','a'],['number_bits','4000000000000000']]


def test_ast_grammar_type_arity_depth_and_total_nodes_are_bounded():
    for bad in (['number',True],['number',math.inf],['number',1],['name',''],['name','x','extra'],
                ['sin',['number',1.]],['/',['number',1.]],['-',['number',1.],['number',2.],['number',3.]],
                ['*',['number',1.]]):
        with pytest.raises(ValueError):review.rounding_tree(bad)
    deep=['name','a']
    for _ in range(66):deep=['-',deep]
    with pytest.raises(ValueError):review.rounding_tree(deep)
    with pytest.raises(ValueError):review.rounding_tree(['+']+[['number',0.]]*4097)


def test_all8_hash_pins_precede_proof_and_only_a_local_metadata_field_changes():
    recorded,primary,hashes=toy_trees()
    proof=review.prove_ast_pairs(recorded,primary,expected=hashes)
    assert proof['all_eight_operation_trees_equal'] is True and proof['pairs']==8
    original={'literal_expressions':recorded,'source_stage_passed':True,'cases':{'source':False}}
    snapshot=copy.deepcopy(original);primary_snapshot=copy.deepcopy(primary)
    adapted=review.adapt_metadata(original,primary,proof)
    assert adapted is not original and adapted['literal_expressions']==primary
    assert original==snapshot and primary==primary_snapshot
    assert {key for key in original if compact(original[key])!=compact(adapted[key])}=={'literal_expressions'}
    with pytest.raises(ValueError):review.prove_ast_pairs(recorded[:-1],primary,expected=hashes)
    with pytest.raises(ValueError):review.prove_ast_pairs(recorded,primary,expected={**hashes,'recorded':'f'*64})
    wrong=copy.deepcopy(primary);wrong[7]=['*',['name','a'],['*',['name','b'],['name','c']]]
    with pytest.raises(ValueError):review.prove_ast_pairs(recorded,wrong,expected={**hashes,'primary':hashlib.sha256(compact(wrong)).hexdigest()})


def test_full_manufactured4case_replay_requires_ast_adapter_without_mutating_source_objects():
    api=review.load_prior();helper=api['replay']
    oldtest=ROOT/'tests/test_native_dusp6_dense_source_saved_v1.py'
    assert hashlib.sha256(oldtest.read_bytes()).hexdigest()=='0aee3ca707f125060c497df4a75fcf2c7b9cac17d3ebe0c1d3b0b5931ae16e94'
    factory=runpy.run_path(str(oldtest),run_name='manufactured_data_factory')['manufactured_complete_evidence']
    streams,arrays,metadata,old,bindings=factory()
    primary=[['*',['number',0.],['name','m_DUSP6'],['name','EIF4E'],['name','V']] for _ in range(8)]
    recorded=[['*',['*',['*',['number',0.],['name','m_DUSP6']],['name','EIF4E']],['name','V']] for _ in range(8)]
    metadata['literal_expressions']=recorded;bindings['literal_expressions']=primary
    metadata['literal_constants']=bindings['literal_constants']={'V':2.}
    before=compact(metadata)
    with pytest.raises(ValueError,match='SOURCE_SHARED_BINDING:literal_expressions'):
        helper['replay_complete'](streams,arrays,metadata,old,bindings,helper['load_oracle'](),source_passed=False)
    canonical=[['*',['*',['*',['number_bits','0000000000000000'],['name','m_DUSP6']],['name','EIF4E']],['name','V']] for _ in range(8)]
    expected={'recorded':hashlib.sha256(compact(recorded)).hexdigest(),'primary':hashlib.sha256(compact(primary)).hexdigest(),
        'canonical':hashlib.sha256(compact(canonical)).hexdigest()}
    proof=review.prove_ast_pairs(recorded,primary,expected=expected)
    adapted=review.adapt_metadata(metadata,primary,proof)
    replay=helper['replay_complete'](streams,arrays,adapted,old,bindings,helper['load_oracle'](),source_passed=False)
    assert replay['replay_complete'] and replay['numerical_criteria_passed'] and replay['passed'] is False
    assert compact(metadata)==before and metadata['literal_expressions']==recorded


def test_new_admission_requires_ast_proof_and_keeps_every_prior_result_false():
    valid={'original_source_stage_passed':False,'original_checker_passed':False,'qualified_failure':True,
        'preservation_passed':True,'replay_complete':True,'numerical_criteria_passed':True,'accepted_steps':2139,
        'failure':None,'source_context_verified':True,'completed_source_claims_verified':True,
        'recorded_initial_origins_current_RECORD_verified':True,'current_reader_numpy_RECORD_verified':True,
        'all_eight_operation_trees_verified':True,'metadata_copy_scope_verified':True,'prior_V1b_failure_preserved':True}
    prior=review.load_prior()['prior']
    result=review.admission_verdict(valid,prior)
    assert result['passed'] is result['saved_dataset_accepted'] is True
    assert result['original_source_stage_passed'] is result['prior_V1b_saved_dataset_accepted'] is False
    for key in ('all_eight_operation_trees_verified','metadata_copy_scope_verified','prior_V1b_failure_preserved'):
        assert not review.admission_verdict({**valid,key:False},prior)['passed']


def root_module():
    path=ROOT/review.ROOT_PRODUCER
    spec=importlib.util.spec_from_file_location('manufactured_V1c_root',path)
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


def test_root_current_phase_rejects_a_valid_but_old_V1b_receipt(monkeypatch):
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
