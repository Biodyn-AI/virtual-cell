"""Manufactured-only saved publication gates; no retained workbook is opened."""
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def worker():
    specification=importlib.util.spec_from_file_location('saved_books',ROOT/'scripts/publish_bouhaddou2018_master_workbooks_saved_v1b.py')
    module=importlib.util.module_from_spec(specification);specification.loader.exec_module(module)
    return module


def history(worker):
    final={'input_sha256':{},'approval_sha256':{},'metadata_contract_sha256':worker.OLD_METADATA_SHA}
    source={'schema':worker.OLD_PHASE+'_result','passed':False,'failure':{'code':'RESULT_CAP','type':'ValueError'},
        'pre_publication_failure':{'code':'INDEPENDENT_COMPLETE_XML_AUDIT'},'projection':None,
        'candidate_bytes':885416,'candidate_sha256':worker.OLD_CANDIDATE_SHA,
        'protocol_sha256':worker.OLD_FINAL_SHA,'metadata_contract_sha256':worker.OLD_METADATA_SHA,
        'input_sha256':{},'approval_sha256':{},'postcheck_failures':{},
        'preservation_checks':dict.fromkeys(('public','raw','resources','whole_wall'),True),
        'raw_artifacts':worker.expected_raw(),
        'capture':{'status':200,'eof':True,'failure':None,'received_bytes':2605104,'raw_sha256':worker.ARCHIVE_SHA}}
    book_rows={name:{'bytes':row['bytes'],'sha256':row['sha256'],'selected_sheets':3 if name.startswith('master') else 6,
        'stored_cells':2788 if name.startswith('master') else 2295} for name,row in worker.BOOK_DESCRIPTORS.items()}
    outer={'passed':True,'directory_entries':79,'decoded_members':2,'whole_bytes':2605104,'whole_sha256':worker.ARCHIVE_SHA,
        'ordered_directory_sha256':worker.OUTER_DIRECTORY_SHA,
        'selected':{worker.ARCHIVE_BASE+name:{'bytes':row['bytes'],'sha256':row['sha256'],'CRC32':worker.OUTER_CRC[name]}
            for name,row in worker.BOOK_DESCRIPTORS.items()}}
    audit={'schema':worker.OLD_PHASE+'_xml_audit','passed':False,'failure':'PROJECTION_CAP','whole_projection_compared':True,
        'projection_bytes':worker.KNOWN_BYTES,'projection_sha256':worker.KNOWN_SHA,'books':book_rows,
        'formula_evaluations':0,'upstream_model_executions':0}
    saved={'schema':worker.OLD_PHASE+'_independent','passed':False,'protocol_sha256':worker.OLD_FINAL_SHA,
        'auditor_sha256':worker.OLD_AUDITOR_SHA,'outer_auditor_sha256':worker.OLD_OUTER_AUDITOR_SHA,
        'failure':{'code':'XML_AUDIT_FALSE'},'audit':audit,'outer_audit':outer}
    monitor={'passed':False,'protocol_sha256':worker.OLD_FINAL_SHA,
        'source_result_sha256':worker.OLD_RESULT_SHA,'independent_audit_sha256':worker.OLD_SAVED_SHA,
        'source_stage_passed':False,'independent_audit_passed':False,'owned_descendants_remaining_at_exit':[],
        'preservation_checks':dict(public=True,literal_books=True,owned_tree=True,resources=True,source_and_audits=False),
        'final_check_failures':{'source_and_audits':{'type':'ValueError'}}}
    closure={'schema':'bouhaddou2018_master_workbooks_preservation_v1','phase':worker.OLD_PHASE,
        'preservation_passed':True,'source_stage_passed':False,'independent_audit_passed':False,
        'external_monitor_passed':False,'complete_projection_compared':True,'complete_projection_published':False,
        'protocol_sha256':worker.OLD_FINAL_SHA,'source_sha256':worker.OLD_RESULT_SHA,
        'independent_sha256':worker.OLD_SAVED_SHA,'monitor_sha256':worker.OLD_EXIT_SHA,
        'projection_bytes':worker.KNOWN_BYTES,'projection_sha256':worker.KNOWN_SHA,
        'source_failure':source['failure'],'independent_failure':'PROJECTION_CAP',
        'book_artifacts':copy.deepcopy(worker.BOOK_DESCRIPTORS),'future_writes':0,'entries':[]}
    return final,source,saved,monitor,closure


def test_exact_cap_history_is_qualified_without_promoting_old_false_flags(worker):
    records=history(worker);original=copy.deepcopy(records)
    receipt=worker.qualify_history(*records)
    assert receipt['qualified'] is True
    assert receipt['original_source_stage_passed'] is receipt['original_independent_audit_passed'] is False
    assert receipt['original_external_monitor_passed'] is False and receipt['fresh_outer_archive_audit_performed'] is False
    assert records==original


@pytest.mark.parametrize('case',('source_true','different_failure','incomplete_equality','wrong_projection','unpreserved','outer_mismatch','monitor_true','monitor_resource_failure'))
def test_any_other_historical_failure_or_identity_is_rejected(worker,case):
    records=history(worker);_,source,saved,monitor,closure=records
    if case=='source_true':source['passed']=True
    elif case=='different_failure':source['pre_publication_failure']['code']='OTHER'
    elif case=='incomplete_equality':saved['audit']['whole_projection_compared']=False
    elif case=='wrong_projection':saved['audit']['projection_sha256']='0'*64
    elif case=='unpreserved':source['preservation_checks']['raw']=False
    elif case=='outer_mismatch':saved['outer_audit']['selected'][worker.ARCHIVE_BASE+'Names.xlsx']['sha256']='0'*64
    elif case=='monitor_true':monitor['passed']=True
    else:monitor['preservation_checks']['resources']=False
    with pytest.raises(ValueError):worker.qualify_history(*records)


def test_streaming_identity_is_complete_lossless_and_retains_no_large_body(worker,monkeypatch):
    projection={'literal':[' µ ','1e-3','',None],'large':'x'*1200000}
    expected=worker.encoded(projection);original=worker.encoded
    monkeypatch.setattr(worker,'encoded',lambda value:(_ for _ in ()).throw(AssertionError('whole projection allocation')) if value is projection else original(value))
    receipt=worker.prove_projection(projection,len(expected),worker.sha(expected))
    assert receipt['bytes']==len(expected) and receipt['sha256']==worker.sha(expected)
    with pytest.raises(ValueError):worker.prove_projection(projection,len(expected)-1,worker.sha(expected))


def test_whole_publication_overflow_keeps_prior_failure_and_full_candidate_hash(worker):
    report={'passed':False,'failure':{'code':'EARLIER'},'projection':{'literal':'x'*1100000}}
    expected=worker.encoded(report);published=worker.strict_json(worker.bounded_result(report))
    assert published['passed'] is published['saved_publication_accepted'] is False and published['projection'] is None
    assert published['pre_publication_failure']==report['failure'] and published['candidate_bytes']==len(expected)
    assert published['candidate_sha256']==worker.sha(expected)


def fake_main(worker,monkeypatch,case):
    memory={};calls=[];projection={'schema':'manufactured','literal':['DUSP6','1e-3','']}
    expected=worker.streamed_json(projection)
    monkeypatch.setattr(worker,'KNOWN_BYTES',expected['bytes']);monkeypatch.setattr(worker,'KNOWN_SHA',expected['sha256'])
    contract=worker.contracts();plan={'schema':worker.PHASE+'_plan','phase':worker.PHASE,'status':'FROZEN','contract':contract,
        'metadata_contract_sha256':worker.sha(worker.encoded(contract)),
        'input_sha256':{name:worker.FIXED_PINS.get(name,'a'*64) for name in worker.INPUTS},
        'approval_sha256':{worker.ROOT_REVIEW:'b'*64,worker.PEER_REVIEW:'c'*64}}
    monkeypatch.setattr(worker,'read',lambda name:plan)
    monkeypatch.setattr(worker,'verify_approvals',lambda *args:True)
    def authenticate(*args,**kwargs):
        if case=='early_auth':raise ValueError('PUBLIC_GATE_FAILED')
        return {'qualified':True,'public_pins':{},'original_source_stage_passed':False,
            'original_independent_audit_passed':False,'original_external_monitor_passed':False}
    monkeypatch.setattr(worker,'authenticate',authenticate)
    monkeypatch.setattr(worker,'resources',lambda *args,**kwargs:{})
    monkeypatch.setattr(worker,'exists',lambda name:name in memory)
    def snapshot():calls.append('books');return worker.expected_raw()
    monkeypatch.setattr(worker,'book_snapshot',snapshot)
    monkeypatch.setattr(worker,'load_books',lambda expected:dict.fromkeys(worker.BOOK_DESCRIPTORS,b'manufactured'))
    monkeypatch.setattr(worker,'public_snapshot',lambda pins:{'public':'unchanged'})
    def load(name,checksum,functions):
        if name==worker.OLD_PROJECTOR:return {'project_books':lambda payloads:projection}
        def audit(payloads,expected_projection):
            assert expected_projection is projection
            return {'schema':worker.PHASE+'_xml_audit','passed':case!='audit_false','failure':None,
                'projection_sha256':expected['sha256'],'projection_bytes':expected['bytes'],
                'whole_projection_compared':True,'known_projection_verified':True,'known_book_payloads_verified':case!='unknown_books',
                'held_projector_sha256':worker.OLD_AUDITOR_SHA,'held_projector_function':'project_workbooks',
                'old_cap_audit_called':False,'new_HTTP_calls':0,'new_raw_copies':0,
                'formula_evaluation_calls':0,'upstream_code_execution_calls':0,
                'books':{name:{'bytes':row['bytes'],'sha256':row['sha256']} for name,row in worker.BOOK_DESCRIPTORS.items()}}
        return {'audit':audit}
    monkeypatch.setattr(worker,'held',load)
    def write(name,body,cap):
        assert name not in memory and len(body)<=cap;memory[name]=body
    monkeypatch.setattr(worker,'write_new',write)
    if case=='changed_books':
        count=[0]
        def changing():
            count[0]+=1;calls.append('books');value=worker.expected_raw()
            if count[0]>1:value[worker.RAW_FILES[0]]['sha256']='0'*64
            return value
        monkeypatch.setattr(worker,'book_snapshot',changing)
    return memory,calls


def test_RAM_main_binds_new_full_publication_and_keeps_all_original_false(worker,monkeypatch):
    memory,calls=fake_main(worker,monkeypatch,'success')
    assert worker.main('f'*64,'c'*64) is True
    report=worker.strict_json(memory[worker.RESULT]);saved=worker.strict_json(memory[worker.SAVED_REVIEW])
    assert report['passed'] is report['saved_publication_accepted'] is True
    assert report['original_source_stage_passed'] is report['original_independent_audit_passed'] is False
    assert report['original_external_monitor_passed'] is False and report['new_HTTP_calls']==report['new_raw_copies']==0
    assert report['independent_audit_sha256']==worker.sha(memory[worker.SAVED_REVIEW]) and saved['passed'] is True
    assert report['projection_sha256']==saved['audit']['projection_sha256'] and len(calls)==2


@pytest.mark.parametrize('case',('early_auth','audit_false','changed_books','unknown_books'))
def test_failed_gate_never_promotes_or_opens_unacquired_book_scope(worker,monkeypatch,case):
    memory,calls=fake_main(worker,monkeypatch,case)
    assert worker.main('f'*64,'c'*64) is False
    report=worker.strict_json(memory[worker.RESULT]);assert report['passed'] is report['saved_publication_accepted'] is False
    if case=='early_auth':assert calls==[] and report['preservation_checks']['raw'] is False
    if case=='changed_books':assert report['preservation_checks']['raw'] is False


def test_compact_profile_has_exact16_owned_paths_and_no_borrowed_book_credit(worker):
    contract=worker.contracts();draft={'schema':worker.PHASE+'_plan','phase':worker.PHASE,'status':'DRAFT',
        'contract':contract,'metadata_contract_sha256':worker.sha(worker.encoded(contract)),
        'input_sha256':{name:worker.FIXED_PINS.get(name,'a'*64) for name in worker.INPUTS},'approval_sha256':{}}
    assert worker.require_plan(draft,False) and len(worker.PHASE_FILES)==len(set(worker.PHASE_FILES))==16
    assert not set(worker.RAW_FILES)&set(worker.PHASE_FILES) and sum(worker.PARTITION.values())==1310720
    assert 2*len(worker.encoded(draft))+4416<=24576
    draft['approval_sha256']={'../unregistered':'0'*64}
    with pytest.raises(ValueError):worker.require_plan(draft,False)


@pytest.mark.parametrize('mode,size',((0o010600,8),(0o120777,8),(0o100600,1048577)))
def test_public_reader_rejects_kind_or_size_before_body_read(worker,monkeypatch,mode,size):
    class FakePath:
        def lstat(self):return SimpleNamespace(st_mode=mode,st_size=size,st_nlink=1)
        def open(self,*args,**kwargs):raise AssertionError('unauthorized body read')
    monkeypatch.setattr(worker,'path_for',lambda name:FakePath())
    with pytest.raises(ValueError):worker.read(worker.FINAL)


def test_resource_credit_is_current16_only_with_full_other_reserves(worker,monkeypatch):
    import resource
    import shutil
    owned={worker.SELF:100};outside={worker.RAW_FILES[0]:73769,worker.RAW_FILES[1]:62160,'unregistered':37}
    class File:
        def __init__(self,name,width):self.name=name;self.width=width
        def is_file(self):return True
        def stat(self):return SimpleNamespace(st_size=self.width)
        def relative_to(self,root):return self
        def as_posix(self):return self.name
    class Tree:
        def rglob(self,pattern):return [File(name,width) for name,width in {**owned,**outside}.items()]
    monkeypatch.setattr(worker,'ROOT',Tree());monkeypatch.setattr(worker,'phase_inventory',lambda:owned)
    monkeypatch.setattr(worker,'identity',lambda name:{'sha256':worker.POLICY_SHA})
    policy={'maximum_project_path_visible_bytes':2000000,'minimum_filesystem_free_bytes':1000,
        'reserved_future_output_bytes':200,'new_private_caches':{'other':300},
        'open_phases':{worker.PHASE:{'remaining_bytes':1310720},'other':{'remaining_bytes':400}},
        worker.PHASE+'_scope':{'phase_files':list(worker.PHASE_FILES),'maximum_complete_bytes':1310720,
            'partition':worker.PARTITION,'borrowed_books':worker.BOOK_DESCRIPTORS}}
    monkeypatch.setattr(worker,'read',lambda name:policy)
    monkeypatch.setattr(worker,'Path',lambda name:SimpleNamespace(read_text=lambda:'MemAvailable: 9000000 kB\n'))
    monkeypatch.setattr(shutil,'disk_usage',lambda root:SimpleNamespace(free=5000000))
    monkeypatch.setattr(resource,'getrusage',lambda who:SimpleNamespace(ru_utime=0,ru_stime=0,ru_maxrss=1))
    monkeypatch.setattr(worker.os,'sched_getaffinity',lambda pid:{0})
    observed=worker.resources(extra=100)
    assert observed['project_upper']==sum(outside.values())+1310720+400+200+300
    assert observed['phase_bytes']==100
    with pytest.raises(ValueError,match='COMPONENT_PENDING_CAP'):worker.resources(extra=1048577)
