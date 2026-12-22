"""Manufactured ZIP bytes only; no publisher, retained index or archive read."""
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import struct
import zipfile
import zlib

import pytest

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def worker():
    spec=importlib.util.spec_from_file_location('manufactured_nested_directory',
        ROOT/'scripts/inspect_bouhaddou2018_corrected_code_nested_directory_v1.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def package(entries,method=zipfile.ZIP_STORED):
    output=io.BytesIO()
    with zipfile.ZipFile(output,'w',compression=method) as stream:
        for name,body in entries:stream.writestr(name,body)
    return output.getvalue()


def fixture(worker,inner=None):
    inner=package((('code.m',b'opaque code'),('model.xlsx',b'opaque workbook'))) if inner is None else inner
    outer=package((('S1 Code (2).zip',inner),))
    index={'passed':True,'network_bytes':22,'sha256':'0'*64,'entries':[]}
    outer_required={'bytes':len(outer),'sha256':worker.sha(outer),'entry_count':1,
        'central_offset':45+len(inner),'central_bytes':61,'eocd_offset':106+len(inner)}
    selected={'path':'S1 Code (2).zip','method':0,'flag_bits':0,'CRC32':format(zlib.crc32(inner)&0xffffffff,'08x'),
        'compressed_bytes':len(inner),'uncompressed_bytes':len(inner),'header_offset':0,
        'raw_name_bytes':15,'raw_name_sha256':worker.sha(b'S1 Code (2).zip'),
        'central_extra_bytes':0,'central_comment_bytes':0,'local_extra_bytes':0,
        'data_offset':45,'data_end':45+len(inner)}
    return outer,inner,index,outer_required,selected


def held(worker):
    return worker.load_source_api({'input_sha256':{worker.SOURCE_HELPER:worker.SOURCE_HELPER_SHA}})


def project(worker,values,progress=None):
    outer,inner,index,outer_required,selected=values
    return worker.project_nested_bound(outer,index,held(worker)['project_archive'],
        outer_required=outer_required,container_required=selected,progress=progress)


def test_exact_single_STORED_wrapper_and_complete_inner_metadata(worker):
    values=fixture(worker);progress={};answer=project(worker,values,progress)
    assert set(answer)=={'schema','outer','selected_container','inner_projection'}
    assert answer['schema']==worker.PHASE+'_projection'
    selected=answer['selected_container']
    assert set(selected)=={'directory_entry','bytes','sha256','data_offset','data_end','local_header_verified','CRC32_verified'}
    assert selected['bytes']==len(values[1]) and selected['sha256']==worker.sha(values[1])
    assert selected['data_offset']==45 and selected['data_end']==45+len(values[1])
    assert selected['local_header_verified'] is selected['CRC32_verified'] is True
    assert len(selected['directory_entry'])==20 and selected['directory_entry']['method']==0
    assert answer['inner_projection']['schema']=='bouhaddou2018_corrected_code_directory_projection_v1'
    assert [row['path'] for row in answer['inner_projection']['directory']]==['code.m','model.xlsx']
    assert progress['selected_container_reads']==1 and progress['selected_container_returned_bytes']==len(values[1])


def test_whole_outer_identity_is_required_before_any_parser(worker):
    values=list(fixture(worker));called=[]
    def forbidden(*args):called.append(True);raise AssertionError('parser crossed seal')
    values[0]=values[0][:-1]+bytes([values[0][-1]^1])
    with pytest.raises(ValueError,match='SEALED_OUTER_IDENTITY'):
        worker.project_nested_bound(values[0],values[2],forbidden,
            outer_required=values[3],container_required=values[4])
    assert called==[]


@pytest.mark.parametrize('offset,fmt,value',((4,'<H',63),(6,'<H',8),(8,'<H',8),(10,'<H',1),
    (12,'<H',1),(14,'<I',1),(18,'<I',1),(22,'<I',1),(26,'<H',14),(28,'<H',1)))
def test_local_header_facts_must_match_central_before_member_open(worker,monkeypatch,offset,fmt,value):
    values=list(fixture(worker));changed=bytearray(values[0]);struct.pack_into(fmt,changed,offset,value)
    values[0]=bytes(changed);values[3]=dict(values[3],sha256=worker.sha(values[0]));calls=[]
    def closed(*args,**kwargs):calls.append(True);raise AssertionError('opened before LFH checks')
    monkeypatch.setattr(zipfile.ZipFile,'open',closed)
    with pytest.raises(ValueError):project(worker,values)
    assert calls==[]


def test_name_truncation_span_crc_and_unexpected_members_are_rejected(worker):
    values=list(fixture(worker));changed=bytearray(values[0]);changed[30]=ord('x')
    values[0]=bytes(changed);values[3]=dict(values[3],sha256=worker.sha(values[0]))
    with pytest.raises(ValueError):project(worker,values)
    values=list(fixture(worker));values[4]=dict(values[4],data_end=values[4]['data_end']-1)
    with pytest.raises(ValueError):project(worker,values)
    values=list(fixture(worker));changed=bytearray(values[0]);changed[45]^=1
    values[0]=bytes(changed);values[3]=dict(values[3],sha256=worker.sha(values[0]))
    with pytest.raises((ValueError,zipfile.BadZipFile)):project(worker,values)
    values=list(fixture(worker));values[0]=values[0][:40];values[3]=dict(values[3],bytes=40,sha256=worker.sha(values[0]))
    with pytest.raises(ValueError):project(worker,values)


def test_only_selected_wrapper_is_opened_never_inner_members(worker,monkeypatch):
    inner=package((('another.zip',package((('secret.xml',b'closed'),))),('code.m',b'closed')))
    values=fixture(worker,inner);calls=[];original=zipfile.ZipFile.open
    def opened(self,name,*args,**kwargs):
        path=name.filename if isinstance(name,zipfile.ZipInfo) else name;calls.append(path)
        assert path=='S1 Code (2).zip';return original(self,name,*args,**kwargs)
    monkeypatch.setattr(zipfile.ZipFile,'open',opened)
    answer=project(worker,values)
    assert calls==['S1 Code (2).zip'] and answer['inner_projection']['directory'][0]['path']=='another.zip'


def test_complete_composite_overflow_is_false_with_full_candidate_hash(worker):
    values=fixture(worker,package((('🙂'*12000,b'opaque'),)));projection=project(worker,values)
    report={'schema':worker.PHASE+'_result','passed':True,'failure':None,'projection':projection,
        'projection_bytes':len(worker.encoded(projection)),'projection_sha256':worker.sha(worker.encoded(projection))}
    original=worker.encoded(report);small=worker.strict_json(worker.bounded_result(report))
    assert small['passed'] is False and small['failure']['code']=='RESULT_CAP'
    assert small['candidate_bytes']==len(original) and small['candidate_sha256']==worker.sha(original)
    assert small['complete_projection_published'] is False


def test_literal_contract_is_new_owned_scope_without_loading_transport(worker,monkeypatch):
    monkeypatch.setattr(worker,'load_source_api',lambda *args:(_ for _ in ()).throw(AssertionError('code loaded')))
    metadata=worker.contracts();profile=worker.profile_contract()
    assert len(worker.FIXED_PINS)==7 and len(worker.INPUTS)==len(set(worker.INPUTS))==13
    assert len(worker.PHASE_FILES)==len(set(worker.PHASE_FILES))==16 and sum(worker.PARTITION.values())==524288
    assert metadata['maximum_container_depth']==1 and metadata['inner_member_reads']==0
    assert profile['metadata_contract_sha256']==worker.sha(worker.encoded(metadata))


def test_source_helper_namespace_is_not_mutated_by_nested_parser(worker):
    api=held(worker);before=worker.encoded(api['project_archive'].__globals__['PROTOCOL'])
    values=fixture(worker)
    worker.project_nested_bound(values[0],values[2],api['project_archive'],outer_required=values[3],container_required=values[4])
    assert before==worker.encoded(api['project_archive'].__globals__['PROTOCOL'])


def test_parent_full20_row_is_compared_before_selected_member_open(worker,monkeypatch):
    values=fixture(worker);api=held(worker)
    changed=copy.deepcopy(api['project_archive'](values[0],values[2])['directory'][0]);changed['external_attr']^=1
    calls=[]
    def forbidden(*args,**kwargs):calls.append(True);raise AssertionError('member opened before parent row')
    monkeypatch.setattr(zipfile.ZipFile,'open',forbidden)
    with pytest.raises(ValueError,match='PARENT_OUTER_FULL20_MATCH'):
        worker.project_nested_bound(values[0],values[2],api['project_archive'],outer_required=values[3],
            container_required=values[4],expected_entry=changed)
    assert calls==[]


def test_overflow_retains_exposed_selected_prefix_metadata(worker):
    progress={'selected_container_reads':1,'selected_container_returned_bytes':4,
        'selected_container_returned_sha256':worker.sha(b'abcd')}
    report={'schema':worker.PHASE+'_result','passed':False,'failure':{'code':'ORIGINAL_FAILURE'},
        'projection':{'opaque':'x'*270000},'selected_container_progress':progress,
        'selected_container_reads':1,'container_depth':1}
    small=worker.strict_json(worker.bounded_result(report))
    assert small['selected_container_progress']==progress and small['container_depth']==1
    assert small['pre_publication_failure']==report['failure']


def test_exposed_inner_blocks_are_accounted_before_later_read_failure(worker,monkeypatch):
    values=fixture(worker);progress={}
    class Broken:
        def __enter__(self):self.calls=0;return self
        def __exit__(self,*args):return False
        def read(self,count):
            self.calls+=1
            if self.calls==1:return b'abcd'
            raise ValueError('SELECTED_READ_FAILURE')
    monkeypatch.setattr(zipfile.ZipFile,'open',lambda *args,**kwargs:Broken())
    with pytest.raises(ValueError,match='SELECTED_READ_FAILURE'):project(worker,values,progress)
    assert progress['selected_container_returned_bytes']==4
    assert progress['selected_container_returned_sha256']==worker.sha(b'abcd')


def parent_fixture(worker):
    row={key:0 for key in worker.ROW_FIELDS}
    row.update({key:worker.CONTAINER_REQUIRED[key] for key in
        ('path','method','flag_bits','CRC32','compressed_bytes','uncompressed_bytes','header_offset')})
    row.update(raw_name={'bytes':15,'sha256':worker.CONTAINER_REQUIRED['raw_name_sha256']},
        extra=worker.blob(b''),comment=worker.blob(b''),is_directory=False)
    projection={'archive':{**worker.OUTER_REQUIRED,'comment':worker.blob(b'')},'directory':[row]}
    final={'schema':'bouhaddou2018_corrected_code_directory_v2_plan','status':'FROZEN'}
    source={'schema':'bouhaddou2018_corrected_code_directory_v2_result','passed':True,'failure':None,
        'protocol_sha256':worker.PARENT_SHA[0],'independent_receipt_sha256':worker.PARENT_SHA[2],
        'complete_projection_published':True,'all_public_pins_unchanged_after':True,'projection':projection,
        'preservation_checks':dict(public=True,resources=True,whole_wall=True)}
    envelope={'schema':'bouhaddou2018_corrected_code_directory_v2_independent','passed':True,
        'protocol_sha256':worker.PARENT_SHA[0],'proof':{'passed':True,'complete_projection_equal':True,
            'whole_bytes':worker.OUTER_REQUIRED['bytes'],'whole_sha256':worker.OUTER_REQUIRED['sha256']}}
    closure={'schema':'bouhaddou2018_corrected_code_directory_preservation_v2','protocol_sha256':worker.PARENT_SHA[0],
        'source_sha256':worker.PARENT_SHA[1],'independent_audit_sha256':worker.PARENT_SHA[2],
        'preservation_passed':True,'source_stage_passed':True,'independent_audit_passed':True,
        'external_monitor_passed':True,'inner_container_opened':False,'inner_directory_inspected':False,
        'code_content_or_semantic_equivalence_assessed':False,'outer_archive_sha256':worker.OUTER_REQUIRED['sha256'],
        'acquisition_body_bytes':worker.OUTER_REQUIRED['bytes'],'future_writes':0}
    return final,source,envelope,closure


def test_parent_success_is_metadata_qualified_without_claiming_inner_inspection(worker):
    parents=parent_fixture(worker);admission=worker.qualify_parent(*parents)
    assert admission['preservation_passed'] is True and admission['inner_directory_previously_inspected'] is False
    assert admission['directory_entry']==parents[1]['projection']['directory'][0]
    for position,key,value in ((0,'status','DRAFT'),(1,'passed',False),(1,'independent_receipt_sha256','0'*64),
        (2,'passed',False),(3,'inner_container_opened',True),(3,'future_writes',1)):
        changed=copy.deepcopy(parents);changed[position][key]=value
        with pytest.raises(ValueError):worker.qualify_parent(*changed)


def lifecycle(worker,monkeypatch,case):
    import resource
    values=fixture(worker);outer,inner,index,outer_required,selected=values;memory={};calls=[]
    profile=worker.profile_contract()
    plan={**profile,'status':'FROZEN','input_sha256':{name:worker.FIXED_PINS.get(name,'a'*64) for name in worker.INPUTS},
        'approval_sha256':{worker.PEER_REVIEW:'b'*64,worker.ROOT_REVIEW:'c'*64}}
    api=held(worker);parents=parent_fixture(worker)
    def read(name):
        calls.append(('read',name))
        if name==worker.FINAL:return plan
        if name==worker.OLD_INDEX:return index
        assert name in worker.PARENT_PUBLIC;return parents[worker.PARENT_PUBLIC.index(name)]
    def acquire():
        calls.append(('acquire',None))
        if case=='raising_getter':return {'failure':{'code':'GETTER_FAILURE'},'eof':False,'received_bytes':0},b''
        return {'failure':None,'eof':True,'received_bytes':len(outer),'sha256':worker.sha(outer),
            'HTTP_attempts':2,'HTTP_calls':2,'redirect_followed':True},outer
    def project(outer,index,api,progress=None,**kwargs):
        calls.append(('project',None))
        return worker.project_nested_bound(outer,index,api['project_archive'],outer_required=outer_required,
            container_required=selected,progress=progress)
    def proof(outer,index,projection):
        calls.append(('audit',None))
        if case=='audit_raises':raise ValueError('INDEPENDENT_REJECTION')
        return {'schema':worker.PHASE+'_independent_audit','passed':True,'failure':None,
            'complete_projection_equal':True,'projection_bytes':len(worker.encoded(projection)),
            'projection_sha256':worker.sha(worker.encoded(projection)),'outer_bytes':len(outer),'outer_sha256':worker.sha(outer),
            'selected_container_bytes':len(inner),'selected_container_sha256':worker.sha(inner),
            'selected_container_local_header_verified':True,'selected_container_CRC32_verified':True,
            'inner_directory_entries':2,'inner_ordered_directory_sha256':projection['inner_projection']['ordered_directory_sha256'],
            'known_old_directory_verified':True,'old_shared_fields_sha256':worker.OLD_ROWS_SHA,
            'selected_container_reads':1,'container_depth':1,'member_decompressions':0,'inner_member_reads':0,
            'new_HTTP_calls':0,'persistent_archive_or_extraction_tree':False,
            'inner_member_contents_decoded':False,'inner_member_LFH_or_CRC_content_validation':False}
    count=[]
    def authenticate(*args,**kwargs):
        calls.append(('public',None));count.append(1)
        if case=='early_auth':raise ValueError('PUBLIC_FAILURE')
        return {'held':{'sha256':'f'*64 if case!='changed_public' or len(count)==1 else 'e'*64}}
    def parent(*args):
        calls.append(('parent',None))
        if case=='bad_parent':raise ValueError('PARENT_REJECTION')
        return {'directory_entry':api['project_archive'](outer,index)['directory'][0],'preservation_passed':True}
    def write(name,body,cap,guard):
        assert name not in memory and len(body)<=cap;guard(len(body))
        if name==worker.SAVED_REVIEW and case=='short_write':memory[name]=body[:7];raise OSError('partial write')
        memory[name]=body
    monkeypatch.setattr(worker,'read',read);monkeypatch.setattr(worker,'authenticate',authenticate)
    monkeypatch.setattr(worker,'verify_approvals',lambda *args:None)
    monkeypatch.setattr(worker,'resources',lambda *args,**kwargs:{})
    monkeypatch.setattr(worker,'fresh_outputs',lambda:None)
    monkeypatch.setattr(worker,'qualify_parent',parent)
    monkeypatch.setattr(worker,'load_source_api',lambda plan:{**api,'acquire':acquire,'qualify_old_index':lambda index:None})
    monkeypatch.setattr(worker,'project_nested',project);monkeypatch.setattr(worker,'load_auditor',lambda plan:proof)
    monkeypatch.setattr(worker,'write_exclusive',write);monkeypatch.setattr(resource,'setrlimit',lambda *args:None)
    return memory,calls


@pytest.mark.parametrize('case',('success','early_auth','bad_parent','raising_getter','audit_raises','short_write','changed_public'))
def test_complete_RAM_lifecycle_and_false_prefixes_never_promote(worker,monkeypatch,case):
    memory,calls=lifecycle(worker,monkeypatch,case);answer=worker.main('f'*64,'e'*64)
    report=worker.strict_json(memory[worker.RESULT]);assert answer is report['passed'] and answer is (case=='success')
    assert report['inner_member_reads']==report['member_decompressions']==report['model_calls']==0
    if case=='success':
        assert report['selected_container_reads']==report['container_depth']==1
        assert report['inner_member_contents_decoded'] is report['archive_retained'] is False
        envelope=worker.strict_json(memory[worker.SAVED_REVIEW])
        assert report['independent_receipt_sha256']==worker.sha(memory[worker.SAVED_REVIEW])
        assert envelope['envelope_writer_sha256']=='a'*64 and report['complete_projection_published']
    if case in ('early_auth','bad_parent'):
        assert not any(label in ('acquire','project','audit') or label=='read' and path==worker.OLD_INDEX for label,path in calls)
    if case=='short_write':assert len(memory[worker.SAVED_REVIEW])==7 and report['independent_receipt_sha256'] is None
    if case=='changed_public':assert report['preservation_checks']['public'] is False
