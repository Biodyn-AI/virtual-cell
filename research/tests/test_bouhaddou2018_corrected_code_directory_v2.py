"""RAM-only archive metadata fixtures; no publisher or retained archive calls."""

import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import struct
from types import SimpleNamespace
import zipfile

import pytest


ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def worker():
    path=ROOT/'scripts/inspect_bouhaddou2018_corrected_code_directory_v2.py'
    spec=importlib.util.spec_from_file_location('manufactured_corrected_directory',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def signed_target(worker,**replacements):
    base='https://'+worker.REDIRECT_HOST+'/10.1371/journal.pcbi.1006189/1/pcbi.1006189.s001.zip'
    fields={'X-Amz-Algorithm':'AWS4-HMAC-SHA256','X-Amz-Date':'20261119T061500Z',
        'X-Amz-SignedHeaders':'host','X-Amz-Credential':'PRIVATEKEY123%2F20261119%2Fauto%2Fs3%2Faws4_request',
        'X-Amz-Expires':'900','X-Amz-Signature':'abcdef0123456789'*4}
    fields.update(replacements)
    return base+'?'+'&'.join(key+'='+value for key,value in fields.items())


def test_signed_query_transfer_preserves_outgoing_URL_but_never_publishes_secrets(worker):
    destination=signed_target(worker);body=b'opaque bytes';calls=[]
    def opener(req,timeout):
        calls.append(req.full_url)
        if len(calls)==1:return Response(b'',worker.URL,302,{'Location':destination})
        return Response(body,req.full_url)
    record,payload=worker.acquire(opener=opener)
    assert payload==body and record['failure'] is None and calls==[worker.URL,destination]
    assert record['final_url_metadata']['public_base']==destination.split('?',1)[0]
    details=record['final_url_metadata']
    assert details['sha256']==worker.sha(destination.encode()) and details['bytes']==len(destination)
    assert details['signed_query'] is True and 'final_url' not in record
    assert {row['key'] for row in details['query_parameters']}==set(worker.SIGNED_QUERY_KEYS)
    assert all(set(row)=={'key','bytes','sha256'} for row in details['query_parameters'])
    published=json.dumps(record)
    for secret in (destination,'PRIVATEKEY123','abcdef0123456789'*4):assert secret not in published


def test_sigv4_shape_rejects_malformed_keys_values_authorities_and_percent_escapes(worker):
    assert worker.allowed_redirect(signed_target(worker))
    assert worker.allowed_redirect(signed_target(worker,**{'X-Amz-Expires':'1'}))
    assert worker.allowed_redirect(signed_target(worker,**{'X-Amz-Expires':'604800'}))
    bad=[signed_target(worker)+'&X-Amz-Date=20261119T061500Z',signed_target(worker)+'&other=secret',
        signed_target(worker).replace('X-Amz-Date','X%2DAmz-Date'),
        signed_target(worker).replace('https://','https://user:secret@'),signed_target(worker)+'#',
        signed_target(worker).replace('%2F','%ZZ',1),signed_target(worker).replace('%2F','%0A',1),
        signed_target(worker).replace('X-Amz-Expires=900','X-Amz-Expires=+900')]
    for key,value in (('X-Amz-Algorithm','AWS3'),('X-Amz-SignedHeaders','host;other'),
        ('X-Amz-Date','20260230T010203Z'),('X-Amz-Date','20261119T251500Z'),
        ('X-Amz-Credential','PRIVATEKEY123%2F20261118%2Fauto%2Fs3%2Faws4_request'),
        ('X-Amz-Credential','PRIVATEKEY123%2F20261119%2Fauto%2Fec2%2Faws4_request'),
        ('X-Amz-Credential','x'*129+'%2F20261119%2Fauto%2Fs3%2Faws4_request'),
        ('X-Amz-Signature','a'*63),('X-Amz-Signature','A'*64),('X-Amz-Expires','0'),
        ('X-Amz-Expires','604801'),('X-Amz-Expires','1.0'),('X-Amz-Expires','')):
        bad.append(signed_target(worker,**{key:value}))
    for target in bad:assert not worker.allowed_redirect(target),target.split('?',1)[0]


def test_invalid_and_raising_signed_redirects_publish_only_hashed_target_evidence(worker):
    destination=signed_target(worker)
    for target,raises in ((destination+'&bad=PRIVATEVALUE',False),(destination,True)):
        calls=[]
        def opener(req,timeout):
            calls.append(req.full_url)
            if len(calls)==1:return Response(b'',worker.URL,302,{'Location':target})
            raise OSError('failed signed URL '+target)
        record,payload=worker.acquire(opener=opener)
        assert record['failure'] and not payload
        descriptor=record['redirect_url_metadata']
        assert descriptor['sha256']==worker.sha(target.encode())
        if not raises:assert set(descriptor)=={'bytes','sha256'}
        assert len(calls)==(2 if raises else 1)
        published=json.dumps(record)
        for secret in (target,'PRIVATEKEY123','PRIVATEVALUE','abcdef0123456789'*4):assert secret not in published


def history_fixture(worker):
    final={'schema':'bouhaddou2018_corrected_code_directory_v1_plan','status':'FROZEN'}
    source={'schema':'bouhaddou2018_corrected_code_directory_v1_result','passed':False,
        'protocol_sha256':worker.FAILED_V1_SHA[0],'failure':{'code':'COMPLETE_ACQUISITION_REQUIRED'},
        'acquisition':{'HTTP_attempts':1,'HTTP_calls':1,'status':302,'received_bytes':0,'sha256':worker.sha(b''),
            'eof':False,'failure':{'code':'REDIRECT_SCOPE'}},'complete_projection_published':False,
        'preservation_checks':dict(public=True,resources=True,whole_wall=True)}
    closure={'schema':'bouhaddou2018_corrected_code_directory_preservation_v1',
        'protocol_sha256':worker.FAILED_V1_SHA[0],'source_sha256':worker.FAILED_V1_SHA[1],
        'preservation_passed':True,'source_stage_passed':False,'external_monitor_passed':False,
        'independent_receipt_present':False,'independent_audit_performed':False,'independent_audit_passed':False,
        'archive_equivalence_assessed':False,'complete_projection_published':False,'acquisition_HTTP_requests':1,
        'acquisition_HTTP_status':302,'acquisition_body_bytes':0,'acquisition_eof':False,'future_writes':0,
        'absent_paths':['results/bouhaddou2018_corrected_code_directory_independent_v1.json']}
    return final,source,closure


def test_V1_zero_body_failure_is_qualified_without_upgrading_or_inventing_Location(worker):
    triple=history_fixture(worker);proof=worker.qualify_failed_v1(*triple)
    assert proof['source_stage_passed'] is False and proof['body_bytes']==0
    assert proof['failed_GET_Location_known'] is False and proof['preservation_passed'] is True
    for index,key,value in ((1,'passed',True),(1,'protocol_sha256','0'*64),
        (2,'independent_audit_performed',True),(2,'future_writes',1),(0,'status','DRAFT')):
        changed=copy.deepcopy(triple);changed[index][key]=value
        with pytest.raises(ValueError):worker.qualify_failed_v1(*changed)


def archive(rows=(('a.m',b'alpha'),('b.xlsx',b'opaque workbook')),comment=b''):
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_DEFLATED) as package:
        for name,body in rows:package.writestr(name,body)
        package.comment=comment
    return stream.getvalue()


def index(payload):
    with zipfile.ZipFile(io.BytesIO(payload)) as package:
        rows=[{'path':entry.filename,'compressed_bytes':entry.compress_size,
            'uncompressed_bytes':entry.file_size,'CRC32':format(entry.CRC,'08x'),
            'method':entry.compress_type} for entry in package.infolist()]
    return {'passed':True,'network_bytes':len(payload),
        'sha256':hashlib.sha256(payload).hexdigest(),'entries':rows}


class Response:
    def __init__(self,payload,url,status=200,headers=None):
        self.stream=io.BytesIO(payload);self.url=url;self.status=status;self.closed=False
        self.headers={'Content-Type':'application/zip','Content-Length':str(len(payload))}
        if headers is not None:self.headers.update(headers)
    def geturl(self):return self.url
    def read(self,count):return self.stream.read(count)
    def close(self):self.closed=True


def test_direct_transfer_is_RAM_only_and_redirect_is_one_explicit_request(worker):
    body=b'opaque bytes';calls=[];responses=[]
    def direct(request,timeout):
        calls.append((request.full_url,timeout));responses.append(Response(body,request.full_url));return responses[-1]
    record,payload=worker.acquire(opener=direct)
    assert payload==body and record['failure'] is None and record['eof']
    assert record['HTTP_attempts']==record['HTTP_calls']==1 and responses[0].closed
    assert calls[0][0]==worker.URL and 0<calls[0][1]<=5
    destination='https://'+worker.REDIRECT_HOST+'/10.1371/journal.pcbi.1006189/2/pcbi.1006189.s001.zip'
    def redirected(request,timeout):
        calls.append((request.full_url,timeout))
        if request.full_url==worker.URL:return Response(b'',worker.URL,302,{'Location':destination})
        return Response(body,destination)
    record,payload=worker.acquire(opener=redirected)
    assert payload==body and record['failure'] is None and record['HTTP_attempts']==2
    assert record['redirect_followed'] and record['final_url_metadata']['public_base']==destination


def test_redirect_scope_never_guesses_revision_or_accepts_query_credentials(worker):
    base='https://'+worker.REDIRECT_HOST+'/10.1371/journal.pcbi.1006189/19/pcbi.1006189.s001.zip'
    assert worker.allowed_redirect(base)
    for changed in (base+'?secret=token',base+'#fragment',base.replace('https:','http:'),
        base.replace('/19/','/0/'),base.replace('1006189','1005985'),
        base.replace(worker.REDIRECT_HOST,'example.org'),base.replace('https://','https://user@')):
        assert not worker.allowed_redirect(changed)


def test_late_returned_block_is_counted_before_deadline_rejection(worker):
    now=[0.]
    class Dribble(Response):
        def read(self,count):now[0]=16.;return b'abcd'
    response=Dribble(b'abcd',worker.URL)
    record,payload=worker.acquire(opener=lambda *args,**kwargs:response,clock=lambda:now[0])
    assert record['failure'] and payload==b'abcd' and record['received_bytes']==4
    assert record['sha256']==hashlib.sha256(b'abcd').hexdigest() and response.closed


def test_raising_getter_has_unknown_HTTP_count_without_sensitive_error_text(worker):
    def failed(*args,**kwargs):raise OSError('https://private.invalid/?signed=secret')
    record,payload=worker.acquire(opener=failed)
    assert record['failure'] and record['HTTP_attempts']==1 and record['HTTP_calls'] is None
    assert payload==b'' and 'secret' not in json.dumps(record)


def test_five_fields_and_order_are_not_six_header_fields(worker):
    body=archive();old=index(body);projection=worker.project_archive(body,old)
    comparison=projection['comparison']
    assert comparison['full_byte_equivalence'] is True
    assert comparison['five_fields_and_order_equal'] is True
    assert not comparison['old_omitted_metadata_or_member_contents_unresolved']
    assert projection['archive']['entry_count']==2
    assert len(projection['directory'])==2
    assert set(old['entries'][0])==set(worker.OLD_FIELDS)


def test_added_removed_changed_and_order_are_complete_metadata_diagnostics(worker):
    old_body=archive((('a.m',b'alpha'),('b.m',b'beta'),('gone',b'gone')))
    new_body=archive((('b.m',b'changed'),('a.m',b'alpha'),('added',b'new')))
    projection=worker.project_archive(new_body,index(old_body));comparison=projection['comparison']
    assert [row['path'] for row in comparison['added']]==['added']
    assert [row['path'] for row in comparison['removed']]==['gone']
    assert [row['path'] for row in comparison['changed']]==['b.m']
    assert comparison['shared_relative_order_changed'] is True
    assert {row['path'] for row in comparison['absolute_ordinal_changes']}=={'a.m','b.m'}
    assert comparison['old_omitted_metadata_or_member_contents_unresolved'] is True
    assert not comparison['full_byte_equivalence']


def test_directory_only_never_opens_or_verifies_member_contents(worker,monkeypatch):
    body=archive();old=index(body);damaged=bytearray(body)
    header=struct.unpack_from('<4s5H3I2H',body)
    start=30+header[9]+header[10];damaged[start]^=0xff
    def forbidden(*args,**kwargs):raise AssertionError('member body is closed')
    monkeypatch.setattr(zipfile.ZipFile,'open',forbidden)
    projection=worker.project_archive(bytes(damaged),old)
    assert projection['comparison']['five_fields_and_order_equal']
    assert not projection['comparison']['full_byte_equivalence']
    assert projection['comparison']['old_omitted_metadata_or_member_contents_unresolved']


def test_central_envelope_caps_and_terminal_EOF_precede_ZipFile(worker,monkeypatch):
    body=archive();old=index(body);changed=bytearray(body);end=len(body)-22
    struct.pack_into('<H',changed,end+10,513);struct.pack_into('<H',changed,end+8,513)
    calls=[]
    monkeypatch.setattr(zipfile,'ZipFile',lambda *args,**kwargs:calls.append(True))
    for payload in (bytes(changed),body+b'tail',body[:-1]):
        with pytest.raises(ValueError):worker.project_archive(payload,old)
    assert calls==[]


def test_invalid_old_field_types_and_duplicate_paths_are_rejected(worker):
    body=archive();old=index(body)
    for field,value in (('compressed_bytes',True),('CRC32','NOTHEX00'),('method',-1)):
        changed=copy.deepcopy(old);changed['entries'][0][field]=value
        with pytest.raises(ValueError):worker.project_archive(body,changed)
    changed=copy.deepcopy(old);changed['entries'].append(copy.deepcopy(changed['entries'][0]))
    with pytest.raises(ValueError):worker.project_archive(body,changed)


def test_literal_metadata_and_early_public_scope_do_not_open_an_archive(worker,monkeypatch):
    profile=worker.profile_contract();contract=worker.contracts()
    assert len(worker.INPUTS)==len(set(worker.INPUTS))==11
    assert len(worker.PHASE_FILES)==len(set(worker.PHASE_FILES))==16
    assert len(worker.ROW_FIELDS)==20 and sum(worker.PARTITION.values())==524288
    assert profile['metadata_contract_sha256']==worker.sha(worker.encoded(contract))
    plan={**profile,'status':'DRAFT','created_UTC':'manufactured',
        'input_sha256':{name:worker.FIXED_PINS.get(name,'a'*64) for name in worker.INPUTS},'approval_sha256':{}}
    worker.require_plan(plan,frozen=False)
    calls=[];monkeypatch.setattr(worker,'identity',lambda *args:calls.append(args))
    bad=dict(plan,status='FROZEN',approval_sha256={worker.PEER_REVIEW:'b'*64,
        worker.ROOT_REVIEW:'c'*64,'unregistered':'d'*64})
    with pytest.raises(ValueError):worker.authenticate(bad,libraries=False)
    assert calls==[]


def test_exact_component_caps_and_complete_candidate_failure_are_preserved(worker):
    worker.component_pending({},worker.RESULT,262144)
    for path,width in ((worker.RESULT,262145),(worker.SAVED_REVIEW,49153),(worker.SELF,81921)):
        with pytest.raises(ValueError):worker.component_pending({},path,width)
    report={'schema':worker.PHASE+'_result','passed':False,'failure':{'code':'FIRST_FAILURE'},
        'projection':{'literal':'x'*270000},'projection_sha256':'a'*64,'projection_bytes':270000}
    candidate=worker.encoded(report);small=worker.strict_json(worker.bounded_result(report))
    assert small['passed'] is False and small['failure']['code']=='RESULT_CAP'
    assert small['pre_publication_failure']==report['failure']
    assert small['candidate_bytes']==len(candidate) and small['candidate_sha256']==worker.sha(candidate)
    assert small['projection_sha256']=='a'*64 and small['complete_projection_published'] is False


def test_other_open_phase_present_bytes_and_full_future_reserve_are_both_charged(worker,monkeypatch):
    import resource
    import shutil
    present={worker.SELF:100,worker.AUDITOR:100}
    outside={'scripts/run_dusp6_atp_contrast_ledger_v2.py':200000,'closed_history':37}
    class File:
        def __init__(self,name,width):self.name=name;self.width=width
        def relative_to(self,root):return self
        def as_posix(self):return self.name
        def is_file(self):return True
        def stat(self):return SimpleNamespace(st_size=self.width)
    class Tree:
        def rglob(self,pattern):return [File(n,w) for n,w in {**present,**outside}.items()]
    policy={'maximum_project_path_visible_bytes':2000000,'minimum_filesystem_free_bytes':1000,
        'open_phases':{worker.PHASE:{'remaining_bytes':524288},'ATP_V2':{'remaining_bytes':1048576}},
        'reserved_future_output_bytes':147456,'new_private_caches':{},worker.PHASE+'_scope':{
            'phase_files':list(worker.PHASE_FILES),'maximum_complete_bytes':524288,'partition':worker.PARTITION}}
    monkeypatch.setattr(worker,'ROOT',Tree());monkeypatch.setattr(worker,'phase_inventory',lambda:present)
    monkeypatch.setattr(worker,'identity',lambda *args:{'sha256':worker.POLICY_SHA})
    monkeypatch.setattr(worker,'read',lambda name:policy)
    monkeypatch.setattr(worker,'Path',lambda name:SimpleNamespace(read_text=lambda:'MemAvailable: 9000000 kB\n'))
    monkeypatch.setattr(shutil,'disk_usage',lambda root:SimpleNamespace(free=5000000))
    monkeypatch.setattr(resource,'getrusage',lambda kind:SimpleNamespace(ru_utime=0,ru_stime=0,ru_maxrss=1))
    monkeypatch.setattr(worker.os,'sched_getaffinity',lambda pid:{0})
    baseline={};first=worker.resources({},extra=100,pre=True,baseline=baseline)
    assert first['project_upper_bound']==200000+37+1720320
    outside['new_other_phase_file']=113
    assert worker.resources({},baseline=baseline)['project_upper_bound']==first['project_upper_bound']+113
    outside.clear()
    assert worker.resources({},baseline=baseline,scan=False)['project_upper_bound']==first['project_upper_bound']+113


def test_body_cap_uses_one_sentinel_and_header_representation_is_strict(worker,monkeypatch):
    monkeypatch.setattr(worker,'MAX_BODY',4)
    for body,accepted in ((b'abcd',True),(b'abcde',False)):
        response=Response(body,worker.URL,headers={'Content-Length':None})
        record,payload=worker.acquire(opener=lambda *a,**k:response)
        assert (record['failure'] is None)==accepted and payload==body and response.closed
    response=Response(b'abcd',worker.URL,headers={'Content-Encoding':'gzip'})
    record,payload=worker.acquire(opener=lambda *a,**k:response)
    assert record['failure'] and payload==b'' and response.closed


def test_close_failure_does_not_replace_an_already_failed_read(worker):
    class Broken(Response):
        def read(self,count):raise ValueError('PRIMARY_READ_FAILURE')
        def close(self):self.closed=True;raise OSError('secondary cleanup failure')
    response=Broken(b'abc',worker.URL)
    record,payload=worker.acquire(opener=lambda *a,**k:response)
    assert record['failure']['code']=='PRIMARY_READ_FAILURE' and payload==b''
    assert record['close_failure']['type']=='OSError' and response.closed


def test_full_metadata_has_raw_byte_descriptors_without_semantic_inspection(worker):
    body=archive((('a.m',b'opaque'),),comment=b'archive comment');old=index(body)
    changed=bytearray(body);central=body.index(b'PK\x01\x02')
    local=struct.unpack_from('<4s5H3I2H',body)
    changed[30:30+local[9]]=b'\x82.m';changed[central+46:central+49]=b'\x82.m'
    projection=worker.project_archive(bytes(changed),old);row=projection['directory'][0]
    assert row['path']=='é.m' and row['raw_name']==worker.blob(b'\x82.m')
    assert set(row)==set(worker.ROW_FIELDS) and row['disk_start']==0 and row['is_directory'] is False
    assert projection['archive']['comment']==worker.blob(b'archive comment')
    assert projection['comparison']['old_extra_fields_individually_compared'] is False
    assert projection['comparison']['member_contents_decoded'] is False
    empty=archive(())
    assert worker.project_archive(empty,old)['archive']['entry_count']==0


def main_fixture(worker,monkeypatch,case):
    import resource
    body=archive();old=index(body);memory={};calls=[]
    profile=worker.profile_contract()
    plan={**profile,'status':'FROZEN','created_UTC':'manufactured',
        'input_sha256':{name:worker.FIXED_PINS.get(name,'a'*64) for name in worker.INPUTS},
        'approval_sha256':{worker.PEER_REVIEW:'b'*64,worker.ROOT_REVIEW:'c'*64}}
    def read(name):
        calls.append(('read',name))
        assert name in (worker.FINAL,worker.OLD_INDEX,*worker.FAILED_V1_PUBLIC)
        if name in worker.FAILED_V1_PUBLIC:
            triple=history_fixture(worker)
            if case=='bad_history':triple[1]['passed']=True
            return triple[worker.FAILED_V1_PUBLIC.index(name)]
        return plan if name==worker.FINAL else old
    public_calls=[]
    def authenticate(*args,**kwargs):
        calls.append(('public',None));public_calls.append(True)
        if case=='early_auth':raise ValueError('PUBLIC_FAILURE')
        return {'held':{'bytes':11,'sha256':'f'*64 if len(public_calls)==1 or case!='changed_public' else 'e'*64}}
    def transfer():
        calls.append(('acquire',None))
        if case=='raising_getter':return {'failure':{'code':'GETTER_FAILURE'},'received_bytes':0,'sha256':worker.sha(b''),'eof':False},b''
        return {'failure':None,'received_bytes':len(body),'sha256':worker.sha(body),'eof':True,
            'HTTP_attempts':1,'HTTP_calls':1,'redirect_followed':False},body
    def auditor(payload,old_index,projection):
        calls.append(('audit',None));assert payload==body and old_index==old
        if case=='audit_raises':raise ValueError('INDEPENDENT_REJECTION')
        return {'schema':worker.PHASE+'_independent_audit','passed':True,'failure':None,
            'complete_projection_equal':True,'projection_sha256':worker.sha(worker.encoded(projection)),
            'projection_bytes':len(worker.encoded(projection)),'whole_sha256':worker.sha(body),'whole_bytes':len(body),
            'ordered_directory_sha256':projection['ordered_directory_sha256'],
            'shared_old_fields_sha256':projection['shared_old_fields_sha256'],'entry_count':len(projection['directory']),
            'known_old_directory_verified':True,'member_decompressions':0,'new_HTTP_calls':0,
            'member_contents_decoded':False,'local_header_or_CRC_content_validation':False,
            'persistent_archive_or_extraction_tree':False}
    def write(name,payload,cap,guard):
        assert name not in memory and len(payload)<=cap;guard(len(payload))
        if name==worker.SAVED_REVIEW and case=='short_write':
            memory[name]=payload[:7];raise OSError('partial publication')
        memory[name]=payload
    monkeypatch.setattr(worker,'read',read);monkeypatch.setattr(worker,'authenticate',authenticate)
    monkeypatch.setattr(worker,'verify_approvals',lambda *a:None)
    monkeypatch.setattr(worker,'resources',lambda *a,**k:{})
    monkeypatch.setattr(worker,'qualify_old_index',lambda index:worker.old_rows(index))
    monkeypatch.setattr(worker,'fresh_outputs',lambda:None)
    monkeypatch.setattr(worker,'acquire',transfer);monkeypatch.setattr(worker,'load_auditor',lambda plan:auditor)
    monkeypatch.setattr(worker,'write_exclusive',write)
    monkeypatch.setattr(resource,'setrlimit',lambda *args:None)
    return plan,body,memory,calls


@pytest.mark.parametrize('case',('success','early_auth','raising_getter','audit_raises','short_write','changed_public','bad_history'))
def test_RAM_main_qualifies_complete_proof_and_preserves_every_failure(worker,monkeypatch,case):
    plan,body,memory,calls=main_fixture(worker,monkeypatch,case)
    success=worker.main('d'*64,'b'*64)
    report=worker.strict_json(memory[worker.RESULT])
    assert success is report['passed'] and success is (case=='success')
    assert report['protocol_sha256']=='d'*64 and report['input_sha256']==plan['input_sha256']
    if case=='success':
        independent=worker.strict_json(memory[worker.SAVED_REVIEW])
        assert independent['independent_auditor_sha256']==plan['input_sha256'][worker.AUDITOR]
        assert independent['envelope_writer_sha256']==plan['input_sha256'][worker.SELF]
        assert report['independent_receipt_sha256']==worker.sha(memory[worker.SAVED_REVIEW])
        assert report['projection']['archive']['sha256']==worker.sha(body)
        assert report['complete_projection_published'] and report['all_public_pins_unchanged_after']
    else:assert report['failure']
    if case in ('early_auth','bad_history'):assert not any(name in ('acquire','audit') or name=='read' and path==worker.OLD_INDEX for name,path in calls)
    if case in ('early_auth','bad_history','raising_getter','audit_raises'):assert worker.SAVED_REVIEW not in memory
    if case=='short_write':assert len(memory[worker.SAVED_REVIEW])==7 and report.get('independent_receipt_sha256') is None
    if case=='changed_public':assert report['preservation_checks']['public'] is False


def test_redirect_rejects_even_empty_query_fragment_or_stripped_control_characters(worker):
    base='https://'+worker.REDIRECT_HOST+'/10.1371/journal.pcbi.1006189/3/pcbi.1006189.s001.zip'
    for changed in (base+'?',base+'#',base.replace('/3/','/\n3/'),base.replace('https://','\thttps://')):
        assert not worker.allowed_redirect(changed)


@pytest.mark.parametrize('mode,links,size',((0o010600,1,8),(0o120777,1,8),(0o100600,2,8),(0o100600,1,1048577)))
def test_public_file_kind_and_size_are_checked_before_body(worker,monkeypatch,mode,links,size):
    import os
    calls=[]
    class FakePath:
        def __truediv__(self,name):return self
        def resolve(self):return self
        def lstat(self):return SimpleNamespace(st_mode=mode,st_nlink=links,st_size=size,st_uid=os.getuid())
    monkeypatch.setattr(worker,'ROOT',FakePath())
    def forbidden(*args,**kwargs):calls.append(True);raise AssertionError('body opened before kind gate')
    monkeypatch.setattr(worker.os,'open',forbidden)
    with pytest.raises(ValueError):worker.read('models/owned.json')
    assert calls==[]


def test_complete_real_projection_overflow_never_publishes_a_successful_subset(worker):
    old_body=archive();new_body=archive((('🙂'*12000,b'opaque'),))
    projection=worker.project_archive(new_body,index(old_body));width=len(worker.encoded(projection))
    assert width>262144
    report={'schema':worker.PHASE+'_result','passed':True,'failure':None,'projection':projection,
        'projection_sha256':worker.sha(worker.encoded(projection)),'projection_bytes':width}
    candidate=worker.encoded(report);small=worker.strict_json(worker.bounded_result(report))
    assert small['passed'] is False and small['complete_projection_published'] is False
    assert small['candidate_sha256']==worker.sha(candidate) and small['projection_bytes']==width


def test_source_and_manual_auditor_agree_on_complete_manufactured_projection(worker):
    path=ROOT/'code_history/review_bouhaddou2018_corrected_code_directory_v2.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='8a09d7f63710fa41b1651291f0ec2f1199ef67640727f1077cfef4e3d40fd63c'
    spec=importlib.util.spec_from_file_location('manufactured_manual_directory',path)
    audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
    old_body=archive((('one',b'a'),('two',b'b')));old=index(old_body)
    for body in (old_body,archive((('two',b'changed'),('three',b'added'),('one',b'a'))),archive(())):
        projection=worker.project_archive(body,old)
        rows_hash=worker.sha(json.dumps(old['entries'],sort_keys=True,separators=(',',':')).encode())
        proof=audit.compare_bound(body,old,projection,old_count=len(old['entries']),old_rows_sha256=rows_hash,
            old_whole_bytes=len(old_body),old_whole_sha256=old['sha256'])
        worker.qualify_proof(proof,projection,worker.encoded(projection))
        assert proof['passed'] and proof['complete_projection_equal']


def test_acquisition_alarm_restores_original_outer_timer_before_close(worker,monkeypatch):
    now=[100.];original_handler=lambda *args:None
    state={'handler':original_handler,'timer':(35.,0.)};closed=[]
    def handler(signum,value):previous=state['handler'];state['handler']=value;return previous
    def timer(kind,delay,interval=0.):state['timer']=(delay,interval)
    fake_signal=SimpleNamespace(SIGALRM=14,ITIMER_REAL=0,getsignal=lambda kind:state['handler'],
        getitimer=lambda kind:state['timer'],signal=handler,setitimer=timer)
    monkeypatch.setattr(worker,'signal',fake_signal)
    monkeypatch.setattr(worker,'time',SimpleNamespace(monotonic=lambda:now[0]))
    class AlarmRead(Response):
        def read(self,count):now[0]=115.;state['handler'](14,None)
        def close(self):closed.append((state['handler'] is original_handler,state['timer'][0]));self.closed=True
    response=AlarmRead(b'x',worker.URL)
    record,payload=worker.acquire(opener=lambda *a,**k:response,clock=lambda:now[0])
    assert record['failure']['code']=='ACQUISITION_DEADLINE' and payload==b''
    assert closed==[(True,20.)] and state['handler'] is original_handler and state['timer']==(20.,0.)
