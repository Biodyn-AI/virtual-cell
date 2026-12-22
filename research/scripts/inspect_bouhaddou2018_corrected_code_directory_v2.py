"""Bounded corrected-code ZIP directory comparison; member bodies stay closed."""

from contextlib import contextmanager
from datetime import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import resource
import runpy
import shutil
import signal
import stat
import struct
import time
from urllib import error,parse,request
import zipfile


ROOT=Path(__file__).resolve().parents[1]
PHASE='bouhaddou2018_corrected_code_directory_v2'
SELF='scripts/inspect_bouhaddou2018_corrected_code_directory_v2.py'
AUTHOR_FILES=(SELF,'tests/test_bouhaddou2018_corrected_code_directory_v2.py',
    'docs/BOUHADDOU2018_CORRECTED_CODE_DIRECTORY_V2_PLAN.md')
AUDITOR='code_history/review_bouhaddou2018_corrected_code_directory_v2.py'
AUDITOR_TEST='tests/test_bouhaddou2018_corrected_code_directory_review_v2.py'
SAVED_REVIEW='results/bouhaddou2018_corrected_code_directory_independent_v2.json'
ROOT_PRODUCER='code_history/review_bouhaddou2018_corrected_code_directory_root_v2.py'
DRAFT='models/bouhaddou2018_corrected_code_directory_draft_v2.json'
FINAL='models/bouhaddou2018_corrected_code_directory_v2.json'
PEER_REVIEW='results/bouhaddou2018_corrected_code_directory_prelaunch_v2.json'
ROOT_REVIEW='results/bouhaddou2018_corrected_code_directory_root_v2.json'
RESULT='results/bouhaddou2018_corrected_code_directory_v2.json'
FINDINGS='docs/BOUHADDOU2018_CORRECTED_CODE_DIRECTORY_V2_FINDINGS.md'
CLOSURE='results/bouhaddou2018_corrected_code_directory_preservation_v2.json'
LOG='runs/bouhaddou2018_corrected_code_directory_v2.log'
EXIT='runs/bouhaddou2018_corrected_code_directory_v2_exit.json'
PHASE_FILES=(*AUTHOR_FILES,AUDITOR,AUDITOR_TEST,SAVED_REVIEW,ROOT_PRODUCER,DRAFT,FINAL,
    PEER_REVIEW,ROOT_REVIEW,RESULT,FINDINGS,CLOSURE,LOG,EXIT)
POLICY='results/resource_budget_phase_v135.json'
POLICY_SHA='6770ad5dd8bc0a8a3545b26bef6c95d27481127ae3719101a7ec4e60701ff1fb'
OLD_INDEX='results/bouhaddou2018_construction_archive_index_v1.json'
OLD_INDEX_SHA='97a10335ea1dfe8470bf28d00ba25852befe03ec6afbe894acdb5c7cbf4e88cf'
OLD_ARCHIVE_SHA='bb949cd693f744e6472e84143ff7e141a6b0f6e66d897fe40fcfe9ac43621524'
OLD_ROWS_SHA='4fae096279ac86ae7fb6b8dc519e53275a5a208b5165dc5570f6d47d4e058f71'
FAILED_V1_PUBLIC=('models/bouhaddou2018_corrected_code_directory_v1.json',
    'results/bouhaddou2018_corrected_code_directory_v1.json',
    'results/bouhaddou2018_corrected_code_directory_preservation_v1.json')
FAILED_V1_SHA=('670534c74709239415c99377a986d316b7bb6d327d59fb21609a984a85dd5cc9',
    'af291d652d92e126e4bc5830edcb137dd93082526b1d8370c245ef41b8d71bc2',
    'b6adba95f60ef870221dd3f8aa1d3cbd2537e66489be12208639c5c7420b69d7')
FIXED_PINS={POLICY:POLICY_SHA,OLD_INDEX:OLD_INDEX_SHA,**dict(zip(FAILED_V1_PUBLIC,FAILED_V1_SHA))}
INPUTS=(*FIXED_PINS,*AUTHOR_FILES,AUDITOR,AUDITOR_TEST,ROOT_PRODUCER)
URL='https://journals.plos.org/ploscompbiol/article/file?type=supplementary&id=10.1371/journal.pcbi.1006189.s001'
CORRECTION_URL='https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1006189'
REDIRECT_HOST='corpus-prod.f505aadad1e46610c8f8563037eb3c4b.r2.cloudflarestorage.com'
OLD_FIELDS=('path','compressed_bytes','uncompressed_bytes','CRC32','method')
ROW_FIELDS=(*OLD_FIELDS,'create_version','create_system','extract_version','reserved','flag_bits',
    'dos_time','dos_date','disk_start','internal_attr','external_attr','header_offset','is_directory',
    'raw_name','extra','comment')
PARTITION={'author':81920,'independent_including_receipt':49152,'root':28672,'profiles':20480,
    'complete_result':262144,'findings':16384,'closure':8192,'log_exit':8192,'unassigned':49152}
LIMITS={'CPU_seconds':30,'acquisition_seconds':15,'work_wall_seconds':35,'whole_wall_seconds':45,
    'RSS_bytes':268435456,'CPU_affinity':[0],'core_limit':0,
    'prelaunch_MemAvailable_bytes':7516192768,'live_MemAvailable_bytes':6442450944}
MAX_BODY=16777216
MAX_CENTRAL=1048576
MAX_ENTRIES=512
MAX_RESULT=262144


def need(value,code):
    if not value:raise ValueError(code)


def encoded(value):return (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def sha(body):return hashlib.sha256(body).hexdigest()


def blob(body):return {'bytes':len(body),'sha256':sha(body)}


def failure_record(exception):
    # Neither signed redirect URLs nor untrusted ZIP path text are published.
    message=str(exception)
    code=message if re.fullmatch('[A-Z][A-Z_0-9]{0,95}',message) else type(exception).__name__
    return {'type':type(exception).__name__[:48],'code':code,'message_sha256':sha(message.encode(errors='replace'))}


SIGNED_QUERY_KEYS=('X-Amz-Algorithm','X-Amz-Date','X-Amz-SignedHeaders',
    'X-Amz-Credential','X-Amz-Expires','X-Amz-Signature')


def redirect_parameters(url):
    """Validate an observed six-key shape; never authenticate or rewrite it."""
    need(type(url) is str and len(url.encode())<=2048 and '#' not in url
        and all(33<=ord(character)<=126 for character in url),'REDIRECT_SCOPE')
    value=parse.urlsplit(url)
    need(value.scheme=='https' and value.hostname==REDIRECT_HOST and value.port in (None,443)
        and value.username is value.password is None and not value.fragment
        and re.fullmatch(r'/10\.1371/journal\.pcbi\.1006189/[1-9][0-9]*/pcbi\.1006189\.s001\.zip',value.path)
        and re.search(r'%(?![0-9A-Fa-f]{2})',url) is None,'REDIRECT_SCOPE')
    if '?' not in url:return []
    need(value.query,'REDIRECT_SCOPE');parameters=[]
    for item in value.query.split('&'):
        key,separator,raw=item.partition('=')
        need(separator and key in SIGNED_QUERY_KEYS and key not in dict(parameters),'REDIRECT_SCOPE')
        decoded=parse.unquote_to_bytes(raw).decode('ascii')
        need(decoded and all(33<=ord(character)<=126 for character in decoded),'REDIRECT_SCOPE')
        parameters.append((key,decoded))
    fields=dict(parameters)
    need(set(fields)==set(SIGNED_QUERY_KEYS) and fields['X-Amz-Algorithm']=='AWS4-HMAC-SHA256'
        and fields['X-Amz-SignedHeaders']=='host' and re.fullmatch('[0-9a-f]{64}',fields['X-Amz-Signature'])
        and re.fullmatch('[0-9]{8}T[0-9]{6}Z',fields['X-Amz-Date']),'REDIRECT_SCOPE')
    datetime.strptime(fields['X-Amz-Date'],'%Y%m%dT%H%M%SZ')
    credential=re.fullmatch(r'([A-Za-z0-9]{1,128})/([0-9]{8})/([a-z0-9-]{1,32})/s3/aws4_request',fields['X-Amz-Credential'])
    need(credential is not None and credential[2]==fields['X-Amz-Date'][:8]
        and re.fullmatch('[0-9]+',fields['X-Amz-Expires']) and 1<=int(fields['X-Amz-Expires'])<=604800,'REDIRECT_SCOPE')
    return parameters


def allowed_redirect(url):
    try:redirect_parameters(url);return True
    except (ValueError,UnicodeError,TypeError):return False


def url_metadata(url,validated=False):
    # Invalid targets never expose a base, unknown key or credential. A direct
    # publisher response is bound to its fixed full URL hash, not its query text.
    if type(url) is not str:return {'bytes':None,'sha256':None}
    answer=blob(url.encode(errors='replace'))
    if validated:
        parameters=[] if url==URL else redirect_parameters(url)
        answer.update(public_base=url.split('?',1)[0],signed_query=bool(parameters),
            query_parameters=[{'key':key,**blob(value.encode())} for key,value in parameters])
    return answer


@contextmanager
def acquisition_deadline():
    """A nested15s timer restores the remaining original outer work timer."""
    previous=signal.getsignal(signal.SIGALRM);timer=signal.getitimer(signal.ITIMER_REAL);began=time.monotonic()
    def restore():
        signal.setitimer(signal.ITIMER_REAL,0.);signal.signal(signal.SIGALRM,previous)
        if timer[0]>0:signal.setitimer(signal.ITIMER_REAL,max(.001,timer[0]-(time.monotonic()-began)),timer[1])
    def expired(*_):
        # Cleanup runs before contextfinally; it must already have the outer deadline.
        restore();raise TimeoutError('ACQUISITION_DEADLINE')
    signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,min(15.,timer[0]) if timer[0] else 15.)
    try:yield
    finally:restore()


def acquire(opener=None,clock=time.monotonic):
    """One transfer in RAM; at most two opens and one approved redirect."""
    class NoRedirect(request.HTTPRedirectHandler):
        def redirect_request(self,*args):return None
    if opener is None:opener=request.build_opener(NoRedirect()).open
    began=clock();chunks=[];received=0;current=URL;response=None
    record={'HTTP_attempts':0,'HTTP_calls':0,'status':None,'redirect_followed':False,'final_url_metadata':None,
        'eof':False,'received_bytes':0,'sha256':sha(b''),'failure':None,'elapsed_seconds':0.,'response_headers':None}
    def remaining():
        value=15.-(clock()-began);need(math.isfinite(value) and 0<value<=15.,'ACQUISITION_DEADLINE');return min(5.,value)
    try:
        with acquisition_deadline():
            for attempt in range(2):
                timeout=remaining();record['HTTP_attempts']+=1
                try:
                    try:response=opener(request.Request(current,headers={'Accept-Encoding':'identity'}),timeout=timeout)
                    except error.HTTPError as observed:response=observed
                    except Exception:
                        record['HTTP_calls']=None;raise
                    if record['HTTP_calls'] is not None:record['HTTP_calls']+=1
                    remaining();need(response.geturl()==current,'UNEXPECTED_RESPONSE_URL')
                    record['status']=response.status
                    if response.status in (301,302,303,307,308):
                        need(attempt==0,'REDIRECT_COUNT')
                        location=response.headers.get('Location');record['redirect_url_metadata']=url_metadata(location)
                        need(allowed_redirect(location),'REDIRECT_SCOPE')
                        record['redirect_url_metadata']=url_metadata(location,True)
                        current=location;record['redirect_followed']=True;continue
                    need(response.status==200,'HTTP_STATUS')
                    headers={key:response.headers.get(key) for key in ('Content-Type','Content-Encoding','Content-Length')}
                    need(all(value is None or type(value) is str and len(value.encode())<=width
                        for key,width in (('Content-Type',128),('Content-Encoding',32),('Content-Length',24))
                        for value in (headers[key],)),'HEADER_WIDTH')
                    need((headers['Content-Type'] or '').split(';',1)[0].strip().lower() in
                        ('application/zip','application/x-zip-compressed','application/octet-stream','binary/octet-stream')
                        and (headers['Content-Encoding'] or '').strip().lower() in ('','identity'),'HTTP_REPRESENTATION')
                    declared=headers['Content-Length']
                    need(declared is None or declared.isascii() and declared.isdecimal() and int(declared)<=MAX_BODY,'CONTENT_LENGTH')
                    record.update(final_url_metadata=url_metadata(current,True),response_headers=headers)
                    while received<=MAX_BODY:
                        remaining();count=min(65536,MAX_BODY+1-received);block=response.read(count)
                        need(type(block) is bytes and len(block)<=count,'HTTP_READ_BOUND')
                        # Returned valid bytes remain accounted even if the read finished late.
                        if block:chunks.append(block);received+=len(block)
                        remaining()
                        if not block:record['eof']=True;break
                    need(record['eof'] and received<=MAX_BODY,'BODY_CAP_OR_EOF')
                    need(declared is None or int(declared)==received,'CONTENT_LENGTH_MISMATCH');break
                except Exception as primary:
                    if record['failure'] is None:record['failure']=failure_record(primary)
                    raise
                finally:
                    if response is not None:
                        try:response.close()
                        except Exception as cleanup:
                            if record['failure'] is None:raise
                            record['close_failure']=failure_record(cleanup)
                        response=None
            remaining();need(record['eof'],'NO_COMPLETE_RESPONSE')
    except Exception as exception:
        if record['failure'] is None:record['failure']=failure_record(exception)
    payload=b''.join(chunks)
    record.update(received_bytes=len(payload),sha256=sha(payload),elapsed_seconds=float(clock()-began))
    if record['elapsed_seconds']>=15. and record['failure'] is None:
        record['failure']=failure_record(TimeoutError('ACQUISITION_DEADLINE'))
    return record,payload


def zip32_envelope(payload):
    """Bound the terminal ZIP32 envelope before constructing ZipFile."""
    need(type(payload) is bytes and 22<=len(payload)<=MAX_BODY,'ARCHIVE_BODY_CAP')
    cursor=len(payload)
    while True:
        end=payload.rfind(b'PK\x05\x06',max(0,len(payload)-65557),cursor)
        need(end>=0,'TERMINAL_ZIP_EOCD')
        if end+22<=len(payload):
            header=struct.unpack_from('<4s4H2IH',payload,end)
            if end+22+header[-1]==len(payload):break
        cursor=end
    _,disk,start_disk,count_disk,count,size,offset,comment_width=header
    need(disk==start_disk==0 and count_disk==count and count<65535 and count<=MAX_ENTRIES
        and size<0xffffffff and offset<0xffffffff and size<=MAX_CENTRAL
        and offset+size==end,'ZIP32_SINGLE_DISK_DIRECTORY_BOUNDS')
    # Only a fixed-header safety pass: ZipFile remains the producer's metadata parser.
    position=offset
    for _ in range(count):
        need(position+46<=end,'CENTRAL_FIXED_HEADER')
        fields=struct.unpack_from('<4s6H3I5H2I',payload,position)
        need(fields[0]==b'PK\x01\x02' and fields[8]!=0xffffffff and fields[9]!=0xffffffff
            and fields[16]!=0xffffffff and fields[13]==0,'ZIP32_CENTRAL_SENTINELS_OR_DISK')
        position+=46+fields[10]+fields[11]+fields[12]
        need(position<=end,'CENTRAL_VARIABLE_BOUNDS')
    need(position==end,'COMPLETE_CENTRAL_BYTES')
    return {'entry_count':count,'central_offset':offset,'central_bytes':size,'eocd_offset':end,
        'comment':blob(payload[end+22:end+22+comment_width])}


def old_rows(index):
    need(type(index) is dict and index.get('passed') is True and type(index.get('network_bytes')) is int
        and index['network_bytes']>=0 and type(index.get('sha256')) is str
        and re.fullmatch('[0-9a-f]{64}',index['sha256']) is not None,'OLD_INDEX_ENVELOPE')
    rows=index.get('entries');need(type(rows) is list and len(rows)<=MAX_ENTRIES,'OLD_DIRECTORY_ROWS')
    names=set()
    for row in rows:
        need(type(row) is dict and set(row)==set(OLD_FIELDS) and type(row['path']) is str
            and row['path'] and '\x00' not in row['path'] and row['path'] not in names,'OLD_FIVE_FIELDS_AND_UNIQUE_PATH')
        need(all(type(row[key]) is int and 0<=row[key]<=0xffffffff for key in ('compressed_bytes','uncompressed_bytes'))
            and type(row['method']) is int and 0<=row['method']<=65535 and type(row['CRC32']) is str
            and re.fullmatch('[0-9a-f]{8}',row['CRC32']) is not None,'OLD_METADATA_TYPES')
        names.add(row['path'])
    return rows


def compare_directory(rows,index,whole):
    previous=old_rows(index);shared=[{key:row[key] for key in OLD_FIELDS} for row in rows]
    left={row['path']:row for row in previous};right={row['path']:row for row in shared}
    before={row['path']:ordinal for ordinal,row in enumerate(previous,1)}
    after={row['path']:ordinal for ordinal,row in enumerate(shared,1)}
    common=set(left)&set(right);changed=[]
    for row in shared:
        name=row['path']
        if name in common:
            changes={key:{'old':left[name][key],'new':row[key]} for key in OLD_FIELDS[1:] if left[name][key]!=row[key]}
            if changes:changed.append({'path':name,'changes':changes})
    same_size=whole['bytes']==index['network_bytes'];same_sha=whole['sha256']==index['sha256']
    equivalent=same_size and same_sha
    comparison={'whole_bytes_equal':same_size,'whole_sha256_equal':same_sha,'full_byte_equivalence':equivalent,
        'five_fields_and_order_equal':shared==previous,'common_paths_count':len(common),
        'added':[row for row in shared if row['path'] not in left],
        'removed':[row for row in previous if row['path'] not in right],'changed':changed,
        'absolute_ordinal_changes':[{'path':row['path'],'old_ordinal':before[row['path']],'new_ordinal':after[row['path']]}
            for row in shared if row['path'] in common and before[row['path']]!=after[row['path']]],
        'shared_relative_order_changed':([row['path'] for row in previous if row['path'] in common]
            !=[row['path'] for row in shared if row['path'] in common]),
        'old_omitted_metadata_or_member_contents_unresolved':not equivalent,
        'old_extra_fields_individually_compared':False,'member_contents_decoded':False}
    return comparison,sha(encoded(shared))


def project_archive(payload,index):
    envelope=zip32_envelope(payload);rows=[];names=set()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        entries=archive.infolist()
        need(len(entries)==envelope['entry_count'] and archive.start_dir==envelope['central_offset']
            and blob(archive.comment)==envelope['comment'],'STDLIB_ENVELOPE_PARITY')
        total=0
        for entry in entries:
            name=entry.orig_filename;raw=name.encode('utf-8' if entry.flag_bits&0x800 else 'cp437')
            need(name and '\x00' not in name and name==entry.filename and name not in names,'UNIQUE_DECODED_PATH')
            need(0<=entry.header_offset and entry.header_offset+30<=envelope['central_offset'],'LOCAL_OFFSET_METADATA_BOUND')
            names.add(name);total+=46+len(raw)+len(entry.extra)+len(entry.comment)
            year,month,day,hour,minute,second=entry.date_time
            rows.append({'path':name,'compressed_bytes':entry.compress_size,'uncompressed_bytes':entry.file_size,
                'CRC32':format(entry.CRC,'08x'),'method':entry.compress_type,'create_version':entry.create_version,
                'create_system':entry.create_system,'extract_version':entry.extract_version,'reserved':entry.reserved,
                'flag_bits':entry.flag_bits,'dos_time':hour*2048+minute*32+second//2,
                'dos_date':(year-1980)*512+month*32+day,'disk_start':entry.volume,
                'internal_attr':entry.internal_attr,'external_attr':entry.external_attr,
                'header_offset':entry.header_offset,'is_directory':name.endswith('/'),
                'raw_name':blob(raw),'extra':blob(entry.extra),'comment':blob(entry.comment)})
    need(total==envelope['central_bytes'] and all(set(row)==set(ROW_FIELDS) for row in rows),'COMPLETE_STDLIB_DIRECTORY')
    whole={'bytes':len(payload),'sha256':sha(payload)}
    comparison,shared_sha=compare_directory(rows,index,whole)
    return {'schema':'bouhaddou2018_corrected_code_directory_projection_v1','archive':{**whole,**envelope},
        'directory':rows,'ordered_directory_sha256':sha(encoded(rows)),
        'shared_old_fields_sha256':shared_sha,'comparison':comparison}


PROTOCOL={'acquisition_URL':URL,'official_correction_URL':CORRECTION_URL,
    'approved_redirect_host':REDIRECT_HOST,
    'redirect_path_rule':'/10.1371/journal.pcbi.1006189/[1-9][0-9]*/pcbi.1006189.s001.zip; HTTPS default port; no authority credentials or fragment',
    'optional_exact_signed_query_keys':list(SIGNED_QUERY_KEYS),
    'query_rule':'ABSENT or six unique literal keys; bounded ASCII SigV4 shape, not MAC or current validity',
    'legacy_redirect_path_rule_query_clause_superseded':True,
    'full_signed_URL_or_credential_or_signature_retained':False,
    'maximum_HTTP_requests':2,'maximum_redirects':1,'retries':0,'maximum_body_bytes':MAX_BODY,
    'maximum_entries':MAX_ENTRIES,'maximum_central_directory_bytes':MAX_CENTRAL,
    'ZIP_format':'single-disk ZIP32; terminal EOCD; unique decoded paths; no directory offset adjustment; no ZIP64 sentinels',
    'member_decompressions':0,'member_contents_decoded':False,'local_header_or_CRC_content_validation':False,
    'persistent_archive_or_extraction_tree':False,'second_old_archive_acquired':False}


def contracts():
    """Literal public contract: no file, library, index or network inspection."""
    return {'schema':PHASE+'_metadata_contract','phase':PHASE,'protocol':PROTOCOL,'limits':LIMITS,
        'phase_files':list(PHASE_FILES),'partition':PARTITION,'directory_row_keys':list(ROW_FIELDS),
        'is_directory_definition':"decoded filename ends '/' only; not independently audited filetype",
        'disk_start_definition':'ZipInfo.volume','old_entry_keys':list(OLD_FIELDS),
        'old_ordinal_representation':'ordered list position; not a sixth stored field',
        'old_index':{'path':OLD_INDEX,'sha256':OLD_INDEX_SHA,'entries':79,
            'archive_bytes':2605104,'archive_sha256':OLD_ARCHIVE_SHA,'five_field_rows_sha256':OLD_ROWS_SHA,
            'five_field_rows_framing':'sorted compact ASCII JSON WITHOUT LF'},
        'new_canonical_framing':'sorted compact ASCII JSON with LF',
        'full_byte_equivalence_requires':'whole length AND SHA256 equality',
        'old_extra_fields_individually_compared':False,'member_contents_decoded':False,
        'unknown_old_differences':'omitted metadata/member contents unresolved when whole bytes differ',
        'independent_API':'audit(payload,old_index,expected_projection); all arguments RAM; no I/O',
        'maximum_result_bytes':MAX_RESULT,'maximum_independent_receipt_bytes':8192,
        'old_main_or_resources_called':False,'held_globals_mutated':False,'model_calls':0,
        'new_private_bytes':0,'new_private_caches':0,'failed_V1_public':dict(zip(FAILED_V1_PUBLIC,FAILED_V1_SHA)),
        'failed_V1_GET_Location_known':False,'query_shape_is_not_cryptographic_signature_verification':True,
        'query_descriptor_value_framing':'decoded ASCII bytes; values never persisted',
        'invalid_target_descriptor':'full URL width/SHA only, no base or unknown key names'}


def profile_contract():
    # Only the digest is embedded, keeping two profile copies within16KiB.
    return {'schema':PHASE+'_plan','phase':PHASE,'metadata_contract_sha256':sha(encoded(contracts())),
        'protocol':PROTOCOL,'limits':LIMITS,'phase_files':list(PHASE_FILES),
        'maximum_complete_bytes':524288,'maximum_author_bytes':81920,
        'maximum_independent_including_receipt_bytes':49152,'maximum_root_bytes':28672,
        'maximum_profiles_bytes':20480,'maximum_result_bytes':262144,
        'maximum_findings_bytes':16384,'maximum_closure_bytes':8192,'maximum_log_exit_bytes':8192}


def strict_json(body):
    def pairs(rows):
        answer={}
        for key,value in rows:need(key not in answer,'DUPLICATE_JSON_KEY');answer[key]=value
        return answer
    return json.loads(body,object_pairs_hook=pairs,
        parse_constant=lambda value:(_ for _ in ()).throw(ValueError('NONFINITE_JSON')))


def identity(name,maximum=1048576):
    need(type(name) is str and not Path(name).is_absolute() and '..' not in Path(name).parts,'PROJECT_RELATIVE_PATH')
    path=ROOT/name;before=path.lstat()
    need(path.resolve()==path and stat.S_ISREG(before.st_mode) and before.st_nlink==1
        and before.st_uid==os.getuid() and before.st_size<=maximum,'BOUNDED_REGULAR_SINGLE_LINK')
    checksum=hashlib.sha256()
    with path.open('rb') as stream:
        for body in iter(lambda:stream.read(1048576),b''):checksum.update(body)
    after=path.lstat()
    need((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_mode)==
        (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_mode),'IDENTITY_CHANGED_DURING_HASH')
    return {'bytes':before.st_size,'sha256':checksum.hexdigest(),'mode':stat.S_IMODE(before.st_mode)}


def read(name):
    need(type(name) is str and not Path(name).is_absolute() and '..' not in Path(name).parts,'PROJECT_JSON_PATH')
    path=ROOT/name;before=path.lstat()
    need(path.resolve()==path and stat.S_ISREG(before.st_mode) and before.st_nlink==1
        and before.st_uid==os.getuid() and 0<before.st_size<=1048576,'JSON_KIND_CAP_BEFORE_BODY')
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),'rb') as stream:
        opened=os.fstat(stream.fileno())
        need(stat.S_ISREG(opened.st_mode) and opened.st_nlink==1 and
            (opened.st_dev,opened.st_ino,opened.st_size)==(before.st_dev,before.st_ino,before.st_size),'OPENED_JSON_IDENTITY')
        body=stream.read(1048577)
    need(len(body)==before.st_size,'JSON_CHANGED_OR_OVERSIZED');return strict_json(body)


def require_plan(plan,frozen=True):
    need(type(plan) is dict and plan.get('status')==('FROZEN' if frozen else 'DRAFT')
        and set(plan.get('input_sha256',{}))==set(INPUTS),'EXACT_PLAN_INPUTS')
    need(set(plan.get('approval_sha256',{}))==({PEER_REVIEW,ROOT_REVIEW} if frozen else set()),'EXACT_APPROVAL_SCOPE')
    need(all(encoded(plan.get(key))==encoded(value) for key,value in profile_contract().items()),'PROFILE_CONTRACT')
    need(all(plan['input_sha256'].get(name)==checksum for name,checksum in FIXED_PINS.items()),'FIXED_PUBLIC_PINS')
    need(all(type(value) is str and re.fullmatch('[0-9a-f]{64}',value) is not None
        for value in (*plan['input_sha256'].values(),*plan['approval_sha256'].values())),'PUBLIC_SHA_TYPES')


def authenticate(plan,libraries=False):
    need(libraries is False,'NO_INSTALLED_LIBRARY_SCOPE')
    require_plan(plan,frozen=plan.get('status')=='FROZEN');observed={}
    for name,checksum in {**plan['input_sha256'],**plan['approval_sha256']}.items():
        row=identity(name);need(row['sha256']==checksum,'PUBLIC_INPUT_SHA');observed[name]=row
    return observed


def verify_approvals(plan,plan_sha,peer_sha):
    require_plan(plan,True)
    need(identity(FINAL)['sha256']==plan_sha and plan['approval_sha256'][PEER_REVIEW]==peer_sha,'FINAL_PEER_SHA')
    for name,checksum in plan['approval_sha256'].items():need(identity(name)['sha256']==checksum,'APPROVAL_FILE_SHA')
    draft,peer,approval=read(DRAFT),read(PEER_REVIEW),read(ROOT_REVIEW)
    need(draft['status']=='DRAFT' and draft['approval_sha256']=={}
        and peer['passed'] is approval['passed'] is True
        and peer['draft_sha256']==approval['draft_sha256']==identity(DRAFT)['sha256']
        and peer['metadata_contract_sha256']==approval['metadata_contract_sha256']==plan['metadata_contract_sha256']
        and approval['peer_sha256']==peer_sha and approval['producer_sha256']==plan['input_sha256'][ROOT_PRODUCER],
        'ACYCLIC_DRAFT_PEER_ROOT_GRAPH')
    need(encoded(plan)==encoded(dict(draft,status='FROZEN',approval_sha256=plan['approval_sha256'])),'ONLY_FREEZE_DELTA')


def phase_inventory():
    observed={};inodes=set()
    for name in PHASE_FILES:
        path=ROOT/name
        if not path.exists():need(not path.is_symlink(),'DANGLING_PHASE_PATH');continue
        row=path.lstat();key=(row.st_dev,row.st_ino)
        need(path.resolve()==path and stat.S_ISREG(row.st_mode) and row.st_nlink==1
            and row.st_uid==os.getuid() and key not in inodes,'UNIQUE_OWNED_PHASE_FILE')
        observed[name]=row.st_size;inodes.add(key)
    return observed


def component_pending(present,target,extra):
    need(type(extra) is int and extra>=0 and (target is None or target in PHASE_FILES),'PENDING_REGISTERED_TARGET')
    groups=((AUTHOR_FILES,81920),((AUDITOR,AUDITOR_TEST,SAVED_REVIEW),49152),((ROOT_PRODUCER,),28672),
        ((DRAFT,FINAL,PEER_REVIEW,ROOT_REVIEW),20480),((RESULT,),262144),((FINDINGS,),16384),
        ((CLOSURE,),8192),((LOG,EXIT),8192))
    for names,cap in groups:
        need(sum(present.get(name,0) for name in names)+(extra if target in names else 0)<=cap,'COMPONENT_PENDING_CAP')
    need(sum(present.values())+extra<=524288,'WHOLE_PENDING_CAP')


def resources(plan,extra=0,pre=False,baseline=None,scan=True):
    need(identity(POLICY)['sha256']==POLICY_SHA,'P135_POLICY_SHA')
    policy=read(POLICY);present=phase_inventory();component_pending(present,None,extra)
    scope=policy[PHASE+'_scope']
    need(scope['maximum_complete_bytes']==524288 and scope['phase_files']==list(PHASE_FILES)
        and scope['partition']==PARTITION,'EXACT_P135_CURRENT_PHASE')
    if scan:
        nonphase=sum(path.stat().st_size for path in ROOT.rglob('*')
            if path.relative_to(ROOT).as_posix() not in PHASE_FILES and path.is_file())
        if baseline is not None:baseline['nonphase']=max(nonphase,baseline.get('nonphase',0));nonphase=baseline['nonphase']
    else:
        need(type(baseline) is dict and type(baseline.get('nonphase')) is int,'EXPLICIT_NONPHASE_BASELINE')
        nonphase=baseline['nonphase']
    future=sum(row['remaining_bytes'] for row in policy['open_phases'].values())
    future+=policy['reserved_future_output_bytes']+sum(policy['new_private_caches'].values())
    need(policy['open_phases'][PHASE]['remaining_bytes']==524288,'FULL_CURRENT_PHASE_RESERVE')
    free=shutil.disk_usage(ROOT).free;usage=resource.getrusage(resource.RUSAGE_SELF)
    available=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
        if line.startswith('MemAvailable:'))
    need(nonphase+future<=policy['maximum_project_path_visible_bytes']
        and free-future-extra>=policy['minimum_filesystem_free_bytes']
        and available>=LIMITS['prelaunch_MemAvailable_bytes' if pre else 'live_MemAvailable_bytes']
        and usage.ru_utime+usage.ru_stime<=30 and usage.ru_maxrss*1024<=268435456
        and os.sched_getaffinity(0)=={0},'P135_FULL_RESERVE_RESOURCE_GUARD')
    return {'phase_bytes':sum(present.values()),'nonphase_project_bytes':nonphase,
        'project_upper_bound':nonphase+future,'reserved_remaining_bytes':future,
        'filesystem_free_bytes':free,'MemAvailable_bytes':available,'full_nonphase_scan':scan,
        'only_current16_paths_credited':True,'other_phase_present_bytes_and_full_reserve_both_charged':True}


def write_exclusive(name,body,cap,guard):
    need(name in PHASE_FILES and type(body) is bytes and len(body)<=cap,'OWNED_PUBLICATION_CAP')
    component_pending(phase_inventory(),name,len(body));guard(len(body))
    with os.fdopen(os.open(ROOT/name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600),'wb') as stream:
        need(stream.write(body)==len(body),'COMPLETE_PUBLICATION_WRITE');stream.flush();os.fsync(stream.fileno())


def bounded_result(report):
    candidate=encoded(report)
    if len(candidate)<=MAX_RESULT:return candidate
    keep=('schema','protocol_sha256','peer_sha256','metadata_contract_sha256','input_sha256','approval_sha256',
        'acquisition','independent_receipt_sha256','projection_sha256','projection_bytes',
        'preservation_checks','final_check_failure','elapsed_seconds')
    small={key:report[key] for key in keep if key in report}
    small.update(passed=False,failure={'code':'RESULT_CAP'},pre_publication_failure=report.get('failure'),
        candidate_bytes=len(candidate),candidate_sha256=sha(candidate),complete_projection_published=False)
    body=encoded(small);need(len(body)<=MAX_RESULT,'FALSE_RESULT_CAP');return body


def qualify_old_index(index):
    rows=old_rows(index)
    need(index['network_bytes']==2605104 and index['sha256']==OLD_ARCHIVE_SHA and len(rows)==79
        and sha(json.dumps(rows,sort_keys=True,separators=(',',':'),allow_nan=False).encode())==OLD_ROWS_SHA,
        'EXACT_RETAINED_79_ROW_BASELINE')
    return rows


def qualify_failed_v1(final,source,closure):
    """Preserve the failed GET, without importing a later HEAD's Location."""
    need(final.get('schema')=='bouhaddou2018_corrected_code_directory_v1_plan'
        and final.get('status')=='FROZEN','FAILED_V1_FINAL')
    need(source.get('schema')=='bouhaddou2018_corrected_code_directory_v1_result'
        and source.get('passed') is False and source.get('protocol_sha256')==FAILED_V1_SHA[0]
        and source['failure']['code']=='COMPLETE_ACQUISITION_REQUIRED'
        and source['complete_projection_published'] is False
        and set(source['preservation_checks'])=={'public','resources','whole_wall'}
        and all(value is True for value in source['preservation_checks'].values()),'FAILED_V1_SOURCE')
    capture=source['acquisition']
    need(all(type(capture.get(key)) is int and capture[key]==value for key,value in
        (('HTTP_attempts',1),('HTTP_calls',1),('status',302),('received_bytes',0)))
        and capture.get('eof') is False and capture.get('sha256')==sha(b'')
        and capture['failure']['code']=='REDIRECT_SCOPE','FAILED_V1_ZERO_BODY_GET')
    need(closure.get('schema')=='bouhaddou2018_corrected_code_directory_preservation_v1'
        and closure.get('protocol_sha256')==FAILED_V1_SHA[0] and closure.get('source_sha256')==FAILED_V1_SHA[1]
        and closure.get('preservation_passed') is True
        and all(closure.get(key) is False for key in ('source_stage_passed','external_monitor_passed',
            'independent_receipt_present','independent_audit_performed','independent_audit_passed',
            'archive_equivalence_assessed','complete_projection_published','acquisition_eof'))
        and all(type(closure.get(key)) is int and closure[key]==value for key,value in
            (('acquisition_HTTP_requests',1),('acquisition_HTTP_status',302),('acquisition_body_bytes',0),('future_writes',0)))
        and closure.get('absent_paths')==['results/bouhaddou2018_corrected_code_directory_independent_v1.json'],
        'FAILED_V1_PRESERVATION')
    return {'public_sha256':dict(zip(FAILED_V1_PUBLIC,FAILED_V1_SHA)),'source_stage_passed':False,
        'preservation_passed':True,'independent_audit_performed':False,'HTTP_requests':1,'body_bytes':0,
        'failed_GET_Location_known':False,'archive_equivalence_assessed':False}


def fresh_outputs():
    # The controller already owns LOG during the worker; only these outputs are fresh here.
    for name in (RESULT,SAVED_REVIEW):
        path=ROOT/name;need(not path.exists() and not path.is_symlink(),'FRESH_SOURCE_OUTPUTS')


def load_auditor(plan):
    before=identity(AUDITOR)
    need(before['sha256']==plan['input_sha256'][AUDITOR],'AUDITOR_SHA_BEFORE_LOAD')
    namespace=runpy.run_path(str(ROOT/AUDITOR),run_name='held_independent_corrected_directory_audit')
    need(identity(AUDITOR)==before and callable(namespace.get('audit')),'AUDITOR_UNCHANGED_AFTER_LOAD')
    return namespace['audit']


def qualify_acquisition(record,payload):
    need(record['failure'] is None and record['eof'] is True and type(payload) is bytes
        and record['received_bytes']==len(payload)<=MAX_BODY and record['sha256']==sha(payload),
        'COMPLETE_ACQUISITION_REQUIRED')
    need(type(record['HTTP_attempts']) is int and record['HTTP_attempts'] in (1,2)
        and type(record['HTTP_calls']) is int and record['HTTP_calls']==record['HTTP_attempts']
        and type(record['redirect_followed']) is bool and record['redirect_followed']==(record['HTTP_attempts']==2),
        'EXACT_ACQUISITION_REQUEST_SCOPE')


def qualify_proof(proof,projection,projection_body):
    need(type(proof) is dict and type(proof.get('passed')) is bool,'INDEPENDENT_PROOF_TYPE')
    if proof['passed']:
        need(proof.get('schema')==PHASE+'_independent_audit'
            and proof.get('failure') is None and proof.get('complete_projection_equal') is True
            and proof.get('projection_sha256')==sha(projection_body) and proof.get('projection_bytes')==len(projection_body)
            and proof.get('whole_sha256')==projection['archive']['sha256']
            and proof.get('whole_bytes')==projection['archive']['bytes']
            and proof.get('ordered_directory_sha256')==projection['ordered_directory_sha256']
            and proof.get('shared_old_fields_sha256')==projection['shared_old_fields_sha256']
            and type(proof.get('entry_count')) is int and proof['entry_count']==len(projection['directory'])
            and proof.get('known_old_directory_verified') is True,'INDEPENDENT_COMPLETE_PROJECTION_BINDING')
        need(all(type(proof.get(key)) is int and proof[key]==0 for key in ('member_decompressions','new_HTTP_calls'))
            and all(proof.get(key) is False for key in ('member_contents_decoded',
                'local_header_or_CRC_content_validation','persistent_archive_or_extraction_tree')),
            'INDEPENDENT_CLOSED_OPERATIONS')


def finish_checks(report,checks):
    flags={};failures={}
    for name,function in checks.items():
        try:function();flags[name]=True
        except Exception as exception:
            flags[name]=False;failures[name]=failure_record(exception);report['passed']=False
            if report['failure'] is None:report['failure']=failures[name]
    report['preservation_checks']=flags
    report['final_check_failure']=failures or None
    return flags


def main(plan_sha,peer_sha):
    began=time.monotonic();previous=signal.getsignal(signal.SIGALRM);timer=signal.getitimer(signal.ITIMER_REAL)
    def expired(*_):raise TimeoutError('DIRECTORY_WORK_OR_WHOLE_WALL')
    signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,35.)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(30,30))
    report={'schema':PHASE+'_result','passed':False,'failure':None,'protocol_sha256':plan_sha,'peer_sha256':peer_sha,
        'metadata_contract_sha256':sha(encoded(contracts())),'input_sha256':{},'approval_sha256':{},
        'complete_projection_published':False,'independent_receipt_sha256':None,'archive_retained':False,
        'member_decompressions':0,'member_contents_decoded':False,'local_header_or_CRC_content_validation':False,
        'model_calls':0,'new_private_bytes':0,'new_private_caches':0,
        'all_public_pins_unchanged_after':False,'preservation_checks':{},'final_check_failure':None}
    plan=None;public_before=None;baseline={}
    try:
        plan=read(FINAL);require_plan(plan,True);verify_approvals(plan,plan_sha,peer_sha)
        report.update(metadata_contract_sha256=plan['metadata_contract_sha256'],
            input_sha256=plan['input_sha256'],approval_sha256=plan['approval_sha256'])
        public_before=authenticate(plan,libraries=False);fresh_outputs()
        report['resources_before']=resources(plan,pre=True,baseline=baseline)
        report['failed_V1_history']=qualify_failed_v1(*(read(name) for name in FAILED_V1_PUBLIC))
        index=read(OLD_INDEX);qualify_old_index(index)
        acquisition,payload=acquire();report['acquisition']=acquisition
        qualify_acquisition(acquisition,payload)
        projection=project_archive(payload,index);projection_body=encoded(projection)
        report.update(projection=projection,projection_sha256=sha(projection_body),
            projection_bytes=len(projection_body),complete_projection_published=True)
        # Both parsers see this same immutable RAM object before it leaves scope.
        proof=load_auditor(plan)(payload,index,projection);qualify_proof(proof,projection,projection_body)
        independent={'schema':PHASE+'_independent','protocol_sha256':plan_sha,'peer_sha256':peer_sha,
            'metadata_contract_sha256':plan['metadata_contract_sha256'],
            'independent_auditor_sha256':plan['input_sha256'][AUDITOR],
            'envelope_writer_sha256':plan['input_sha256'][SELF],'passed':proof['passed'],'proof':proof}
        independent_body=encoded(independent)
        write_exclusive(SAVED_REVIEW,independent_body,8192,
            lambda extra:resources(plan,extra=extra,baseline=baseline))
        report['independent_receipt_sha256']=sha(independent_body)
        need(proof['passed'] is True,'INDEPENDENT_DIRECTORY_AUDIT');report['passed']=True
    except Exception as exception:
        report['passed']=False;report['failure']=failure_record(exception)
    try:
        signal.setitimer(signal.ITIMER_REAL,max(.001,began+45.-time.monotonic()))
        def public_after():
            need(public_before is not None,'PUBLIC_BASELINE_UNAVAILABLE')
            observed=authenticate(plan,libraries=False);verify_approvals(plan,plan_sha,peer_sha)
            need(encoded(observed)==encoded(public_before),'PUBLIC_BASELINE_CHANGED')
        def resources_after():
            need(public_before is not None,'PUBLIC_BASELINE_UNAVAILABLE')
            report['resources_after']=resources(plan,baseline=baseline)
        def whole_wall():
            report['elapsed_seconds']=float(time.monotonic()-began)
            need(report['elapsed_seconds']<45.,'WHOLE_DIRECTORY_WALL')
        flags=finish_checks(report,{'public':public_after,'resources':resources_after,'whole_wall':whole_wall})
        report['all_public_pins_unchanged_after']=flags['public']
        body=bounded_result(report)
        write_exclusive(RESULT,body,MAX_RESULT,lambda extra:resources(plan,extra=extra,baseline=baseline))
        print(encoded({'passed':strict_json(body)['passed'],'result_sha256':sha(body)}).decode().strip())
        return strict_json(body)['passed']
    finally:
        signal.setitimer(signal.ITIMER_REAL,0.);signal.signal(signal.SIGALRM,previous)
        if timer[0]>0:signal.setitimer(signal.ITIMER_REAL,max(.001,timer[0]-(time.monotonic()-began)),timer[1])


if __name__=='__main__':
    import sys
    if len(sys.argv)!=3:raise SystemExit('FINAL_SHA PEER_SHA required')
    raise SystemExit(0 if main(sys.argv[1],sys.argv[2]) else 1)
