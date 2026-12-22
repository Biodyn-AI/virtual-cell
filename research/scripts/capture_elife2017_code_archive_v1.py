"""Capture the exact registered archive and inspect its ZIP index as opaque bytes."""
import contextlib
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import stat
import struct
import sys
import tempfile
import time
import unittest
from unittest import mock
import urllib.request
import zipfile
import zlib

ROOT=Path(__file__).resolve().parents[1]
SELF='scripts/capture_elife2017_code_archive_v1.py'
PHASE='elife2017_code_archive_v1'
POLICY='results/resource_budget_phase_v106.json'
FIXED_PINS={POLICY:'535c965fa75082cdd3a20507bf4fe1108f3e05bec68aeccf9a43979f58af9127'}
MANIFEST_RAW='artifacts/elife2017_manifest_capture_v1/manifest.raw.json'
MANIFEST_RESULT='results/elife2017_manifest_capture_v1.json'
MANIFEST_REVIEW='results/elife2017_manifest_saved_review_v1.json'
MANIFEST_INPUTS=(MANIFEST_RAW,MANIFEST_RESULT,MANIFEST_REVIEW)
AUTHOR_FILES=(SELF,'docs/ELIFE2017_CODE_ARCHIVE_V1_PLAN.md')
ROOT_PRODUCER='code_history/review_elife2017_code_archive_root_v1.py'
SAVED_PRODUCER='code_history/review_elife2017_code_archive_saved_v1.py'
SAVED_REVIEW='results/elife2017_code_archive_saved_review_v1.json'
DRAFT='models/elife2017_code_archive_draft_v1.json'
FINAL='models/elife2017_code_archive_v1.json'
RESULT='results/elife2017_code_archive_v1.json'
APPROVALS=('results/elife2017_code_archive_root_review_v1.json','results/elife2017_code_archive_prelaunch_review_v1.json')
PHASE_FILES=(*AUTHOR_FILES,ROOT_PRODUCER,SAVED_PRODUCER,SAVED_REVIEW,DRAFT,FINAL,*APPROVALS,RESULT,
    'results/elife2017_code_archive_preservation_v1.json')
INPUTS=(*FIXED_PINS,*MANIFEST_INPUTS,*AUTHOR_FILES,ROOT_PRODUCER,SAVED_PRODUCER)
CACHE=Path('/home/ubuntu/.cache/vhcell-elife2017-code-intake-v1')
RAW_NAME='archive.zip'
INVENTORY_NAME='inventory.json'
URL='https://pmc-oa-opendata.s3.amazonaws.com/PMC5730373.1/elife-27293-code1.zip'
MEDIA='s3://pmc-oa-opendata/PMC5730373.1/elife-27293-code1.zip?md5=96778b769d2c54ed129d285cc8ff3719'
TARGET={'URL':URL,'expected_bytes':7949,'MD5':'96778b769d2c54ed129d285cc8ff3719'}
LIMITS={'CPU_seconds':15,'whole_wall_seconds':30,'request_seconds':15,'RSS_bytes':268435456,
    'prelaunch_MemAvailable_bytes':7516192768,'live_MemAvailable_bytes':6442450944,'CPU_affinity':[0],'core_limit':0}


def require(condition,code):
    if not condition:raise ValueError(code)


def encoded(value):
    return (json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()


def contract_digest(value):return hashlib.sha256(encoded(value)).hexdigest()


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path,payload):
    descriptor=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
    with os.fdopen(descriptor,'wb') as stream:
        require(stream.write(payload)==len(payload),'SHORT_WRITE');stream.flush();os.fsync(stream.fileno())


def failure(error):
    message=str(error);text=message.encode('utf8',errors='replace')
    safe=0<len(message)<=100 and all(c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_' for c in message)
    return {'type':type(error).__name__,'code':message if safe else type(error).__name__,'detail_sha256':hashlib.sha256(text).hexdigest()}


@contextlib.contextmanager
def request_deadline(seconds):
    """Bound open/read/response-close, preserving the original outer due time."""
    started=time.monotonic();old_handler=signal.getsignal(signal.SIGALRM)
    old_timer=signal.getitimer(signal.ITIMER_REAL)
    outer_due=started+old_timer[0] if old_timer[0]>0 else None
    due=min(started+seconds,outer_due) if outer_due is not None else started+seconds
    def restore():
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old_handler)
        if outer_due is not None:signal.setitimer(signal.ITIMER_REAL,max(.001,outer_due-time.monotonic()),old_timer[1])
    def expired(*_):
        # Cleanup must immediately inherit the existing whole-stage deadline.
        restore()
        raise TimeoutError('ABSOLUTE_REQUEST_DEADLINE')
    signal.signal(signal.SIGALRM,expired)
    signal.setitimer(signal.ITIMER_REAL,max(.001,due-time.monotonic()))
    try:yield due
    finally:restore()


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None


def capture(path,opener=None):
    started=time.monotonic()
    record={'URL':URL,'attempted':False,'status':None,'response_headers':None,
        'final_URL_sha256':None,'final_URL_matches':False,'received_bytes':0,'raw_sha256':None,'eof':False,'failure':None}
    descriptor=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
    response=None
    with os.fdopen(descriptor,'wb') as stream, request_deadline(15) as request_end:
        try:
            if opener is None:opener=urllib.request.build_opener(NoRedirect())
            request=urllib.request.Request(URL,headers={'Accept':'application/zip','Accept-Encoding':'identity'})
            record['attempted']=True;response=opener.open(request,timeout=15)
            record['status']=response.status;final=response.geturl()
            require(type(final) is str,'FINAL_URL_TYPE')
            record['final_URL_sha256']=hashlib.sha256(final.encode()).hexdigest();record['final_URL_matches']=final==URL
            headers={name:response.headers.get(name) for name in ('Content-Type','Content-Encoding','Content-Length')}
            for name,cap in (('Content-Type',128),('Content-Encoding',32),('Content-Length',24)):
                value=headers[name]
                require(value is None or (type(value) is str and len(value.encode())<=cap),'HEADER_CAP')
                if hasattr(response.headers,'get_all'):
                    require(len(response.headers.get_all(name,[]))<=1,'DUPLICATE_HEADER')
            record['response_headers']=headers
            require(type(response.status) is int and response.status==200 and record['final_URL_matches'],'HTTP_ENVELOPE')
            require((headers['Content-Type'] or '').split(';',1)[0].strip().lower() in
                ('application/zip','application/x-zip-compressed','application/octet-stream','binary/octet-stream'),'CONTENT_TYPE')
            require((headers['Content-Encoding'] or '').lower() in ('','identity'),'CONTENT_ENCODING')
            length=headers['Content-Length']
            require(length is None or (length.isascii() and length.isdecimal() and int(length)==7949),'CONTENT_LENGTH')
            while True:
                amount=min(4096,7950-record['received_bytes']);require(amount>0,'RETAINED_PREFIX_CAP')
                interrupted=None
                try:block=response.read(amount)
                except http.client.IncompleteRead as error:block=error.partial;interrupted=error
                require(type(block) is bytes and len(block)<=amount,'READ_BOUND')
                if block:
                    require(stream.write(block)==len(block),'SHORT_WRITE');stream.flush();os.fsync(stream.fileno())
                    record['received_bytes']+=len(block)
                if interrupted is not None:raise interrupted
                if not block:record['eof']=True;break
                require(record['received_bytes']<=7949,'OVERSIZE_SENTINEL')
            require(record['received_bytes']==7949,'EXPECTED_SIZE')
        except Exception as error:
            if record['status'] is None and type(getattr(error,'code',None)) is int:
                record['status']=error.code;response=error
            record['failure']=failure(error)
        finally:
            if response is not None:
                try:response.close()
                except Exception as error:
                    if record['failure'] is None:record['failure']=failure(error)
    actual=Path(path).read_bytes();require(len(actual)<=7950,'ACTUAL_PREFIX_CAP')
    record.update(received_bytes=len(actual),raw_sha256=hashlib.sha256(actual).hexdigest())
    record['request_elapsed_seconds']=time.monotonic()-started
    if record['failure'] is None and (record['request_elapsed_seconds']>15 or time.monotonic()>request_end):
        record['failure']=failure(TimeoutError('REQUEST_ELAPSED'))
    return record


def safe_name(info):
    name=info.orig_filename
    require(type(name) is str and name==info.filename and len(name.encode('utf8'))<=256
        and '\x00' not in name and '\\' not in name and ':' not in name and not name.startswith('/'),'ZIP_NAME')
    path=name[:-1] if name.endswith('/') else name
    require(path and len(path.split('/'))<=8 and all(part not in ('','.','..') for part in path.split('/')),'ZIP_PATH')
    kind=(info.external_attr>>16)&0o170000
    require(kind in (0,stat.S_IFREG,stat.S_IFDIR) and (kind!=stat.S_IFDIR or name.endswith('/'))
        and (kind!=stat.S_IFREG or not name.endswith('/')),'ZIP_LINK_OR_DEVICE')
    return path


def no_zip64(extra):
    position=0
    while position<len(extra):
        require(position+4<=len(extra),'ZIP_EXTRA_HEADER')
        field,size=struct.unpack_from('<HH',extra,position);position+=4
        require(field!=1 and position+size<=len(extra),'ZIP64_OR_EXTRA_BOUND');position+=size


def inspect_zip(payload):
    require(type(payload) is bytes and 0<len(payload)<=7950,'ZIP_RAW_BOUND')
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        entries=archive.infolist();require(0<len(entries)<=32,'ZIP_ENTRY_COUNT')
        end_record=payload.rfind(b'PK\x05\x06');require(end_record>=0 and end_record+22<=len(payload),'ZIP_EOCD')
        _,disk,central_disk,here,total,central_bytes,central_offset,comment_bytes=struct.unpack_from('<4s4H2IH',payload,end_record)
        require(disk==central_disk==0 and here==total==len(entries) and central_offset==archive.start_dir
            and central_offset+central_bytes==end_record and end_record+22+comment_bytes==len(payload),'ZIP_DIRECTORY_LAYOUT')
        require(sum(info.file_size for info in entries)<=131072,'ZIP_AGGREGATE_BOUND')
        physical=sorted(entries,key=lambda info:info.header_offset)
        require(physical[0].header_offset==0,'ZIP_PREPENDED_BYTES')
        next_offset={info.header_offset:(physical[i+1].header_offset if i+1<len(physical) else archive.start_dir)
            for i,info in enumerate(physical)}
        rows=[];names=set()
        for info in entries:
            name=safe_name(info);require(name not in names,'ZIP_DUPLICATE_NAME');names.add(name)
            require(info.compress_type in (0,8) and 0<=info.file_size<=65536 and info.extract_version<45
                and not info.flag_bits&~0x080e,'ZIP_METHOD_FLAGS_SIZE_VERSION');no_zip64(info.extra)
            offset=info.header_offset
            require(0<=offset and offset+30<=archive.start_dir,'ZIP_LOCAL_HEADER_BOUND')
            fields=struct.unpack_from('<4s5H3I2H',payload,offset)
            signature,version,flags,method,_,_,crc,compressed,expanded,name_bytes,extra_bytes=fields
            require(signature==b'PK\x03\x04' and version<45 and flags==info.flag_bits and method==info.compress_type,'ZIP_LOCAL_IDENTITY')
            start=offset+30+name_bytes+extra_bytes;end=start+info.compress_size
            require(start<=end<=next_offset[offset]<=archive.start_dir,'ZIP_LOCAL_RANGE')
            raw_name=payload[offset+30:offset+30+name_bytes]
            require(raw_name.decode('utf8' if flags&0x800 else 'cp437')==info.orig_filename,'ZIP_LOCAL_NAME')
            no_zip64(payload[offset+30+name_bytes:start])
            gap=payload[end:next_offset[offset]]
            if flags&8:
                require(crc in (0,info.CRC) and compressed in (0,info.compress_size) and expanded in (0,info.file_size),'ZIP_DD_LOCAL')
                if len(gap)==16:require(gap[:4]==b'PK\x07\x08','ZIP_DD_SIGNATURE');gap=gap[4:]
                require(len(gap)==12 and struct.unpack('<III',gap)==(info.CRC,info.compress_size,info.file_size),'ZIP_DATA_DESCRIPTOR')
            else:
                require(not gap and (crc,compressed,expanded)==(info.CRC,info.compress_size,info.file_size),'ZIP_LOCAL_SIZES')
            checksum=hashlib.sha256();actual_crc=0;count=0
            decoder=zlib.decompressobj(-15) if method==8 else None
            if method==0:require(info.compress_size==info.file_size,'ZIP_STORED_SIZE')
            for position in range(start,end,4096):
                pending=payload[position:min(position+4096,end)]
                while pending:
                    chunk=decoder.decompress(pending,min(4096,info.file_size+1-count)) if decoder else pending
                    pending=decoder.unconsumed_tail if decoder else b''
                    count+=len(chunk);require(count<=info.file_size,'ZIP_EXPANSION_MISMATCH')
                    checksum.update(chunk);actual_crc=zlib.crc32(chunk,actual_crc)
                    if decoder:require(not decoder.unused_data,'ZIP_DEFLATE_TRAILER')
            require((decoder is None or decoder.eof) and count==info.file_size and actual_crc==info.CRC,'ZIP_CRC_EOF')
            rows.append({'name':info.filename,'directory':info.is_dir(),'method':method,'compressed_bytes':info.compress_size,
                'uncompressed_bytes':count,'CRC32':info.CRC,'uncompressed_sha256':checksum.hexdigest()})
    return {'schema':'elife2017_code_zip_index_v1','package_bytes':len(payload),'package_sha256':hashlib.sha256(payload).hexdigest(),
        'entries':rows,'entry_count':len(rows),'expanded_bytes':sum(row['uncompressed_bytes'] for row in rows),
        'entries_sha256':contract_digest(rows),'all_members_CRC_and_EOF_verified':True,'member_text_decodes':0,
        'extraction_calls':0,'source_execution_calls':0,'code_license_inferred_from_article':False,
        'relation_to_2026_pipeline_established':False}


def audit_archive(payload,spec,indexer=inspect_zip):
    require(len(payload)==spec['expected_bytes'] and hashlib.md5(payload).hexdigest()==spec['MD5'],'ARCHIVE_SIZE_MD5')
    return indexer(payload)


def private_snapshot(cache,expected_uid=1000):
    info=cache.lstat();require(stat.S_ISDIR(info.st_mode) and not cache.is_symlink() and info.st_uid==expected_uid
        and stat.S_IMODE(info.st_mode)==0o700 and cache.resolve()==cache,'PRIVATE_DIRECTORY')
    files={};allocated=max(info.st_size,info.st_blocks*512)
    for path in cache.iterdir():
        item=path.lstat();require(path.name in (RAW_NAME,INVENTORY_NAME) and stat.S_ISREG(item.st_mode)
            and item.st_nlink==1 and item.st_uid==expected_uid and stat.S_IMODE(item.st_mode)==0o600,'PRIVATE_FILE')
        require(item.st_size<=(7950 if path.name==RAW_NAME else 32768),'PRIVATE_FILE_SIZE')
        used=max(item.st_size,item.st_blocks*512);allocated+=used
        files[path.name]={'bytes':item.st_size,'sha256':digest(path),'allocated_bytes':used,'mode':0o600}
    require(allocated<=65536,'PRIVATE_ALLOCATION_CAP')
    return {'path':str(cache),'files':files,'logical_bytes':sum(row['bytes'] for row in files.values()),'allocated_bytes':allocated,'maximum_bytes':65536}


def bounded_result(report):
    payload=encoded(report)
    if len(payload)>12288:
        report={**report,'passed':False,'failure':{'code':'RESULT_CAP'},'ZIP_index':None,
            'complete_candidate_bytes':len(payload),'complete_candidate_sha256':hashlib.sha256(payload).hexdigest()}
        payload=encoded(report)
    require(len(payload)<=12288,'BOUNDED_FALSE_PUBLIC_RESULT')
    return payload


def final_publication(report,guard):
    payload=bounded_result(report)
    try:guard(len(payload))
    except Exception as error:
        report['passed']=False;report['final_publication_failure']=failure(error)
        if report['failure'] is None:report['failure']=report['final_publication_failure']
        payload=bounded_result(report)
    return payload


def read(path):
    def unique(pairs):
        output={}
        for key,value in pairs:require(key not in output,'DUPLICATE_JSON_KEY');output[key]=value
        return output
    return json.loads(Path(path).read_bytes().decode('utf8'),object_pairs_hook=unique,
        parse_constant=lambda value:(_ for _ in ()).throw(ValueError('NONFINITE_JSON')))


def verify_map(mapping):
    for name,checksum in mapping.items():
        path=ROOT/name
        require(not Path(name).is_absolute() and '..' not in Path(name).parts and path.resolve()==path
            and not path.is_symlink() and path.is_file() and type(checksum) is str and len(checksum)==64
            and all(c in '0123456789abcdef' for c in checksum) and digest(path)==checksum,'PUBLIC_PIN')


def manifest_evidence(pins=None):
    """Lazy root-only metadata intake. No archive or linked object is requested."""
    if pins is None:pins={name:digest(ROOT/name) for name in MANIFEST_INPUTS}
    verify_map({name:pins[name] for name in MANIFEST_INPUTS})
    source,review=read(ROOT/MANIFEST_RESULT),read(ROOT/MANIFEST_REVIEW)
    raw=(ROOT/MANIFEST_RAW).read_bytes();descriptor=source.get('raw_file',{});audit=source.get('manifest_audit',{})
    require(source.get('passed') is True and source.get('failure') is None
        and source.get('all_public_pins_unchanged_after') is True and source.get('raw_unchanged_after_capture') is True
        and source.get('HTTP_calls')==1 and source.get('archive_HTTP_calls')==0 and source.get('source_execution_calls')==0,
        'PASSED_MANIFEST_SOURCE')
    require(review.get('passed') is True and review.get('source_stage_passed') is True
        and review.get('metadata_identity_replayed') is True and review.get('all_inputs_result_and_raw_unchanged') is True
        and review.get('result_sha256')==pins[MANIFEST_RESULT] and review.get('raw_sha256')==pins[MANIFEST_RAW]
        and review.get('raw_bytes')==len(raw),'PASSED_MANIFEST_REVIEW')
    require(descriptor.get('path')==MANIFEST_RAW and descriptor.get('bytes')==len(raw) and 0<len(raw)<=16384
        and descriptor.get('sha256')==pins[MANIFEST_RAW] and descriptor.get('mode')==0o400
        and (ROOT/MANIFEST_RAW).stat().st_mode&0o777==0o400,'MANIFEST_RAW_BINDING')
    require(audit.get('archive_media_uri')==MEDIA and audit.get('archive_manifest_md5')==TARGET['MD5']
        and audit.get('pmcid')=='PMC5730373' and type(audit.get('version')) is int and audit['version']==1
        and audit.get('doi')=='10.7554/eLife.27293' and audit.get('code_license_inferred_from_article') is False
        and audit.get('relation_to_2026_pipeline_established') is False,'MANIFEST_ARCHIVE_IDENTITY')
    return {'input_sha256':{name:pins[name] for name in MANIFEST_INPUTS},'media_uri':MEDIA,
        'manifest_MD5':TARGET['MD5'],'expected_size_origin':'separate_ROOT_HEAD_preflight_not_manifest',
        'code_license_inferred_from_article':False,'relation_to_2026_pipeline_established':False}


def contracts():
    return {'schema':'elife2017_code_archive_contract_v1','target':TARGET,'manifest_binding':manifest_evidence(),
        'maximum_GET_calls':1,'redirects_retries_fallbacks':0,'retained_raw_prefix_bytes':7950,
        'private_path':str(CACHE),'private_files':[RAW_NAME,INVENTORY_NAME],'maximum_private_bytes':65536,
        'ZIP_maximum_entries':32,'ZIP_member_expansion_bytes':65536,'ZIP_total_expansion_bytes':131072,
        'ZIP_methods':[0,8],'member_text_interpretation':False,'extraction_or_execution':False,
        'article_CC_BY_is_code_license':False,'relation_to_2026_pipeline_established':False}


def profile_contract():
    return {'schema':PHASE,'maximum_code_bytes':102400,'author_maximum_bytes':36864,
        'independent_saved_review_maximum_bytes':32768,'root_maximum_bytes':4096,'profiles_maximum_bytes':8192,
        'maximum_result_bytes':12288,'closure_maximum_bytes':8192,'result_path':RESULT,
        'new_private_bytes':65536,'limits':LIMITS}


def require_plan(plan,frozen=True):
    require(all(encoded(plan.get(key))==encoded(value) for key,value in profile_contract().items())
        and set(plan.get('input_sha256',{}))==set(INPUTS) and plan.get('phase_files')==list(PHASE_FILES)
        and plan.get('status') in ('DRAFT','FROZEN'),'EXACT_PLAN')
    if frozen:require(plan['status']=='FROZEN' and set(plan.get('approval_sha256',{}))==set(APPROVALS),'FROZEN_APPROVALS')


def authenticate(plan):
    require(all(plan['input_sha256'].get(name)==checksum for name,checksum in FIXED_PINS.items()),'FIXED_POLICY')
    verify_map(plan['input_sha256']);manifest_evidence(plan['input_sha256'])
    require(plan['metadata_contract_sha256']==contract_digest(contracts()),'METADATA_CONTRACT')


def verify_approvals(plan):
    verify_map(plan['approval_sha256']);root,peer=(read(ROOT/name) for name in APPROVALS)
    require(root.get('passed') is True and peer.get('passed') is True and root.get('peer_sha256')==plan['approval_sha256'][APPROVALS[1]]
        and root.get('producer_sha256')==plan['input_sha256'][ROOT_PRODUCER]
        and root.get('draft_sha256')==peer.get('draft_sha256'),'ROOT_PEER_BINDINGS')
    verify_map({DRAFT:root['draft_sha256']})


def resources(plan,extra=0,prelaunch=False):
    policy=read(ROOT/POLICY)
    def size(names):return sum((ROOT/name).stat().st_size for name in names if (ROOT/name).is_file())
    require(size(PHASE_FILES)+extra<=102400 and size(AUTHOR_FILES)<=36864 and size((SAVED_PRODUCER,SAVED_REVIEW))<=32768
        and size((ROOT_PRODUCER,))<=4096 and size((DRAFT,FINAL,*APPROVALS))<=8192
        and size((RESULT,))+extra<=12288 and size((PHASE_FILES[-1],))<=8192,'PHASE_PARTITIONS')
    remaining=sum(row['remaining_bytes'] for row in policy['open_phases'].values())+policy['reserved_future_output_bytes']
    remaining+=sum(policy['new_private_caches'].values())
    memory=next(int(row.split()[1])*1024 for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:'))
    usage=resource.getrusage(resource.RUSAGE_SELF)
    require(PHASE in policy['open_phases'] and policy['project_upper_bound_after_remaining']<policy['maximum_project_path_visible_bytes']
        and policy['filesystem_free_lower_bound_after_all_reserves']>=policy['minimum_filesystem_free_bytes']
        and shutil.disk_usage(ROOT).free-remaining-extra>=policy['minimum_filesystem_free_bytes']
        and memory>=LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes']
        and usage.ru_maxrss*1024<=LIMITS['RSS_bytes'] and usage.ru_utime+usage.ru_stime<15,'RESOURCE_ENVELOPE')


def run(protocol_sha):
    started=time.monotonic();os.umask(0o077);os.sched_setaffinity(0,{0})
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(15,15))
    def expired(*_):raise TimeoutError('WORK_OR_WHOLE_DEADLINE')
    signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,max(.001,started+25-time.monotonic()))
    verify_map({FINAL:protocol_sha});plan=read(ROOT/FINAL);require_plan(plan);authenticate(plan);verify_approvals(plan)
    require(os.getuid()==1000 and not CACHE.exists() and not CACHE.is_symlink()
        and not (ROOT/RESULT).exists() and not (ROOT/RESULT).is_symlink(),'FRESH_OWNED_OUTPUTS')
    resources(plan,prelaunch=True);CACHE.mkdir(mode=0o700)
    report={'schema':'elife2017_code_archive_result_v1','passed':False,'failure':None,'protocol_sha256':protocol_sha,
        'metadata_contract_sha256':plan['metadata_contract_sha256'],'input_sha256':plan['input_sha256'],
        'approval_sha256':plan['approval_sha256'],'manifest_binding':manifest_evidence(plan['input_sha256']),
        'capture':None,'ZIP_index':None,'ZIP_index_sha256':None,'ZIP_index_bytes':None,'MD5_verified':False,
        'private_journal':None,'inventory_finalized':False,'HTTP_calls':None,'all_public_pins_unchanged_after':False,
        'member_text_decodes':0,'extraction_calls':0,'source_execution_calls':0,'dataset_interpretation':False,
        'code_license_inferred_from_article':False,'relation_to_2026_pipeline_established':False}
    try:
        record=capture(CACHE/RAW_NAME);report['capture']=record;report['HTTP_calls']=int(record['attempted'])
        require(record['failure'] is None and record['eof'],'CAPTURE_FAILED')
        payload=(CACHE/RAW_NAME).read_bytes();index=audit_archive(payload,TARGET)
        require(hashlib.sha256(payload).hexdigest()==record['raw_sha256'],'RAW_CHANGED_AFTER_CAPTURE')
        report.update(passed=True,MD5_verified=True,ZIP_index=index,ZIP_index_sha256=contract_digest(index),ZIP_index_bytes=len(encoded(index)))
    except Exception as error:report['passed']=False;report['failure']=failure(error)
    # Reserve up to five seconds for publication; never reset the whole30s budget.
    signal.setitimer(signal.ITIMER_REAL,max(.001,min(5,30-(time.monotonic()-started))))
    try:
        inventory={'schema':'elife2017_code_archive_inventory_v1','protocol_sha256':protocol_sha,
            'input_sha256':plan['input_sha256'],'capture':report['capture'],'ZIP_index':report['ZIP_index'],
            'passed':report['passed'],'failure':report['failure']}
        publication=encoded(inventory);require(len(publication)<=32768,'INVENTORY_CAP')
        write_new(CACHE/INVENTORY_NAME,publication)
        report['private_journal']=private_snapshot(CACHE);report['inventory_finalized']=True
    except Exception as error:
        report['passed']=False;report['private_inventory_failure']=failure(error)
        if report['failure'] is None:report['failure']=report['private_inventory_failure']
        try:report['private_journal']=private_snapshot(CACHE)
        except Exception as snapshot_error:report['private_snapshot_failure']=failure(snapshot_error)
    try:
        authenticate(plan);verify_approvals(plan);verify_map({FINAL:protocol_sha})
        require(private_snapshot(CACHE)==report['private_journal'],'PRIVATE_FILES_UNCHANGED_AFTER_FINALIZATION')
        if report['capture'] is not None:
            require(report['private_journal']['files'][RAW_NAME]['sha256']==report['capture']['raw_sha256'],'FINAL_RAW_PREFIX_IDENTITY')
        report['all_public_pins_unchanged_after']=True;resources(plan)
        require(time.monotonic()-started<30,'WHOLE_WALL')
    except Exception as error:
        report['passed']=False;report['final_check_failure']=failure(error)
        if report['failure'] is None:report['failure']=report['final_check_failure']
    report['elapsed_seconds']=time.monotonic()-started
    publication=final_publication(report,lambda amount:resources(plan,extra=amount))
    require(time.monotonic()-started<30,'FINAL_PUBLICATION_WALL');write_new(ROOT/RESULT,publication)
    print(json.dumps({'passed':json.loads(publication)['passed'],'result_sha256':digest(ROOT/RESULT)}))


class Manufactured(unittest.TestCase):
    @staticmethod
    def package(name='opaque.bin',payload=b'\xff\x00\x80',method=zipfile.ZIP_DEFLATED):
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,'w',compression=method) as archive:archive.writestr(name,payload)
        return stream.getvalue()

    def test_complete_opaque_index_crc_safe_names_and_expansion_bounds(self):
        payload=self.package();index=inspect_zip(payload)
        self.assertEqual(index['entries'][0]['uncompressed_sha256'],hashlib.sha256(b'\xff\x00\x80').hexdigest())
        self.assertTrue(index['all_members_CRC_and_EOF_verified']);self.assertEqual(index['member_text_decodes'],0)
        for name in ('../escape','/absolute','a\\b','a//b','a/./b','C:drive'):
            with self.assertRaises(ValueError):inspect_zip(self.package(name))
        with self.assertRaises(ValueError):inspect_zip(self.package(payload=b'x'*65537))
        stored=bytearray(self.package(payload=b'opaque',method=zipfile.ZIP_STORED));offset=30+len('opaque.bin')
        stored[offset]^=1
        with self.assertRaises((ValueError,zipfile.BadZipFile)):inspect_zip(bytes(stored))
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,'w') as archive:
            entry=zipfile.ZipInfo('link');entry.create_system=3;entry.external_attr=(stat.S_IFLNK|0o777)<<16
            archive.writestr(entry,b'target')
        with self.assertRaises(ValueError):inspect_zip(stream.getvalue())

    def test_checksum_gate_precedes_every_member_access(self):
        payload=self.package();spec={'expected_bytes':len(payload),'MD5':hashlib.md5(payload).hexdigest()}
        self.assertEqual(audit_archive(payload,spec)['package_sha256'],hashlib.sha256(payload).hexdigest())
        called=[]
        def forbidden(_):called.append(True);raise AssertionError('MEMBER_ACCESS')
        with self.assertRaises(ValueError):audit_archive(payload,{**spec,'MD5':'0'*32},indexer=forbidden)
        self.assertEqual(called,[])

    @staticmethod
    def response(payload,*,status=200,url=URL,close_error=False):
        class Response(io.BytesIO):
            headers={'Content-Type':'application/zip','Content-Encoding':'identity'}
            def geturl(self):return url
            def close(self):
                super().close()
                if close_error:raise OSError('synthetic close')
        response=Response(payload);response.status=status;return response

    def test_one_request_sentinel_envelope_and_close_prefix_preservation(self):
        class Opener:
            def __init__(self,response):self.response=response;self.calls=0
            def open(self,request,timeout):
                self.calls+=1;assert request.full_url==URL and request.get_method()=='GET';return self.response
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);opener=Opener(self.response(b'x'*7951))
            record=capture(root/'raw',opener=opener)
            self.assertEqual((opener.calls,len((root/'raw').read_bytes())),(1,7950))
            self.assertIsNotNone(record['failure']);self.assertFalse(record['eof'])
            bad=capture(root/'bad',opener=Opener(self.response(b'closed',status=302)))
            self.assertEqual((root/'bad').read_bytes(),b'');self.assertIsNotNone(bad['failure'])
            closed=capture(root/'close',opener=Opener(self.response(b'x'*7949,close_error=True)))
            self.assertTrue(closed['eof']);self.assertIsNotNone(closed['failure'])
            with self.assertRaises(FileExistsError):capture(root/'raw',opener=opener)

    def test_absolute_request_interrupt_retains_prefix_and_restores_alarm(self):
        class Response:
            status=200;headers={'Content-Type':'binary/octet-stream'}
            def __init__(self):self.reads=0
            def geturl(self):return URL
            def read(self,amount):
                self.reads+=1
                if self.reads==1:return b'prefix'
                signal.getsignal(signal.SIGALRM)(signal.SIGALRM,None)
            def close(self):pass
        class Opener:
            def open(self,*args,**kwargs):return Response()
        handler=signal.getsignal(signal.SIGALRM)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'raw';record=capture(path,opener=Opener())
            self.assertEqual(path.read_bytes(),b'prefix');self.assertEqual(record['failure']['type'],'TimeoutError')
        self.assertEqual(signal.getsignal(signal.SIGALRM),handler)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL)[0],0.)

    def test_dribble_timeout_reactivates_outer_deadline_before_blocking_close(self):
        for block_close in (False,True):
            state={'now':0.,'due':30.,'outer_calls':0}
            def outer(*_):state['outer_calls']+=1;raise TimeoutError('OUTER_WHOLE')
            state['handler']=outer
            def gettimer(_):return (max(0.,state['due']-state['now']) if state['due'] else 0.,0.)
            def settimer(_,seconds,interval=0.):
                previous=gettimer(0);state['due']=state['now']+seconds if seconds else None;return previous
            def sethandler(_,handler):previous=state['handler'];state['handler']=handler;return previous
            class Response:
                status=200;headers={'Content-Type':'application/zip'}
                def geturl(self):return URL
                def read(self,amount):
                    state['now']=16.
                    if state['due'] and state['now']>=state['due']:state['handler'](signal.SIGALRM,None)
                    return b''
                def close(self):
                    state['restored_before_close']=state['handler'] is outer and state['due']==30.
                    if block_close:
                        state['now']=31.
                        if state['due'] and state['now']>=state['due']:state['handler'](signal.SIGALRM,None)
            class Opener:
                def open(self,*args,**kwargs):return Response()
            with tempfile.TemporaryDirectory() as folder, mock.patch.object(time,'monotonic',side_effect=lambda:state['now']), \
                    mock.patch.object(signal,'getsignal',side_effect=lambda _:state['handler']), \
                    mock.patch.object(signal,'signal',side_effect=sethandler), \
                    mock.patch.object(signal,'getitimer',side_effect=gettimer), mock.patch.object(signal,'setitimer',side_effect=settimer):
                record=capture(Path(folder)/'raw',opener=Opener())
            self.assertTrue(state['restored_before_close'])
            self.assertEqual(record['failure']['type'],'TimeoutError')
            self.assertEqual(state['outer_calls'],int(block_close))
            if not block_close:self.assertEqual(state['due'],30.)
            else:self.assertLessEqual(state['due'],state['now']+.0011)

    def test_private_snapshot_and_whole_index_publication_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder).resolve();path.chmod(0o700);write_new(path/RAW_NAME,b'prefix')
            snapshot=private_snapshot(path,expected_uid=os.getuid())
            self.assertEqual(snapshot['files'][RAW_NAME]['sha256'],hashlib.sha256(b'prefix').hexdigest())
            report={'schema':'fixture','passed':True,'failure':None,'ZIP_index':{'entries':['\x00'*256]*32},
                'protocol_sha256':'1'*64,'input_sha256':{},'approval_sha256':{},'metadata_contract_sha256':'2'*64,
                'capture':None,'private_journal':snapshot,'inventory_finalized':False,'all_public_pins_unchanged_after':True}
            payload=bounded_result(report);saved=json.loads(payload)
            self.assertFalse(saved['passed']);self.assertIsNone(saved['ZIP_index']);self.assertEqual(saved['failure']['code'],'RESULT_CAP')
            self.assertLessEqual(len(payload),12288)
            def failed_guard(_):raise ValueError('LATE_RESOURCE_FAILURE')
            report['ZIP_index']=None
            self.assertFalse(json.loads(final_publication(report,failed_guard))['passed'])


if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:unittest.main(argv=[sys.argv[0]])
    else:
        require(len(sys.argv)==2,'Frozen archive protocol SHA256 required.')
        run(sys.argv[1])
