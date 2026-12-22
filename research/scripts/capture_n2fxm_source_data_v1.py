"""Retain one manifest and one exact workbook; inspect opaque ZIP bytes only."""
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
SELF='scripts/capture_n2fxm_source_data_v1.py'
NOTE='docs/N2FXM_SOURCE_DATA_INTAKE_V1_PLAN.md'
PHASE='n2fxm_source_data_intake_v1'
POLICY='results/resource_budget_phase_v108.json'
POLICY_SHA='9f08c87bff0f450e91e4bb2fb3f3363900a467ecf0b481e634b50c895cc51e6d'
PLAN='models/n2fxm_source_data_intake_v1.json'
PEER='results/n2fxm_source_data_intake_prelaunch_review_v1.json'
RESULT='results/n2fxm_source_data_intake_v1.json'
FINDINGS='docs/N2FXM_SOURCE_DATA_INTAKE_V1_RESULT.md'
REVIEW='results/n2fxm_source_data_intake_saved_review_v1.json'
CLOSURE='results/n2fxm_source_data_intake_preservation_v1.json'
FILES=(SELF,NOTE,PLAN,PEER,RESULT,FINDINGS,REVIEW,CLOSURE)
INPUTS=(POLICY,SELF,NOTE)
CACHE=Path('/home/ubuntu/.cache/vhcell-n2fxm-source-data-intake-v1')
MANIFEST_URL='https://pmc-oa-opendata.s3.amazonaws.com/metadata/PMC10850064.1.json'
WORKBOOK_URL='https://pmc-oa-opendata.s3.amazonaws.com/PMC10850064.1/41467_2024_45168_MOESM6_ESM.xlsx'
MD5='ca66fb18807b2088b4c0cc48f909d980'
MEDIA='s3://pmc-oa-opendata/PMC10850064.1/41467_2024_45168_MOESM6_ESM.xlsx?md5='+MD5
SPECS=({'name':'manifest.json','URL':MANIFEST_URL,'cap':32768,'expected_bytes':None,'MIME':['application/json','application/octet-stream','binary/octet-stream']},
       {'name':'source_data.xlsx','URL':WORKBOOK_URL,'cap':90200,'expected_bytes':90199,'MIME':['application/vnd.openxmlformats-officedocument.spreadsheetml.sheet','application/zip','application/octet-stream','binary/octet-stream']})
LIMITS={'CPU_seconds':15,'request_seconds':10,'work_wall_seconds':25,'whole_wall_seconds':30,'RSS_bytes':268435456,
    'prelaunch_MemAvailable_bytes':7516192768,'live_MemAvailable_bytes':6442450944,'CPU_affinity':[0],'core_limit':0}



def require(condition,code):
    if not condition:raise ValueError(code)


def encoded(value):
    return (json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_json(payload):
    def unique(pairs):
        output={}
        for key,value in pairs:require(key not in output,'DUPLICATE_JSON_KEY');output[key]=value
        return output
    return json.loads(payload.decode('utf8'),object_pairs_hook=unique,
        parse_constant=lambda _:(_ for _ in ()).throw(ValueError('NONFINITE_JSON')))


def read(path):return parse_json(Path(path).read_bytes())


def failure(error):
    message=str(error)
    safe=0<len(message)<=100 and all(c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_' for c in message)
    return {'type':type(error).__name__,'code':message if safe else type(error).__name__,
        'detail_sha256':hashlib.sha256(message.encode('utf8',errors='replace')).hexdigest()}


def write_new(path,payload):
    descriptor=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
    with os.fdopen(descriptor,'wb') as stream:
        require(stream.write(payload)==len(payload),'SHORT_WRITE');stream.flush();os.fsync(stream.fileno())


def audit_manifest(payload):
    require(type(payload) is bytes and 0<len(payload)<=32768,'MANIFEST_BYTES')
    obj=parse_json(payload)
    identity={'pmcid':'PMC10850064','version':1,'doi':'10.1038/s41467-024-45168-4'}
    require(type(obj) is dict and all(key in obj and type(obj[key]) is type(value) and obj[key]==value
        for key,value in identity.items()),'MANIFEST_IDENTITY')
    media=obj.get('media_urls')
    require(type(media) is list and all(type(item) is str for item in media) and media.count(MEDIA)==1,'UNIQUE_WORKBOOK_URI')
    base=MEDIA.split('?',1)[0]
    require([item for item in media if item.split('?',1)[0].split('#',1)[0]==base]==[MEDIA],'CONFLICTING_WORKBOOK_URI')
    return {**identity,'workbook_media_uri':MEDIA,'workbook_manifest_MD5':MD5,'media_urls_count':len(media),
        'expected_size_origin':'separate_ROOT_metadata_preflight_not_manifest','license_inferred':False}


@contextlib.contextmanager
def request_deadline(started):
    """Open/read/close share ten seconds; restore the outer due time before cleanup."""
    previous_handler=signal.getsignal(signal.SIGALRM);anchor=time.monotonic()
    previous_timer=signal.getitimer(signal.ITIMER_REAL)
    outer_due=anchor+previous_timer[0] if previous_timer[0]>0 else None
    due=min(started+10,outer_due) if outer_due is not None else started+10
    def restore():
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,previous_handler)
        if outer_due is not None:signal.setitimer(signal.ITIMER_REAL,max(.001,outer_due-time.monotonic()),previous_timer[1])
    def expired(*_):
        restore()
        raise TimeoutError('ABSOLUTE_REQUEST_DEADLINE')
    signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,max(.001,due-time.monotonic()))
    try:yield due
    finally:restore()


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None


def capture_object(path,spec,opener=None):
    started=time.monotonic();response=None
    record={'name':spec['name'],'URL':spec['URL'],'attempted':False,'status':None,'response_headers':None,
        'final_URL_sha256':None,'final_URL_matches':False,'received_bytes':0,'raw_sha256':None,'eof':False,'failure':None}
    descriptor=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
    with os.fdopen(descriptor,'wb') as stream,request_deadline(started) as due:
        try:
            if opener is None:opener=urllib.request.build_opener(NoRedirect())
            request=urllib.request.Request(spec['URL'],headers={'Accept':spec['MIME'][0],'Accept-Encoding':'identity'})
            record['attempted']=True;response=opener.open(request,timeout=10)
            record['status']=response.status;final=response.geturl();require(type(final) is str,'FINAL_URL_TYPE')
            record['final_URL_sha256']=hashlib.sha256(final.encode()).hexdigest();record['final_URL_matches']=final==spec['URL']
            headers={name:response.headers.get(name) for name in ('Content-Type','Content-Encoding','Content-Length')}
            for name,cap in (('Content-Type',128),('Content-Encoding',32),('Content-Length',24)):
                value=headers[name]
                require(value is None or (type(value) is str and len(value.encode())<=cap),'HEADER_CAP')
                if hasattr(response.headers,'get_all'):require(len(response.headers.get_all(name,[]))<=1,'DUPLICATE_HEADER')
            record['response_headers']=headers
            require(type(response.status) is int and response.status==200 and record['final_URL_matches'],'HTTP_ENVELOPE')
            require((headers['Content-Type'] or '').split(';',1)[0].strip().lower() in spec['MIME'],'CONTENT_TYPE')
            require((headers['Content-Encoding'] or '').lower() in ('','identity'),'CONTENT_ENCODING')
            length=headers['Content-Length'];expected=spec['expected_bytes']
            require(length is None or (length.isascii() and length.isdecimal() and 0<=int(length)<=spec['cap']
                and (expected is None or int(length)==expected)),'CONTENT_LENGTH')
            while True:
                amount=min(4096,spec['cap']-record['received_bytes']);require(amount>0,'RETAINED_PREFIX_CAP')
                interrupted=None
                try:block=response.read(amount)
                except http.client.IncompleteRead as error:block=error.partial;interrupted=error
                require(type(block) is bytes and len(block)<=amount,'READ_BOUND')
                if block:
                    require(stream.write(block)==len(block),'SHORT_WRITE');stream.flush();os.fsync(stream.fileno())
                    record['received_bytes']+=len(block)
                if interrupted is not None:raise interrupted
                if not block:record['eof']=True;break
                if expected is not None:require(record['received_bytes']<=expected,'OVERSIZE_SENTINEL')
            require(record['received_bytes']>0 and (expected is None or record['received_bytes']==expected),'EXPECTED_SIZE')
            require(length is None or int(length)==record['received_bytes'],'OBSERVED_CONTENT_LENGTH')
        except Exception as error:
            if record['status'] is None and type(getattr(error,'code',None)) is int:record['status']=error.code;response=error
            record['failure']=failure(error)
        finally:
            if response is not None:
                try:response.close()
                except Exception as error:
                    if record['failure'] is None:record['failure']=failure(error)
    # Bind actual bytes even after an interrupted/short write. Never repair a prefix.
    actual=Path(path).read_bytes();require(len(actual)<=spec['cap'],'ACTUAL_PREFIX_CAP')
    record.update(received_bytes=len(actual),raw_sha256=hashlib.sha256(actual).hexdigest(),request_elapsed_seconds=time.monotonic()-started)
    if record['failure'] is None and (record['request_elapsed_seconds']>10 or time.monotonic()>due):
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
    require(type(payload) is bytes and 0<len(payload)<=90200,'ZIP_RAW_BOUND')
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        entries=archive.infolist();require(0<len(entries)<=128,'ZIP_ENTRY_COUNT')
        end_record=payload.rfind(b'PK\x05\x06');require(end_record>=0 and end_record+22<=len(payload),'ZIP_EOCD')
        _,disk,central_disk,here,total,central_bytes,central_offset,comment_bytes=struct.unpack_from('<4s4H2IH',payload,end_record)
        require(disk==central_disk==0 and here==total==len(entries) and central_offset==archive.start_dir
            and central_offset+central_bytes==end_record and end_record+22+comment_bytes==len(payload),'ZIP_DIRECTORY_LAYOUT')
        require(sum(info.file_size for info in entries)<=8388608,'ZIP_AGGREGATE_BOUND')
        physical=sorted(entries,key=lambda info:info.header_offset)
        require(physical[0].header_offset==0,'ZIP_PREPENDED_BYTES')
        next_offset={info.header_offset:(physical[i+1].header_offset if i+1<len(physical) else archive.start_dir)
            for i,info in enumerate(physical)}
        rows=[];names=set()
        for info in entries:
            name=safe_name(info);require(name not in names,'ZIP_DUPLICATE_NAME');names.add(name)
            require(info.compress_type in (0,8) and 0<=info.file_size<=2097152 and info.extract_version<45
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
    return {'schema':'n2fxm_opaque_zip_index_v1','package_bytes':len(payload),'package_sha256':hashlib.sha256(payload).hexdigest(),
        'entries':rows,'entry_count':len(rows),'expanded_bytes':sum(row['uncompressed_bytes'] for row in rows),
        'entries_sha256':hashlib.sha256(encoded(rows)).hexdigest(),'all_members_CRC_and_EOF_verified':True,'member_text_decodes':0,
        'extraction_calls':0,'source_execution_calls':0,'license_inferred':False,'worksheet_XML_decodes':0,'cell_values_accessed':False}



def audit_workbook(payload,spec=None,indexer=inspect_zip):
    if spec is None:spec={'expected_bytes':90199,'MD5':MD5}
    require(type(payload) is bytes and len(payload)==spec['expected_bytes']
        and hashlib.md5(payload).hexdigest()==spec['MD5'],'WORKBOOK_SIZE_MD5')
    return indexer(payload)


def inspect_sources(cache,getter=capture_object):
    report={'passed':False,'failure':None,'captures':[],'manifest_audit':None,'MD5_verified':False,'ZIP_index':None,'HTTP_calls':None}
    try:
        first=getter(cache/SPECS[0]['name'],SPECS[0]);report['captures'].append(first)
        report['HTTP_calls']=sum(int(row['attempted']) for row in report['captures'])
        require(first['failure'] is None and first['eof'],'MANIFEST_CAPTURE_FAILED')
        manifest=(cache/SPECS[0]['name']).read_bytes()
        require(hashlib.sha256(manifest).hexdigest()==first['raw_sha256'],'MANIFEST_CHANGED')
        report['manifest_audit']=audit_manifest(manifest)
        report['HTTP_calls']=None  # A getter that raises may already have attempted HTTP.
        second=getter(cache/SPECS[1]['name'],SPECS[1]);report['captures'].append(second)
        report['HTTP_calls']=sum(int(row['attempted']) for row in report['captures'])
        require(second['failure'] is None and second['eof'],'WORKBOOK_CAPTURE_FAILED')
        workbook=(cache/SPECS[1]['name']).read_bytes()
        require(hashlib.sha256(workbook).hexdigest()==second['raw_sha256'],'WORKBOOK_CHANGED')
        index=audit_workbook(workbook)
        report.update(passed=True,MD5_verified=True,ZIP_index=index)
    except Exception as error:report['passed']=False;report['failure']=failure(error)
    return report


def snapshot(cache,expected_uid=1000):
    directory=cache.lstat()
    require(stat.S_ISDIR(directory.st_mode) and not cache.is_symlink() and cache.resolve()==cache
        and directory.st_uid==expected_uid and stat.S_IMODE(directory.st_mode)==0o700,'PRIVATE_DIRECTORY')
    caps={'manifest.json':32768,'source_data.xlsx':90200,'inventory.json':65536}
    files={};allocated=max(directory.st_size,directory.st_blocks*512)
    for path in cache.iterdir():
        item=path.lstat()
        require(path.name in caps and stat.S_ISREG(item.st_mode) and item.st_nlink==1 and item.st_uid==expected_uid
            and stat.S_IMODE(item.st_mode)==0o600 and item.st_size<=caps[path.name],'PRIVATE_FILE')
        used=max(item.st_size,item.st_blocks*512);allocated+=used
        files[path.name]={'bytes':item.st_size,'sha256':sha(path),'allocated_bytes':used,'mode':0o600}
    require(allocated<=262144,'PRIVATE_ALLOCATION_CAP')
    return {'path':str(cache),'files':files,'logical_bytes':sum(row['bytes'] for row in files.values()),
        'allocated_bytes':allocated,'maximum_bytes':262144}


def bounded_result(report):
    payload=encoded(report)
    if len(payload)>14336:
        report={**report,'passed':False,'failure':{'code':'RESULT_CAP'},'ZIP_index':None,
            'complete_candidate_bytes':len(payload),'complete_candidate_sha256':hashlib.sha256(payload).hexdigest()}
        payload=encoded(report)
    require(len(payload)<=14336,'BOUNDED_FALSE_RESULT')
    return payload


def contracts():
    return {'schema':PHASE+'_contract','objects':list(SPECS),'manifest_identity':{
        'pmcid':'PMC10850064','version':1,'doi':'10.1038/s41467-024-45168-4','unique_media_uri':MEDIA},
        'workbook_MD5':MD5,'MD5_and_expected_size_before_member_access':True,'maximum_GET_calls':2,
        'stop_after_manifest_failure':True,'redirects_retries_fallbacks':0,'private_path':str(CACHE),
        'private_files':['manifest.json','source_data.xlsx','inventory.json'],'maximum_private_bytes':262144,
        'ZIP_maximum_entries':128,'ZIP_member_expansion_bytes':2097152,'ZIP_total_expansion_bytes':8388608,
        'ZIP_methods':[0,8],'index_scope':'All central-directory entries; bounded streaming CRC/EOF/SHA256; no extraction.',
        'member_text_decodes':0,'worksheet_XML_decodes':0,'cell_values_accessed':False,'license_inferred':False}


def profile_contract():
    return {'schema':PHASE,'limits':LIMITS,'contracts':contracts(),'phase_files':list(FILES),
        'maximum_complete_project_bytes':65536,'author_maximum_bytes':36864,'profiles_maximum_bytes':6144,
        'maximum_result_bytes':14336,'findings_and_review_maximum_bytes':4096,'closure_maximum_bytes':4096,
        'new_private_bytes':262144,'result_path':RESULT,'peer_path':PEER}


def verify_map(mapping):
    require(type(mapping) is dict,'PIN_MAP')
    for name,checksum in mapping.items():
        path=ROOT/name
        require(type(name) is str and not Path(name).is_absolute() and '..' not in Path(name).parts
            and path.resolve()==path and not path.is_symlink() and path.is_file()
            and type(checksum) is str and len(checksum)==64 and all(c in '0123456789abcdef' for c in checksum)
            and sha(path)==checksum,'PUBLIC_PIN')


def authenticate(plan,protocol_sha=None,peer_sha=None):
    require(type(plan) is dict and plan.get('status')=='FROZEN'
        and all(encoded(plan.get(key))==encoded(value) for key,value in profile_contract().items())
        and type(plan.get('input_sha256')) is dict and set(plan['input_sha256'])==set(INPUTS)
        and plan['input_sha256'].get(POLICY)==POLICY_SHA,'FROZEN_PLAN')
    verify_map(plan['input_sha256'])
    if protocol_sha is not None:
        verify_map({PLAN:protocol_sha,PEER:peer_sha});peer=read(ROOT/PEER)
        require(peer.get('passed') is True and peer.get('protocol_sha256')==protocol_sha
            and peer.get('producer_sha256')==plan['input_sha256'][SELF],'PEER_BINDING')


def resources(plan,extra=0,prelaunch=False):
    policy=read(ROOT/POLICY)
    def size(names):return sum((ROOT/name).stat().st_size for name in names if (ROOT/name).is_file())
    require(size(FILES)+extra<=65536 and size((SELF,NOTE))<=36864 and size((PLAN,PEER))<=6144
        and size((RESULT,))+extra<=14336 and size((FINDINGS,REVIEW))<=4096 and size((CLOSURE,))<=4096,'PHASE_PARTITIONS')
    remaining=sum(row['remaining_bytes'] for row in policy['open_phases'].values())+policy['reserved_future_output_bytes']
    remaining+=sum(policy['new_private_caches'].values())
    memory=next(int(row.split()[1])*1024 for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:'))
    usage=resource.getrusage(resource.RUSAGE_SELF)
    require(PHASE in policy['open_phases'] and policy['project_upper_bound_after_remaining']<policy['maximum_project_path_visible_bytes']
        and policy['filesystem_free_lower_bound_after_all_reserves']>=policy['minimum_filesystem_free_bytes']
        and shutil.disk_usage(ROOT).free-remaining-extra>=policy['minimum_filesystem_free_bytes']
        and memory>=LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes']
        and usage.ru_maxrss*1024<=LIMITS['RSS_bytes'] and usage.ru_utime+usage.ru_stime<15,'RESOURCE_ENVELOPE')


def main(protocol_sha,peer_sha):
    started=time.monotonic();os.umask(0o077);os.sched_setaffinity(0,{0})
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(15,15))
    def expired(*_):raise TimeoutError('WORK_OR_WHOLE_DEADLINE')
    signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,max(.001,started+25-time.monotonic()))
    verify_map({PLAN:protocol_sha,PEER:peer_sha});plan=read(ROOT/PLAN);authenticate(plan,protocol_sha,peer_sha)
    require(os.getuid()==1000 and not CACHE.exists() and not CACHE.is_symlink()
        and not (ROOT/RESULT).exists() and not (ROOT/RESULT).is_symlink(),'FRESH_OWNED_OUTPUTS')
    resources(plan,prelaunch=True);CACHE.mkdir(mode=0o700)
    report={'schema':PHASE+'_result','passed':False,'failure':None,'protocol_sha256':protocol_sha,'peer_sha256':peer_sha,
        'input_sha256':plan['input_sha256'],'private_journal':None,'inventory_finalized':False,
        'all_public_pins_unchanged_after':False,'all_private_files_unchanged_after':False,
        'member_text_decodes':0,'worksheet_XML_decodes':0,'cell_values_accessed':False,'extraction_calls':0,
        'source_execution_calls':0,'calibration_adopted':False,'license_inferred':False,
        'captures':[],'manifest_audit':None,'ZIP_index':None,'MD5_verified':False,'HTTP_calls':None}
    try:report.update(inspect_sources(CACHE))
    except Exception as error:report['passed']=False;report['failure']=failure(error)
    # Only the remainder of the original30s budget is available for publication.
    signal.setitimer(signal.ITIMER_REAL,max(.001,min(5,started+30-time.monotonic())))
    if report['ZIP_index'] is not None:
        report['ZIP_index_sha256']=hashlib.sha256(encoded(report['ZIP_index'])).hexdigest()
        report['ZIP_index_bytes']=len(encoded(report['ZIP_index']))
    try:
        inventory={key:report[key] for key in ('passed','failure','protocol_sha256','input_sha256','captures','manifest_audit','MD5_verified','ZIP_index')}
        inventory['schema']=PHASE+'_inventory';payload=encoded(inventory);require(len(payload)<=65536,'INVENTORY_CAP')
        write_new(CACHE/'inventory.json',payload);report['private_journal']=snapshot(CACHE);report['inventory_finalized']=True
    except Exception as error:
        report['passed']=False;report['private_inventory_failure']=failure(error)
        if report['failure'] is None:report['failure']=report['private_inventory_failure']
        try:report['private_journal']=snapshot(CACHE)
        except Exception as snapshot_error:report['private_snapshot_failure']=failure(snapshot_error)
    # Attempt these checks for successful and failed capture/index outcomes alike.
    try:
        authenticate(plan,protocol_sha,peer_sha)
        require(snapshot(CACHE)==report['private_journal'],'PRIVATE_FILES_CHANGED')
        for row in report['captures']:
            actual=report['private_journal']['files'][row['name']]
            require(actual['bytes']==row['received_bytes'] and actual['sha256']==row['raw_sha256'],'CAPTURE_PREFIX_CHANGED')
        report['all_public_pins_unchanged_after']=True;report['all_private_files_unchanged_after']=True
        resources(plan);require(time.monotonic()-started<30,'WHOLE_WALL')
    except Exception as error:
        report['passed']=False;report['final_check_failure']=failure(error)
        if report['failure'] is None:report['failure']=report['final_check_failure']
    report['elapsed_seconds']=time.monotonic()-started
    publication=bounded_result(report)
    try:resources(plan,len(publication))
    except Exception as error:
        report['passed']=False;report['final_publication_failure']=failure(error)
        if report['failure'] is None:report['failure']=report['final_publication_failure']
        publication=bounded_result(report)
    require(time.monotonic()-started<30,'FINAL_PUBLICATION_WALL');write_new(ROOT/RESULT,publication)
    print(json.dumps({'passed':json.loads(publication)['passed'],'result_sha256':sha(ROOT/RESULT)}))


class Manufactured(unittest.TestCase):
    def package(self,name='opaque.bin',payload=b'opaque\xff\x00',method=zipfile.ZIP_DEFLATED):
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,'w',method) as archive:archive.writestr(name,payload)
        return stream.getvalue()

    def test_typed_manifest_and_unique_exact_link(self):
        self.assertEqual(len(POLICY_SHA),64)
        value={'pmcid':'PMC10850064','version':1,'doi':'10.1038/s41467-024-45168-4','media_urls':[MEDIA]}
        self.assertEqual(audit_manifest(encoded(value))['workbook_media_uri'],MEDIA)
        for changed in ({**value,'version':True},{**value,'doi':'wrong'},{**value,'media_urls':[MEDIA,MEDIA]},
                {**value,'media_urls':[MEDIA,MEDIA.split('?')[0]+'?md5=wrong']}):
            with self.assertRaises(ValueError):audit_manifest(encoded(changed))
        with self.assertRaises(ValueError):parse_json(b'{"a":1,"a":2}')

    def test_md5_before_all_opaque_member_access(self):
        payload=self.package();spec={'expected_bytes':len(payload),'MD5':hashlib.md5(payload).hexdigest()}
        index=audit_workbook(payload,spec)
        self.assertEqual(index['entries'][0]['uncompressed_sha256'],hashlib.sha256(b'opaque\xff\x00').hexdigest())
        denied=mock.Mock(side_effect=AssertionError('INDEX_MUST_STAY_CLOSED'))
        with self.assertRaises(ValueError):audit_workbook(payload,{**spec,'MD5':'0'*32},denied)
        denied.assert_not_called()
        for name in ('../escape','/absolute','a\\b'):
            with self.assertRaises(ValueError):inspect_zip(self.package(name))
        damaged=bytearray(self.package(method=zipfile.ZIP_STORED));offset=30+len('opaque.bin');damaged[offset]^=1
        with self.assertRaises(ValueError):inspect_zip(bytes(damaged))
        with self.assertRaises(ValueError):inspect_zip(payload+b'junk')
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,'w') as archive:
            for i in range(129):archive.writestr(str(i),b'')
        with self.assertRaises(ValueError):inspect_zip(stream.getvalue())
        with self.assertRaises(ValueError):inspect_zip(self.package(payload=b'x'*(2097152+1)))

    def test_capture_retains_failure_prefix_and_no_retry(self):
        class Response:
            status=200
            headers={'Content-Type':'binary/octet-stream','Content-Length':'4'}
            def __init__(self,payload,closing=False):self.stream=io.BytesIO(payload);self.closing=closing
            def geturl(self):return 'https://example.invalid/fixed'
            def read(self,n):return self.stream.read(n)
            def close(self):
                if self.closing:raise OSError('CLOSE_FAILED')
        spec={'name':'fixture','URL':'https://example.invalid/fixed','cap':5,'expected_bytes':4,'MIME':['binary/octet-stream']}
        with tempfile.TemporaryDirectory() as folder:
            opener=mock.Mock();opener.open.return_value=Response(b'abcd')
            good=capture_object(Path(folder)/'good',spec,opener)
            self.assertIsNone(good['failure']);self.assertTrue(good['eof']);opener.open.assert_called_once()
            opener.open.return_value=Response(b'abcde')
            bad=capture_object(Path(folder)/'bad',spec,opener)
            self.assertEqual((Path(folder)/'bad').read_bytes(),b'abcde');self.assertIsNotNone(bad['failure'])
            opener.open.return_value=Response(b'abcd',closing=True)
            self.assertIsNotNone(capture_object(Path(folder)/'close',spec,opener)['failure'])
            exact=Response(b'x'*32768);exact.headers={'Content-Type':'binary/octet-stream','Content-Length':'32768'}
            exact.read=mock.Mock(wraps=exact.read);opener.open.return_value=exact
            capped=capture_object(Path(folder)/'exact_cap',{**spec,'cap':32768,'expected_bytes':None},opener)
            self.assertEqual(capped['received_bytes'],32768);self.assertFalse(capped['eof'])
            self.assertEqual(capped['failure']['code'],'RETAINED_PREFIX_CAP');self.assertEqual(exact.read.call_count,8)

    def test_manifest_failure_never_requests_workbook(self):
        with tempfile.TemporaryDirectory() as folder:
            getter=mock.Mock(return_value={'failure':{'code':'manufactured'},'eof':False,'attempted':True})
            report=inspect_sources(Path(folder),getter)
            getter.assert_called_once();self.assertFalse(report['passed']);self.assertEqual(len(report['captures']),1)
            getter=mock.Mock(side_effect=OSError('GETTER_AFTER_ATTEMPT'))
            failed=inspect_sources(Path(folder),getter)
            getter.assert_called_once();self.assertIsNone(failed['HTTP_calls']);self.assertFalse(failed['passed'])

    def test_request_restores_outer_due_before_close(self):
        clock=[0.0];handlers=[object()];timers=[(25.0,0.0)];original=handlers[0]
        def set_timer(_,seconds,interval=0):timers[0]=(seconds,interval)
        def set_handler(_,handler):handlers[0]=handler
        with mock.patch('time.monotonic',side_effect=lambda:clock[0]),mock.patch('signal.getsignal',side_effect=lambda _:handlers[0]),\
                mock.patch('signal.getitimer',side_effect=lambda _:timers[0]),mock.patch('signal.signal',side_effect=set_handler),\
                mock.patch('signal.setitimer',side_effect=set_timer):
            with request_deadline(0.0):
                expired=handlers[0];clock[0]=11
                with self.assertRaises(TimeoutError):expired()
                self.assertIs(handlers[0],original);self.assertEqual(timers[0][0],14)
            self.assertIs(handlers[0],original);self.assertEqual(timers[0][0],14)

    def test_modes_and_whole_index_false_publication(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder).resolve();path.chmod(0o700);write_new(path/'manifest.json',b'prefix')
            snap=snapshot(path,os.getuid());self.assertEqual(snap['files']['manifest.json']['bytes'],6)
            (path/'manifest.json').chmod(0o644)
            with self.assertRaises(ValueError):snapshot(path,os.getuid())
        report={'passed':True,'failure':None,'ZIP_index':{'entries':['\x00'*256]*128}}
        saved=json.loads(bounded_result(report))
        self.assertFalse(saved['passed']);self.assertIsNone(saved['ZIP_index']);self.assertEqual(saved['failure']['code'],'RESULT_CAP')


if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:unittest.main(argv=[sys.argv[0]])
    else:main(*sys.argv[1:])
