"""One sealed STORED wrapper read in RAM; inner member contents remain closed."""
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
import zipfile
import zlib


ROOT=Path(__file__).resolve().parents[1]
PHASE='bouhaddou2018_corrected_code_nested_directory_v1'
SELF='scripts/inspect_bouhaddou2018_corrected_code_nested_directory_v1.py'
AUTHOR_FILES=(SELF,'tests/test_bouhaddou2018_corrected_code_nested_directory_v1.py',
    'docs/BOUHADDOU2018_CORRECTED_CODE_NESTED_DIRECTORY_V1_PLAN.md')
AUDITOR='code_history/review_bouhaddou2018_corrected_code_nested_directory_v1.py'
AUDITOR_TEST='tests/test_bouhaddou2018_corrected_code_nested_directory_review_v1.py'
SAVED_REVIEW='results/bouhaddou2018_corrected_code_nested_directory_independent_v1.json'
ROOT_PRODUCER='code_history/review_bouhaddou2018_corrected_code_nested_directory_root_v1.py'
DRAFT='models/bouhaddou2018_corrected_code_nested_directory_draft_v1.json'
FINAL='models/bouhaddou2018_corrected_code_nested_directory_v1.json'
PEER_REVIEW='results/bouhaddou2018_corrected_code_nested_directory_prelaunch_v1.json'
ROOT_REVIEW='results/bouhaddou2018_corrected_code_nested_directory_root_v1.json'
RESULT='results/bouhaddou2018_corrected_code_nested_directory_v1.json'
FINDINGS='docs/BOUHADDOU2018_CORRECTED_CODE_NESTED_DIRECTORY_V1_FINDINGS.md'
CLOSURE='results/bouhaddou2018_corrected_code_nested_directory_preservation_v1.json'
LOG='runs/bouhaddou2018_corrected_code_nested_directory_v1.log'
EXIT='runs/bouhaddou2018_corrected_code_nested_directory_v1_exit.json'
PHASE_FILES=(*AUTHOR_FILES,AUDITOR,AUDITOR_TEST,SAVED_REVIEW,ROOT_PRODUCER,DRAFT,FINAL,
    PEER_REVIEW,ROOT_REVIEW,RESULT,FINDINGS,CLOSURE,LOG,EXIT)
POLICY='results/resource_budget_phase_v136.json'
POLICY_SHA='1d4484e6c53d7f0469fafa68ffa0932a9e9a77138ccc867f4ae04264c1f2d68d'
OLD_INDEX='results/bouhaddou2018_construction_archive_index_v1.json'
OLD_INDEX_SHA='97a10335ea1dfe8470bf28d00ba25852befe03ec6afbe894acdb5c7cbf4e88cf'
OLD_ARCHIVE_SHA='bb949cd693f744e6472e84143ff7e141a6b0f6e66d897fe40fcfe9ac43621524'
OLD_ROWS_SHA='4fae096279ac86ae7fb6b8dc519e53275a5a208b5165dc5570f6d47d4e058f71'
SOURCE_HELPER='scripts/inspect_bouhaddou2018_corrected_code_directory_v2.py'
SOURCE_HELPER_SHA='dc45038cee53c4014253a8a29231bc66d65087d518fffbbd445dea96acc55cd9'
SOURCE_FUNCTIONS=('acquire','project_archive','qualify_old_index')
PARENT_PUBLIC=('models/bouhaddou2018_corrected_code_directory_v2.json', 'results/bouhaddou2018_corrected_code_directory_v2.json', 'results/bouhaddou2018_corrected_code_directory_independent_v2.json', 'results/bouhaddou2018_corrected_code_directory_preservation_v2.json')
PARENT_SHA=('70a0dfc65425f17f239e3d6082d6fd29d84761a389fb8c1ae0f309d49e0a0966', '061b1c27c41eba04ebe3ced616a5d903cab47c4994b8513cf21dd0e34744d374', '7ee2824cd057c66353c6e61fb063f8a156cfbd31a00a48d496f6b60c6cef18ff', 'a891012e06b1b6a38ad5bf41417158287aa82e0c67caf8f75aff39b17c3332e2')
FIXED_PINS={POLICY:POLICY_SHA,OLD_INDEX:OLD_INDEX_SHA,SOURCE_HELPER:SOURCE_HELPER_SHA,**dict(zip(PARENT_PUBLIC,PARENT_SHA))}
INPUTS=(*FIXED_PINS,*AUTHOR_FILES,AUDITOR,AUDITOR_TEST,ROOT_PRODUCER)
URL='https://journals.plos.org/ploscompbiol/article/file?type=supplementary&id=10.1371/journal.pcbi.1006189.s001'
CORRECTION_URL='https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1006189'
REDIRECT_HOST='corpus-prod.f505aadad1e46610c8f8563037eb3c4b.r2.cloudflarestorage.com'
OLD_FIELDS=('path','compressed_bytes','uncompressed_bytes','CRC32','method')
ROW_FIELDS=(*OLD_FIELDS,'create_version','create_system','extract_version','reserved','flag_bits',
    'dos_time','dos_date','disk_start','internal_attr','external_attr','header_offset','is_directory',
    'raw_name','extra','comment')
PARTITION={'author': 65536, 'independent_including_receipt': 65536, 'root': 32768, 'profiles': 24576, 'complete_result': 262144, 'findings': 16384, 'closure': 8192, 'log_exit': 8192, 'unassigned': 40960}
LIMITS={'CPU_seconds':30,'acquisition_seconds':15,'work_wall_seconds':35,'whole_wall_seconds':45,
    'RSS_bytes':268435456,'CPU_affinity':[0],'core_limit':0,
    'prelaunch_MemAvailable_bytes':7516192768,'live_MemAvailable_bytes':6442450944}
MAX_BODY=16777216
MAX_CENTRAL=1048576
MAX_ENTRIES=512
MAX_RESULT=262144

OUTER_REQUIRED={'bytes': 2875487, 'sha256': 'bc262f708a3b0e25947ef6e0c97b64a767e0eac2d7ea333009da5246fad1510f', 'entry_count': 1, 'central_offset': 2875404, 'central_bytes': 61, 'eocd_offset': 2875465}
CONTAINER_REQUIRED={'path': 'S1 Code (2).zip', 'method': 0, 'flag_bits': 0, 'CRC32': '336621e2', 'compressed_bytes': 2875359, 'uncompressed_bytes': 2875359, 'header_offset': 0, 'raw_name_bytes': 15, 'raw_name_sha256': 'aa87693f7c11d1e55492564fd7262fb7877948077c268087d4634f7e85b594fd', 'central_extra_bytes': 0, 'central_comment_bytes': 0, 'local_extra_bytes': 0, 'data_offset': 45, 'data_end': 2875404}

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


def load_source_api(plan):
    """Load code only after its exact direct pin; retain three named functions."""
    before=identity(SOURCE_HELPER)
    need(before['sha256']==SOURCE_HELPER_SHA==plan['input_sha256'][SOURCE_HELPER],'SOURCE_HELPER_SHA')
    namespace=runpy.run_path(str(ROOT/SOURCE_HELPER),run_name='held_nested_transport_and_directory')
    need(identity(SOURCE_HELPER)==before and all(callable(namespace.get(name)) for name in SOURCE_FUNCTIONS),
        'SOURCE_HELPER_UNCHANGED')
    return {name:namespace[name] for name in SOURCE_FUNCTIONS}


def project_nested_bound(payload,index,project_archive,*,outer_required,container_required,progress=None,
                         expected_entry=None):
    """Explicit synthetic bounds seam; production supplies the sealed constants.

    Only the selected STORED wrapper is opened. Every inner file stays opaque.
    Complete returned blocks are counted before any subsequent validation.
    """
    need(type(payload) is bytes and len(payload)==outer_required['bytes']
        and sha(payload)==outer_required['sha256'],'SEALED_OUTER_IDENTITY')
    outside=project_archive(payload,index);archive=outside['archive']
    need(all(archive.get(key)==value for key,value in outer_required.items())
        and archive['comment']==blob(b'') and len(outside['directory'])==1,'EXACT_OUTER_ENVELOPE')
    row=outside['directory'][0];wanted=container_required
    if expected_entry is not None:
        need(encoded(row)==encoded(expected_entry),'PARENT_OUTER_FULL20_MATCH')
    need(set(row)==set(ROW_FIELDS) and all(row.get(key)==wanted[key] for key in
        ('path','method','flag_bits','CRC32','compressed_bytes','uncompressed_bytes','header_offset'))
        and row['raw_name']=={'bytes':wanted['raw_name_bytes'],'sha256':wanted['raw_name_sha256']}
        and row['extra']==blob(b'') and row['comment']==blob(b'')
        and wanted['central_extra_bytes']==wanted['central_comment_bytes']==0
        and row['method']==row['flag_bits']==row['header_offset']==0,'EXACT_STORED_CONTAINER')
    need(len(payload)>=30,'LOCAL_FIXED_HEADER_BOUND')
    local=struct.unpack_from('<4s5H3I2H',payload,0)
    need(local[:9]==(b'PK\x03\x04',row['extract_version']|(row['reserved']<<8),row['flag_bits'],row['method'],
        row['dos_time'],row['dos_date'],int(row['CRC32'],16),row['compressed_bytes'],row['uncompressed_bytes']),
        'LOCAL_CENTRAL_FACTS')
    name_width,extra_width=local[9:];start=30+name_width+extra_width;end=start+row['compressed_bytes']
    need(name_width==wanted['raw_name_bytes'] and extra_width==wanted['local_extra_bytes']==0
        and start==wanted['data_offset'] and end==wanted['data_end']==archive['central_offset']
        and start<=end<=len(payload) and payload[30:30+name_width]==wanted['path'].encode('ascii')
        and blob(payload[30:30+name_width])==row['raw_name'],'EXACT_LOCAL_NAME_AND_SPAN')
    receipt={} if progress is None else progress
    receipt.update(selected_container_reads=0,selected_container_returned_bytes=0,
        selected_container_returned_sha256=sha(b''))
    blocks=[];count=0;digest=hashlib.sha256();crc=0
    with zipfile.ZipFile(io.BytesIO(payload)) as package:
        entries=package.infolist();need(len(entries)==1,'ONE_SELECTED_CONTAINER')
        with package.open(entries[0],'r') as member:
            receipt['selected_container_reads']=1
            while count<=row['uncompressed_bytes']:
                width=min(65536,row['uncompressed_bytes']+1-count);block=member.read(width)
                need(type(block) is bytes and len(block)<=width,'SELECTED_READ_BOUND')
                if not block:break
                blocks.append(block);count+=len(block);digest.update(block);crc=zlib.crc32(block,crc)
                receipt.update(selected_container_returned_bytes=count,selected_container_returned_sha256=digest.hexdigest())
            need(not block and count==row['uncompressed_bytes'],'SELECTED_SIZE_AND_EOF')
    need(format(crc&0xffffffff,'08x')==row['CRC32'],'SELECTED_FULL_CRC32')
    inner=b''.join(blocks);need(len(inner)==count and sha(inner)==digest.hexdigest(),'SELECTED_RETURNED_BYTES')
    inside=project_archive(inner,index)
    return {'schema':PHASE+'_projection','outer':archive,'selected_container':{
        'directory_entry':row,'bytes':count,'sha256':digest.hexdigest(),'data_offset':start,'data_end':end,
        'local_header_verified':True,'CRC32_verified':True},'inner_projection':inside}


def project_nested(payload,index,api,progress,*,expected_entry):
    api['qualify_old_index'](index)
    return project_nested_bound(payload,index,api['project_archive'],outer_required=OUTER_REQUIRED,
        container_required=CONTAINER_REQUIRED,progress=progress,expected_entry=expected_entry)


def qualify_parent(final,source,envelope,closure):
    """Qualify only sealed public success/packaging metadata before new GET."""
    need(final.get('schema')=='bouhaddou2018_corrected_code_directory_v2_plan'
        and final.get('status')=='FROZEN','PARENT_FINAL')
    need(source.get('schema')=='bouhaddou2018_corrected_code_directory_v2_result'
        and source.get('passed') is True and source.get('failure') is None
        and source.get('protocol_sha256')==PARENT_SHA[0] and source.get('independent_receipt_sha256')==PARENT_SHA[2]
        and source.get('complete_projection_published') is source.get('all_public_pins_unchanged_after') is True
        and set(source['preservation_checks'])=={'public','resources','whole_wall'}
        and all(value is True for value in source['preservation_checks'].values()),'PARENT_SOURCE_SUCCESS')
    projection=source['projection'];outside=projection['archive'];rows=projection['directory']
    need(all(outside.get(key)==value for key,value in OUTER_REQUIRED.items())
        and outside.get('comment')==blob(b'') and len(rows)==1 and set(rows[0])==set(ROW_FIELDS),'PARENT_EXACT_OUTER')
    row=rows[0]
    need(all(row.get(key)==CONTAINER_REQUIRED[key] for key in
        ('path','method','flag_bits','CRC32','compressed_bytes','uncompressed_bytes','header_offset'))
        and row['raw_name']=={'bytes':15,'sha256':CONTAINER_REQUIRED['raw_name_sha256']}
        and row['extra']==row['comment']==blob(b''),'PARENT_SELECTED_CONTAINER')
    need(envelope.get('schema')=='bouhaddou2018_corrected_code_directory_v2_independent'
        and envelope.get('passed') is True and envelope.get('protocol_sha256')==PARENT_SHA[0]
        and envelope['proof'].get('passed') is envelope['proof'].get('complete_projection_equal') is True
        and envelope['proof'].get('whole_bytes')==OUTER_REQUIRED['bytes']
        and envelope['proof'].get('whole_sha256')==OUTER_REQUIRED['sha256'],'PARENT_INDEPENDENT_SUCCESS')
    need(closure.get('schema')=='bouhaddou2018_corrected_code_directory_preservation_v2'
        and closure.get('protocol_sha256')==PARENT_SHA[0] and closure.get('source_sha256')==PARENT_SHA[1]
        and closure.get('independent_audit_sha256')==PARENT_SHA[2]
        and all(closure.get(key) is True for key in ('preservation_passed','source_stage_passed',
            'independent_audit_passed','external_monitor_passed'))
        and all(closure.get(key) is False for key in ('inner_container_opened','inner_directory_inspected',
            'code_content_or_semantic_equivalence_assessed'))
        and closure.get('outer_archive_sha256')==OUTER_REQUIRED['sha256']
        and type(closure.get('acquisition_body_bytes')) is int and closure['acquisition_body_bytes']==OUTER_REQUIRED['bytes']
        and type(closure.get('future_writes')) is int and closure['future_writes']==0,'PARENT_PRESERVATION')
    return {'public_sha256':dict(zip(PARENT_PUBLIC,PARENT_SHA)),'preservation_passed':True,
        'inner_directory_previously_inspected':False,'directory_entry':row}


PROTOCOL={'method':'fresh SHA-held acquire; one exact STORED container in RAM; directory-only inner projection',
    'acquisition_URL':URL,'maximum_HTTP_requests':2,'maximum_redirects':1,'retries':0,
    'maximum_body_bytes':MAX_BODY,'maximum_inner_entries':MAX_ENTRIES,'maximum_inner_central_bytes':MAX_CENTRAL,
    'maximum_container_depth':1,'member_decompressions':0,'inner_member_reads':0,
    'transport_rule':'unchanged held Source2 six-key SigV4 shape/redaction; not MAC/current validity; no HEAD URL reuse',
    'legacy_redirect_path_rule_query_clause_superseded':True}


def contracts():
    return {'schema':PHASE+'_metadata_contract','phase':PHASE,'protocol':PROTOCOL,'limits':LIMITS,
        'phase_files':list(PHASE_FILES),'partition':PARTITION,'source_helper':{
            'path':SOURCE_HELPER,'sha256':SOURCE_HELPER_SHA,'named_functions':list(SOURCE_FUNCTIONS)},
        'parent_public':dict(zip(PARENT_PUBLIC,PARENT_SHA)),'sealed_outer':OUTER_REQUIRED,
        'selected_container':CONTAINER_REQUIRED,'maximum_container_depth':1,'inner_member_reads':0,
        'inner_projection_schema':'bouhaddou2018_corrected_code_directory_projection_v1',
        'composite_projection_keys':['schema','outer','selected_container','inner_projection'],
        'old_index':{'path':OLD_INDEX,'sha256':OLD_INDEX_SHA,'entries':79,'archive_bytes':2605104,
            'archive_sha256':OLD_ARCHIVE_SHA,'five_field_rows_sha256':OLD_ROWS_SHA,'five_field_rows_framing':'compact sorted ASCII WITHOUT LF'},
        'canonical_framing':'sorted compact ASCII JSON with LF','old_entry_keys':list(OLD_FIELDS),
        'directory_row_keys':list(ROW_FIELDS),'maximum_result_bytes':MAX_RESULT,
        'maximum_independent_receipt_bytes':8192,'new_private_bytes':0,'model_calls':0,
        'inner_member_contents_decoded':False,'inner_member_LFH_or_CRC_content_validation':False,
        'old_main_or_resources_called':False,'held_globals_mutated':False}


def profile_contract():
    return {'schema':PHASE+'_plan','phase':PHASE,'metadata_contract_sha256':sha(encoded(contracts())),
        'protocol':PROTOCOL,'limits':LIMITS,'phase_files':list(PHASE_FILES),
        'maximum_complete_bytes':524288,'maximum_author_bytes':65536,
        'maximum_independent_including_receipt_bytes':65536,'maximum_root_bytes':32768,
        'maximum_profiles_bytes':24576,'maximum_result_bytes':262144,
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
    groups=((AUTHOR_FILES,65536),((AUDITOR,AUDITOR_TEST,SAVED_REVIEW),65536),((ROOT_PRODUCER,),32768),
        ((DRAFT,FINAL,PEER_REVIEW,ROOT_REVIEW),24576),((RESULT,),262144),((FINDINGS,),16384),
        ((CLOSURE,),8192),((LOG,EXIT),8192))
    for names,cap in groups:
        need(sum(present.get(name,0) for name in names)+(extra if target in names else 0)<=cap,'COMPONENT_PENDING_CAP')
    need(sum(present.values())+extra<=524288,'WHOLE_PENDING_CAP')


def resources(plan,extra=0,pre=False,baseline=None,scan=True):
    need(identity(POLICY)['sha256']==POLICY_SHA,'P136_POLICY_SHA')
    policy=read(POLICY);present=phase_inventory();component_pending(present,None,extra)
    scope=policy[PHASE+'_scope']
    need(scope['maximum_complete_bytes']==524288 and scope['phase_files']==list(PHASE_FILES)
        and scope['partition']==PARTITION,'EXACT_P136_CURRENT_PHASE')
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
        and os.sched_getaffinity(0)=={0},'P136_FULL_RESERVE_RESOURCE_GUARD')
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
        'preservation_checks','final_check_failure','elapsed_seconds','selected_container_progress',
        'selected_container_reads','container_depth','inner_member_reads','member_decompressions',
        'model_calls','new_private_bytes','archive_retained','inner_member_contents_decoded',
        'inner_member_LFH_or_CRC_content_validation')
    small={key:report[key] for key in keep if key in report}
    small.update(passed=False,failure={'code':'RESULT_CAP'},pre_publication_failure=report.get('failure'),
        candidate_bytes=len(candidate),candidate_sha256=sha(candidate),complete_projection_published=False)
    body=encoded(small);need(len(body)<=MAX_RESULT,'FALSE_RESULT_CAP');return body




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


def qualify_proof(proof,projection,body):
    need(type(proof) is dict and type(proof.get('passed')) is bool,'INDEPENDENT_PROOF_TYPE')
    if not proof['passed']:return
    selected=projection['selected_container'];inside=projection['inner_projection']
    need(proof.get('schema')==PHASE+'_independent_audit' and proof.get('failure') is None
        and proof.get('complete_projection_equal') is True and type(proof.get('projection_bytes')) is int
        and proof['projection_bytes']==len(body) and proof.get('projection_sha256')==sha(body)
        and proof.get('outer_bytes')==projection['outer']['bytes'] and proof.get('outer_sha256')==projection['outer']['sha256']
        and proof.get('selected_container_bytes')==selected['bytes'] and proof.get('selected_container_sha256')==selected['sha256']
        and proof.get('selected_container_local_header_verified') is proof.get('selected_container_CRC32_verified') is True
        and type(proof.get('inner_directory_entries')) is int and proof['inner_directory_entries']==len(inside['directory'])
        and proof.get('inner_ordered_directory_sha256')==inside['ordered_directory_sha256']
        and proof.get('known_old_directory_verified') is True and proof.get('old_shared_fields_sha256')==OLD_ROWS_SHA,
        'COMPLETE_INDEPENDENT_COMPOSITE')
    need(all(type(proof.get(key)) is int and proof[key]==value for key,value in
        (('selected_container_reads',1),('container_depth',1),('member_decompressions',0),('inner_member_reads',0),('new_HTTP_calls',0)))
        and all(proof.get(key) is False for key in ('persistent_archive_or_extraction_tree',
            'inner_member_contents_decoded','inner_member_LFH_or_CRC_content_validation')),'INDEPENDENT_CLOSED_OPERATIONS')


def main(plan_sha,peer_sha):
    began=time.monotonic();previous=signal.getsignal(signal.SIGALRM);timer=signal.getitimer(signal.ITIMER_REAL)
    def expired(*_):raise TimeoutError('NESTED_DIRECTORY_WORK_OR_WHOLE_WALL')
    signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,35.)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(30,30))
    progress={};report={'schema':PHASE+'_result','passed':False,'failure':None,'protocol_sha256':plan_sha,
        'peer_sha256':peer_sha,'acquisition':None,'independent_receipt_sha256':None,
        'complete_projection_published':False,'member_decompressions':0,'inner_member_reads':0,
        'model_calls':0,'new_private_bytes':0,'archive_retained':False,'selected_container_reads':0,'container_depth':0,
        'inner_member_contents_decoded':False,'inner_member_LFH_or_CRC_content_validation':False,
        'all_public_pins_unchanged_after':False,'preservation_checks':{},'final_check_failure':None,
        'selected_container_progress':progress}
    plan=None;public_before=None;baseline={}
    try:
        plan=read(FINAL);require_plan(plan,True);verify_approvals(plan,plan_sha,peer_sha)
        report.update(metadata_contract_sha256=plan['metadata_contract_sha256'],input_sha256=plan['input_sha256'],
            approval_sha256=plan['approval_sha256'])
        public_before=authenticate(plan,libraries=False);fresh_outputs()
        report['resources_before']=resources(plan,pre=True,baseline=baseline)
        admitted=qualify_parent(*(read(name) for name in PARENT_PUBLIC));report['parent_admission']=admitted
        api=load_source_api(plan);index=read(OLD_INDEX);api['qualify_old_index'](index)
        capture,payload=api['acquire']();report['acquisition']=capture;qualify_acquisition(capture,payload)
        projection=project_nested(payload,index,api,progress,expected_entry=admitted['directory_entry'])
        body=encoded(projection);report.update(projection=projection,projection_bytes=len(body),
            projection_sha256=sha(body),complete_projection_published=True)
        proof=load_auditor(plan)(payload,index,projection);qualify_proof(proof,projection,body)
        envelope={'schema':PHASE+'_independent','protocol_sha256':plan_sha,'peer_sha256':peer_sha,
            'metadata_contract_sha256':plan['metadata_contract_sha256'],
            'independent_auditor_sha256':plan['input_sha256'][AUDITOR],
            'envelope_writer_sha256':plan['input_sha256'][SELF],'passed':proof['passed'],'proof':proof}
        independent=encoded(envelope)
        write_exclusive(SAVED_REVIEW,independent,8192,lambda extra:resources(plan,extra=extra,baseline=baseline))
        report['independent_receipt_sha256']=sha(independent)
        need(proof['passed'] is True,'INDEPENDENT_NESTED_DIRECTORY_AUDIT');report['passed']=True
    except Exception as exception:
        report['failure']=failure_record(exception);report['passed']=False
    report['selected_container_reads']=progress.get('selected_container_reads',0)
    report['container_depth']=int(report['selected_container_reads']>0)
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
            need(math.isfinite(report['elapsed_seconds']) and 0<=report['elapsed_seconds']<45.,
                'WHOLE_NESTED_DIRECTORY_WALL')
        flags=finish_checks(report,{'public':public_after,'resources':resources_after,'whole_wall':whole_wall})
        report['all_public_pins_unchanged_after']=flags['public'];body=bounded_result(report)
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


