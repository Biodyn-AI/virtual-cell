"""Publish the identical retained two-book projection under a larger public cap."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import runpy
import stat
import time

ROOT=Path(__file__).resolve().parents[1]
PHASE='bouhaddou2018_master_workbooks_saved_v1b'
SELF='scripts/publish_bouhaddou2018_master_workbooks_saved_v1b.py'
TEST='tests/test_bouhaddou2018_master_workbooks_saved_v1b.py'
NOTE='docs/BOUHADDOU2018_MASTER_WORKBOOKS_SAVED_V1B_PLAN.md'
AUTHOR_FILES=(SELF,TEST,NOTE)
AUDITOR='code_history/review_bouhaddou2018_master_workbooks_saved_v1b.py'
AUDITOR_TEST='tests/test_bouhaddou2018_master_workbooks_saved_review_v1b.py'
SAVED_REVIEW='results/bouhaddou2018_master_workbooks_saved_independent_v1b.json'
ROOT_PRODUCER='code_history/review_bouhaddou2018_master_workbooks_saved_root_v1b.py'
DRAFT='models/bouhaddou2018_master_workbooks_saved_draft_v1b.json'
FINAL='models/bouhaddou2018_master_workbooks_saved_v1b.json'
PEER_REVIEW='results/bouhaddou2018_master_workbooks_saved_prelaunch_v1b.json'
ROOT_REVIEW='results/bouhaddou2018_master_workbooks_saved_root_v1b.json'
RESULT='results/bouhaddou2018_master_workbooks_saved_v1b.json'
FINDINGS='docs/BOUHADDOU2018_MASTER_WORKBOOKS_SAVED_V1B_FINDINGS.md'
CLOSURE='results/bouhaddou2018_master_workbooks_saved_preservation_v1b.json'
LOG='runs/bouhaddou2018_master_workbooks_saved_v1b.log'
EXIT='runs/bouhaddou2018_master_workbooks_saved_v1b_exit.json'
PHASE_FILES=(*AUTHOR_FILES,AUDITOR,AUDITOR_TEST,SAVED_REVIEW,ROOT_PRODUCER,DRAFT,FINAL,
    PEER_REVIEW,ROOT_REVIEW,RESULT,FINDINGS,CLOSURE,LOG,EXIT)
POLICY='results/resource_budget_phase_v131.json'
POLICY_SHA='410ed2b94da82b89614998b4ceb1cd1722aa9d73ee3694b0e0c2e8828ab8449e'
OLD_PHASE='bouhaddou2018_master_workbooks_v1'
OLD_PROJECTOR='scripts/inspect_bouhaddou2018_master_workbooks_v1.py'
OLD_PROJECTOR_SHA='f945cc3cf3b5d2d29dd64844dc344e4ab28534c824a3bb2d08da0ac4fd7dcac6'
OLD_AUDITOR='code_history/review_bouhaddou2018_master_workbooks_v1.py'
OLD_AUDITOR_SHA='ce68a6a34aab61df50fc807defe9f2a1d5c8e71ef70e77f6ca3b0eafa6c7532c'
OLD_OUTER_AUDITOR_SHA='8a680b0b068986a499f61334e4cce0248c29339a3f5b75b1a4fdf887a6cf326d'
OLD_FINAL='models/bouhaddou2018_master_workbooks_v1.json'
OLD_FINAL_SHA='b6678b89bc00ed25f2f2c9418affd1e0c3f9057ff99adebab2df8a54ddbe1b41'
OLD_DRAFT='models/bouhaddou2018_master_workbooks_draft_v1.json'
OLD_DRAFT_SHA='de6b0d2b9f324128a78b1355a309cd70f1c26b4c457ee901066a28cddc13419c'
OLD_PEER='results/bouhaddou2018_master_workbooks_prelaunch_v1.json'
OLD_ROOT='results/bouhaddou2018_master_workbooks_root_v1.json'
OLD_RESULT='results/bouhaddou2018_master_workbooks_v1.json'
OLD_RESULT_SHA='59332fe4a4c632d8ee12c071ca8180ec4c21948ab6e93468a37e105a62cfdae0'
OLD_SAVED='results/bouhaddou2018_master_workbooks_independent_v1.json'
OLD_SAVED_SHA='03dfa99838ab3cb522108a6a5618c7e7d8222636032a3e22fbff1c6686fd7faa'
OLD_EXIT='runs/bouhaddou2018_master_workbooks_v1_exit.json'
OLD_EXIT_SHA='83b48f9bbe0676179bf9f99ab59966769fce5afbc0d2d9d73daff8cbc61f5d60'
OLD_CLOSURE='results/bouhaddou2018_master_workbooks_preservation_v1.json'
OLD_CLOSURE_SHA='bde1b5cf22361733c5122b98953e5722f5d557bcb3c896de129d3f390ce73294'
OLD_METADATA_SHA='e7212e2526485f789fcf5910ea6ac05fab9cfb28dd710fa1add92ce5ab0f116a'
OLD_CANDIDATE_SHA='d6b30fc91e597c02973e6c7d53a11e9e18e4fa99e0eb244a2ad680b8baa467d3'
ARCHIVE_SHA='bb949cd693f744e6472e84143ff7e141a6b0f6e66d897fe40fcfe9ac43621524'
ARCHIVE_BASE='code_Pub_Nov2017_FINAL_Revised/'
OUTER_DIRECTORY_SHA='4fae096279ac86ae7fb6b8dc519e53275a5a208b5165dc5570f6d47d4e058f71'
OUTER_CRC={'master_MCF10A.xlsx':'17e5637b','Names.xlsx':'eba8af36'}
KNOWN_BYTES=881409
KNOWN_SHA='ffbc70166013e4bb65ac07120e965f314b04f7976704826bafb56861fcf8cea1'
BOOK_DIRECTORY='runs/bouhaddou2018_master_workbooks_v1'
BOOK_DESCRIPTORS={
    'master_MCF10A.xlsx':{'path':BOOK_DIRECTORY+'/master_MCF10A.xlsx','bytes':73769,'mode':256,'present':True,
        'sha256':'9481bcd66a709a30982fbb0b682ad23ebda1462ccc3cefbd11a8999d5be48481'},
    'Names.xlsx':{'path':BOOK_DIRECTORY+'/Names.xlsx','bytes':62160,'mode':256,'present':True,
        'sha256':'9318e272ab8b0f84106e79291266501070d87b007842f7f928fceb7759176f38'}}
RAW_FILES=tuple(row['path'] for row in BOOK_DESCRIPTORS.values())
FIXED_PINS={POLICY:POLICY_SHA,OLD_FINAL:OLD_FINAL_SHA,OLD_RESULT:OLD_RESULT_SHA,OLD_SAVED:OLD_SAVED_SHA,
    OLD_EXIT:OLD_EXIT_SHA,OLD_CLOSURE:OLD_CLOSURE_SHA,OLD_PROJECTOR:OLD_PROJECTOR_SHA,OLD_AUDITOR:OLD_AUDITOR_SHA}
INPUTS=(*FIXED_PINS,*AUTHOR_FILES,AUDITOR,AUDITOR_TEST,ROOT_PRODUCER)
OLD_INPUTS=(OLD_PROJECTOR,'tests/test_bouhaddou2018_master_workbooks_v1.py',
    'docs/BOUHADDOU2018_MASTER_WORKBOOKS_V1_PLAN.md',OLD_AUDITOR,
    'tests/test_bouhaddou2018_master_workbooks_review_v1.py','code_history/review_bouhaddou2018_master_workbooks_root_v1.py',
    'results/resource_budget_phase_v130.json','results/bouhaddou2018_construction_archive_index_v1.json',
    'scripts/capture_bouhaddou2018_construction_code_v1.py','code_history/review_bouhaddou2018_construction_code_v1.py')
OLD_ENTRY_NAMES=(*OLD_INPUTS[:6],OLD_SAVED,OLD_DRAFT,OLD_FINAL,OLD_PEER,OLD_ROOT,*RAW_FILES,OLD_RESULT,
    'docs/BOUHADDOU2018_MASTER_WORKBOOKS_V1_FINDINGS.md','runs/bouhaddou2018_master_workbooks_v1.log',OLD_EXIT)
LIMITS={'CPU_seconds':30,'work_wall_seconds':35,'whole_wall_seconds':45,'RSS_bytes':268435456,
    'CPU_affinity':[0],'core_limit':0,'prelaunch_MemAvailable_bytes':7516192768,'live_MemAvailable_bytes':6442450944}
PARTITION={'author':65536,'independent_including_receipt':65536,'root':28672,'profiles':24576,
    'complete_result':1048576,'findings':8192,'closure':8192,'log_exit':8192,'unassigned':53248}


def need(condition,message):
    if not condition:raise ValueError(message)


def sha(body):return hashlib.sha256(body).hexdigest()


def encoded(value):return (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def strict_json(body):
    def pairs(rows):
        answer={}
        for key,value in rows:need(key not in answer,'DUPLICATE_JSON_KEY');answer[key]=value
        return answer
    def invalid(_):raise ValueError('NONFINITE_JSON')
    return json.loads(body,object_pairs_hook=pairs,parse_constant=invalid)


def streamed_json(value,limit=0):
    """Hash/count the entire canonical object, keeping only a bounded body."""
    digest=hashlib.sha256();count=0;kept=bytearray()
    for token in (*(),):pass
    def consume(body):
        nonlocal count
        count+=len(body);digest.update(body)
        if count<=limit:kept.extend(body)
        else:kept.clear()
    for token in json.JSONEncoder(sort_keys=True,separators=(',',':'),allow_nan=False).iterencode(value):consume(token.encode())
    consume(b'\n')
    return {'bytes':count,'sha256':digest.hexdigest(),'body':bytes(kept) if count<=limit else None}


def prove_projection(projection,expected_bytes,expected_sha256):
    proof=streamed_json(projection)
    need(proof['bytes']==expected_bytes and proof['sha256']==expected_sha256,'KNOWN_COMPLETE_PROJECTION_IDENTITY')
    return {'bytes':proof['bytes'],'sha256':proof['sha256']}


def expected_raw():
    return {row['path']:{key:value for key,value in row.items() if key!='path'} for row in BOOK_DESCRIPTORS.values()}


def qualify_history(final,source,saved,monitor,closure):
    """Only the sealed complete-equality/cap-failure history qualifies."""
    need(source['schema']==OLD_PHASE+'_result' and source['passed'] is False
        and source['failure']=={'code':'RESULT_CAP','type':'ValueError'} and source['projection'] is None
        and source['pre_publication_failure']['code']=='INDEPENDENT_COMPLETE_XML_AUDIT'
        and source['candidate_bytes']==885416 and source['candidate_sha256']==OLD_CANDIDATE_SHA,'SOLE_PUBLICATION_CAP_HISTORY')
    need(source['protocol_sha256']==OLD_FINAL_SHA and source['metadata_contract_sha256']==OLD_METADATA_SHA
        and source['input_sha256']==final['input_sha256'] and source['approval_sha256']==final['approval_sha256']
        and source['postcheck_failures']=={} and source['preservation_checks']==dict.fromkeys(('public','raw','resources','whole_wall'),True)
        and source['raw_artifacts']==expected_raw(),'ORIGINAL_SOURCE_PRESERVED')
    capture=source['capture']
    need(capture['status']==200 and capture['eof'] is True and capture['failure'] is None
        and capture['received_bytes']==2605104 and capture['raw_sha256']==ARCHIVE_SHA,'HISTORICAL_CAPTURE_IDENTITY')
    need(saved['schema']==OLD_PHASE+'_independent' and saved['passed'] is False and saved['failure']=={'code':'XML_AUDIT_FALSE'}
        and saved['protocol_sha256']==OLD_FINAL_SHA and saved['auditor_sha256']==OLD_AUDITOR_SHA
        and saved['outer_auditor_sha256']==OLD_OUTER_AUDITOR_SHA,'ORIGINAL_INDEPENDENT_FALSE')
    audit=saved['audit']
    need(audit['schema']==OLD_PHASE+'_xml_audit' and audit['passed'] is False and audit['failure']=='PROJECTION_CAP'
        and audit['whole_projection_compared'] is True and audit['projection_bytes']==KNOWN_BYTES
        and audit['projection_sha256']==KNOWN_SHA and audit['formula_evaluations']==audit['upstream_model_executions']==0,
        'HISTORICAL_COMPLETE_EQUALITY')
    need(set(audit['books'])==set(BOOK_DESCRIPTORS),'HISTORICAL_TWO_BOOKS')
    for name,row in BOOK_DESCRIPTORS.items():
        observed=audit['books'][name]
        need(observed['bytes']==row['bytes'] and observed['sha256']==row['sha256']
            and observed['selected_sheets']==(3 if name.startswith('master') else 6)
            and observed['stored_cells']==(2788 if name.startswith('master') else 2295),'HISTORICAL_FULL_BOOK_COUNTS')
    outer=saved['outer_audit']
    need(outer['passed'] is True and outer['directory_entries']==79 and outer['decoded_members']==2
        and outer['whole_bytes']==2605104 and outer['whole_sha256']==ARCHIVE_SHA
        and outer['ordered_directory_sha256']==OUTER_DIRECTORY_SHA
        and set(outer['selected'])=={ARCHIVE_BASE+name for name in BOOK_DESCRIPTORS},'SEALED_OUTER_PROOF')
    for name,row in BOOK_DESCRIPTORS.items():
        need(outer['selected'][ARCHIVE_BASE+name]=={'bytes':row['bytes'],'sha256':row['sha256'],'CRC32':OUTER_CRC[name]},
            'HISTORICAL_OUTER_TO_RETAINED_BOOK_LINK')
    need(monitor['passed'] is False and monitor['protocol_sha256']==OLD_FINAL_SHA
        and monitor['source_result_sha256']==OLD_RESULT_SHA and monitor['independent_audit_sha256']==OLD_SAVED_SHA
        and monitor['source_stage_passed'] is monitor['independent_audit_passed'] is False
        and monitor['owned_descendants_remaining_at_exit']==[] and monitor.get('stop_reason') is None
        and monitor.get('supervisor_failure') is None and monitor.get('cleanup_error') is None,'HISTORICAL_MONITOR_FALSE')
    need(monitor['preservation_checks']==dict(public=True,literal_books=True,owned_tree=True,resources=True,source_and_audits=False)
        and set(monitor['final_check_failures'])=={'source_and_audits'},'NO_OTHER_HISTORICAL_MONITOR_FAILURE')
    need(closure['schema']=='bouhaddou2018_master_workbooks_preservation_v1' and closure['phase']==OLD_PHASE
        and closure['preservation_passed'] is True and closure['source_stage_passed'] is False
        and closure['independent_audit_passed'] is closure['external_monitor_passed'] is False
        and closure['complete_projection_compared'] is True and closure['complete_projection_published'] is False
        and closure['protocol_sha256']==OLD_FINAL_SHA and closure['source_sha256']==OLD_RESULT_SHA
        and closure['independent_sha256']==OLD_SAVED_SHA and closure['monitor_sha256']==OLD_EXIT_SHA
        and closure['projection_bytes']==KNOWN_BYTES and closure['projection_sha256']==KNOWN_SHA
        and closure['source_failure']==source['failure'] and closure['independent_failure']=='PROJECTION_CAP'
        and closure['book_artifacts']==BOOK_DESCRIPTORS and closure['future_writes']==0,'CLOSED_FAILED_PARENT_LINKAGE')
    return {'qualified':True,'original_source_stage_passed':False,'original_independent_audit_passed':False,
        'original_external_monitor_passed':False,'historical_outer_archive_proof_verified':True,
        'fresh_outer_archive_audit_performed':False,'original_protocol_sha256':OLD_FINAL_SHA,
        'original_source_result_sha256':OLD_RESULT_SHA,'original_independent_sha256':OLD_SAVED_SHA,
        'original_monitor_sha256':OLD_EXIT_SHA,'original_closure_sha256':OLD_CLOSURE_SHA}


def path_for(name):
    part=PurePosixPath(name)
    need(type(name) is str and not part.is_absolute() and '..' not in part.parts,'PROJECT_RELATIVE_PATH')
    path=ROOT/name;need(path.resolve()==path,'PROJECT_CANONICAL_PATH');return path


def identity(name):
    path=path_for(name);item=path.lstat()
    need(stat.S_ISREG(item.st_mode) and item.st_nlink==1 and 0<=item.st_size<=1048576,'REGULAR_SINGLE_LINK_BOUNDED_FILE')
    with path.open('rb') as stream:body=stream.read(1048577)
    need(len(body)==item.st_size,'EXACT_FILE_LENGTH')
    return {'bytes':len(body),'sha256':sha(body),'mode':stat.S_IMODE(item.st_mode)}


def read(name):
    path=path_for(name);item=path.lstat()
    need(stat.S_ISREG(item.st_mode) and item.st_nlink==1 and 0<item.st_size<=1048576,'PUBLIC_JSON_KIND_AND_SIZE')
    with path.open('rb') as stream:body=stream.read(1048577)
    need(len(body)==item.st_size,'PUBLIC_JSON_EXACT_LENGTH');return strict_json(body)


def merge_pins(*maps):
    pins={}
    for mapping in maps:
        for name,checksum in mapping.items():
            need(name not in RAW_FILES and type(checksum) is str and len(checksum)==64
                and all(character in '0123456789abcdef' for character in checksum),'PUBLIC_PIN_KIND')
            need(name not in pins or pins[name]==checksum,'PUBLIC_PIN_CONFLICT');pins[name]=checksum
    return pins


def public_pins():
    """Expand only authenticated, closed PUBLIC graph entries; never book paths."""
    for name,checksum in ((OLD_FINAL,OLD_FINAL_SHA),(OLD_CLOSURE,OLD_CLOSURE_SHA)):
        need(identity(name)['sha256']==checksum,'SEALED_PARENT_PUBLIC_RECORD')
    original=read(OLD_FINAL);closure=read(OLD_CLOSURE)
    need(set(original['input_sha256'])==set(OLD_INPUTS) and set(original['approval_sha256'])=={OLD_ROOT,OLD_PEER},
        'EXACT_ORIGINAL_INPUTS_AND_APPROVALS')
    rows=closure['entries'];need(type(rows) is list and len(rows)==len(OLD_ENTRY_NAMES),'COMPLETE_PARENT_ENTRY_LIST')
    entries={}
    for row in rows:
        need(type(row) is dict and set(row)=={'path','bytes','sha256','mode'} and row['path'] in OLD_ENTRY_NAMES
            and row['path'] not in entries and type(row['bytes']) is int and row['bytes']>=0
            and type(row['mode']) is int,'CLOSED_TYPED_PARENT_ENTRY');entries[row['path']]=row
    need(set(entries)==set(OLD_ENTRY_NAMES),'ALL_PARENT_ENTRIES')
    for row in BOOK_DESCRIPTORS.values():
        observed=entries[row['path']]
        need(all(observed[key]==row[key] for key in ('path','bytes','sha256','mode')),'PARENT_RAW_DESCRIPTOR_ONLY')
    public={name:row['sha256'] for name,row in entries.items() if name not in RAW_FILES}
    return merge_pins(FIXED_PINS,original['input_sha256'],original['approval_sha256'],public,{OLD_DRAFT:OLD_DRAFT_SHA})


def contracts():
    return {'schema':PHASE+'_metadata_contract','phase':PHASE,'phase_files':list(PHASE_FILES),
        'maximum_complete_bytes':1310720,'limits':LIMITS,'partition':PARTITION,
        'original_final_sha256':OLD_FINAL_SHA,'original_source_sha256':OLD_RESULT_SHA,'original_independent_sha256':OLD_SAVED_SHA,
        'original_monitor_sha256':OLD_EXIT_SHA,'original_closure_sha256':OLD_CLOSURE_SHA,
        'projector':{'path':OLD_PROJECTOR,'sha256':OLD_PROJECTOR_SHA,'named_function':'project_books'},
        'independent_projector':{'path':OLD_AUDITOR,'sha256':OLD_AUDITOR_SHA,'named_function':'project_workbooks'},
        'independent_module_binding':'code-only SHA before/after import; audit is RAM-only',
        'borrowed_books':BOOK_DESCRIPTORS,'known_complete_projection_bytes':KNOWN_BYTES,'known_complete_projection_sha256':KNOWN_SHA,
        'projection_encoding':'sorted compact ASCII JSON plus LF','result_cap_bytes':1048576,
        'original_source_stage_passed':False,'original_independent_audit_passed':False,'original_external_monitor_passed':False,
        'historical_outer_archive_proof_verified':True,'fresh_outer_archive_audit_performed':False,
        'cell_scope':'same Master gene/cellparams/tlparams complete cells; Names all-sheet metadata and typed strings only',
        'representation':'XML-decoded character data; not original byte lexemes','formula_derived_strings_unverified':True,
        'new_HTTP_calls':0,'new_raw_copies':0,'new_private_bytes':0,'formula_evaluation_calls':0,
        'upstream_code_execution_calls':0,'automatic_identity_join_performed':False,'parameter_adoption':False}


def profile_contract():return contracts()


def require_plan(plan,frozen=False):
    need(type(plan) is dict and set(plan)=={'schema','phase','status','contract','metadata_contract_sha256','input_sha256','approval_sha256'}
        and plan['schema']==PHASE+'_plan' and plan['phase']==PHASE and plan['status']==('FROZEN' if frozen else 'DRAFT'),
        'EXACT_PROFILE_SCHEMA')
    need(encoded(plan['contract'])==encoded(contracts()) and plan['metadata_contract_sha256']==sha(encoded(contracts()))
        and set(plan['input_sha256'])==set(INPUTS),'REGISTERED_PROFILE_CONTRACT')
    need(set(plan['approval_sha256'])==({ROOT_REVIEW,PEER_REVIEW} if frozen else set())
        and all(plan['input_sha256'].get(name)==checksum for name,checksum in FIXED_PINS.items()),'CLOSED_APPROVALS_AND_FIXED_PINS')
    merge_pins(plan['input_sha256'],plan['approval_sha256']);return True


def authenticate(plan,libraries=False):
    need(libraries is False,'NO_LIBRARY_ACCESS');require_plan(plan,plan.get('status')=='FROZEN')
    pins=merge_pins(plan['input_sha256'],public_pins())
    for name,checksum in pins.items():need(identity(name)['sha256']==checksum,'TRANSITIVE_PUBLIC_SHA:'+name)
    original=read(OLD_FINAL);draft=read(OLD_DRAFT);peer=read(OLD_PEER);root=read(OLD_ROOT)
    need(original['schema']==OLD_PHASE+'_plan' and original['status']=='FROZEN' and draft['status']=='DRAFT'
        and original['metadata_contract_sha256']==OLD_METADATA_SHA and sha(encoded(original['contract']))==OLD_METADATA_SHA
        and encoded(original)==encoded(dict(draft,status='FROZEN',approval_sha256=original['approval_sha256'])),
        'ORIGINAL_ACYCLIC_DRAFT')
    need(peer['passed'] is root['passed'] is True and peer['draft_sha256']==root['draft_sha256']==OLD_DRAFT_SHA
        and peer['metadata_contract_sha256']==root['metadata_contract_sha256']==OLD_METADATA_SHA
        and root['peer_sha256']==original['approval_sha256'][OLD_PEER]
        and root['producer_sha256']==original['input_sha256']['code_history/review_bouhaddou2018_master_workbooks_root_v1.py'],
        'ORIGINAL_PUBLIC_APPROVALS')
    qualified=qualify_history(original,read(OLD_RESULT),read(OLD_SAVED),read(OLD_EXIT),read(OLD_CLOSURE))
    for row in read(OLD_CLOSURE)['entries']:
        if row['path'] not in RAW_FILES:
            need(identity(row['path'])=={key:row[key] for key in ('bytes','sha256','mode')},'CLOSED_PUBLIC_ENTRY_IDENTITY')
    qualified['public_pins']=pins;return qualified


def verify_approvals(plan,protocol_sha,peer_sha):
    require_plan(plan,True)
    need(identity(FINAL)['sha256']==protocol_sha and plan['approval_sha256'][PEER_REVIEW]==peer_sha,'FINAL_PEER_IDENTITIES')
    for name,checksum in plan['approval_sha256'].items():need(identity(name)['sha256']==checksum,'APPROVAL_SHA')
    draft=read(DRAFT);peer=read(PEER_REVIEW);root=read(ROOT_REVIEW);require_plan(draft,False)
    need(encoded(plan)==encoded(dict(draft,status='FROZEN',approval_sha256=plan['approval_sha256'])),'ACYCLIC_DRAFT_FREEZE')
    need(peer['passed'] is root['passed'] is True and peer['draft_sha256']==root['draft_sha256']==identity(DRAFT)['sha256']
        and peer['metadata_contract_sha256']==root['metadata_contract_sha256']==plan['metadata_contract_sha256']
        and root['peer_sha256']==peer_sha and root['producer_sha256']==plan['input_sha256'][ROOT_PRODUCER],'FROZEN_APPROVAL_BINDING')
    return True


def held(name,checksum,functions):
    need(identity(name)['sha256']==checksum,'HELD_CODE_SHA')
    namespace=runpy.run_path(str(ROOT/name),run_name='held_saved_workbook_helpers')
    need(identity(name)['sha256']==checksum,'HELD_CODE_CHANGED');return {key:namespace[key] for key in functions}


def public_snapshot(pins):return {name:identity(name) for name in pins}


def book_snapshot():
    """Authorized actual-only reader: validate BOTH file kinds before hashing."""
    directory=path_for(BOOK_DIRECTORY);item=directory.lstat()
    need(stat.S_ISDIR(item.st_mode) and item.st_uid==1000 and stat.S_IMODE(item.st_mode)==0o700
        and {path.name for path in directory.iterdir()}==set(BOOK_DESCRIPTORS),'IMMUTABLE_BORROWED_NAMESPACE')
    for name in RAW_FILES:
        item=path_for(name).lstat()
        need(stat.S_ISREG(item.st_mode) and item.st_nlink==1 and item.st_uid==1000
            and stat.S_IMODE(item.st_mode)==0o400,'BORROWED_REGULAR_READONLY_OWNER')
    snapshot={name:dict(identity(name),present=True) for name in RAW_FILES}
    need(snapshot==expected_raw(),'BORROWED_BOOK_SHA_BYTES_MODE');return snapshot


def load_books(expected):
    payloads={}
    for name,row in BOOK_DESCRIPTORS.items():
        path=path_for(row['path']);item=path.lstat()
        need(stat.S_ISREG(item.st_mode) and item.st_nlink==1 and item.st_uid==1000
            and stat.S_IMODE(item.st_mode)==0o400 and item.st_size==row['bytes'],'BOOK_KIND_BEFORE_BODY')
        with path.open('rb') as stream:body=stream.read(row['bytes']+1)
        need(len(body)==row['bytes'] and sha(body)==expected[row['path']]['sha256'],'BOOK_BYTES_BEFORE_XML');payloads[name]=body
    return payloads


def exists(name):
    path=ROOT/name;need(not path.is_symlink(),'DANGLING_OUTPUT_PATH');return path.exists()


def phase_inventory():
    present={};inodes=set()
    for name in PHASE_FILES:
        if not exists(name):continue
        path=path_for(name);item=path.lstat();inode=(item.st_dev,item.st_ino)
        need(stat.S_ISREG(item.st_mode) and item.st_nlink==1 and inode not in inodes,'UNIQUE_CURRENT_PHASE_FILE')
        present[name]=item.st_size;inodes.add(inode)
    return present


def resources(plan=None,extra=0,pre=True,target=RESULT):
    import resource,shutil
    need(type(extra) is int and extra>=0 and target in PHASE_FILES and identity(POLICY)['sha256']==POLICY_SHA,'PENDING_POLICY_TARGET')
    policy=read(POLICY);scope=policy[PHASE+'_scope'];present=phase_inventory()
    need(scope['phase_files']==list(PHASE_FILES) and scope['maximum_complete_bytes']==1310720
        and scope['partition']==PARTITION and scope['borrowed_books']==BOOK_DESCRIPTORS,'EXACT_CURRENT16_SCOPE')
    groups=((AUTHOR_FILES,65536),((AUDITOR,AUDITOR_TEST,SAVED_REVIEW),65536),((ROOT_PRODUCER,),28672),
        ((DRAFT,FINAL,PEER_REVIEW,ROOT_REVIEW),24576),((RESULT,),1048576),((FINDINGS,),8192),((CLOSURE,),8192),((LOG,EXIT),8192))
    for names,cap in groups:
        need(sum(present.get(name,0) for name in names)+(extra if target in names else 0)<=cap,'COMPONENT_PENDING_CAP')
    need(sum(present.values())+extra<=1310720,'WHOLE_PENDING_CAP')
    nonphase=sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file()
        and path.relative_to(ROOT).as_posix() not in PHASE_FILES)
    future=sum(row['remaining_bytes'] for row in policy['open_phases'].values())
    future+=policy['reserved_future_output_bytes']+sum(policy['new_private_caches'].values())
    need(policy['open_phases'][PHASE]['remaining_bytes']==1310720,'FULL_CURRENT_RESERVE')
    available=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    free=shutil.disk_usage(ROOT).free;usage=resource.getrusage(resource.RUSAGE_SELF)
    need(nonphase+future<=policy['maximum_project_path_visible_bytes'] and free-future-extra>=policy['minimum_filesystem_free_bytes']
        and available>=LIMITS['prelaunch_MemAvailable_bytes' if pre else 'live_MemAvailable_bytes']
        and usage.ru_utime+usage.ru_stime<=30 and usage.ru_maxrss*1024<=268435456 and os.sched_getaffinity(0)=={0},
        'CURRENT16_RESOURCE_GUARD')
    return {'phase_bytes':sum(present.values()),'project_upper':nonphase+future,'free_after_full_reserves':free-future,
        'credit_basis':'exact16 current paths only; closed parent books and all closed data ordinary nonphase'}


def failure(error):
    message=str(error)
    return {'type':type(error).__name__[:48],'code':message[:160],'complete_message_sha256':sha(message.encode(errors='replace'))}


def write_new(name,body,cap):
    need(type(body) is bytes and len(body)<=cap,'EXCLUSIVE_OUTPUT_CAP');resources(extra=len(body),pre=False,target=name)
    with os.fdopen(os.open(ROOT/name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600),'wb') as stream:
        need(stream.write(body)==len(body),'PUBLICATION_SHORT_WRITE');stream.flush();os.fsync(stream.fileno())


def bounded_result(report):
    candidate=streamed_json(report,1048576)
    if candidate['body'] is not None:return candidate['body']
    fallback=dict(report,passed=False,saved_publication_accepted=False,projection=None,
        pre_publication_failure=report.get('failure'),failure={'type':'ValueError','code':'RESULT_CAP'},
        candidate_bytes=candidate['bytes'],candidate_sha256=candidate['sha256'])
    body=encoded(fallback);need(len(body)<=1048576,'FALSE_RESULT_CAP');return body


def main(protocol_sha,peer_sha):
    import signal
    started=time.monotonic();old_handler=signal.getsignal(signal.SIGALRM);old_timer=signal.getitimer(signal.ITIMER_REAL)
    def expired(_signum,_frame):raise TimeoutError('SAVED_PUBLICATION_WORK_DEADLINE')
    signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,max(0.001,35-(time.monotonic()-started)))
    report={'schema':PHASE+'_result','passed':False,'saved_publication_accepted':False,'failure':None,
        'protocol_sha256':protocol_sha,'peer_sha256':peer_sha,'metadata_contract_sha256':sha(encoded(contracts())),
        'input_sha256':None,'approval_sha256':None,'projection':None,'projection_sha256':None,'projection_bytes':None,
        'independent_audit_sha256':None,'raw_artifacts':None,'original_source_stage_passed':False,
        'original_independent_audit_passed':False,'original_external_monitor_passed':False,
        'historical_outer_archive_proof_verified':False,'fresh_outer_archive_audit_performed':False,
        'new_HTTP_calls':0,'new_raw_copies':0,'new_private_bytes':0,'formula_evaluation_calls':0,
        'upstream_code_execution_calls':0,'automatic_identity_join_performed':False,'parameter_adoption':False}
    public_before=None;raw_before=None;pins=None;qualified=None
    try:
        need(not exists(RESULT) and not exists(SAVED_REVIEW),'FRESH_SAVED_PUBLICATION_OUTPUTS')
        plan=read(FINAL);verify_approvals(plan,protocol_sha,peer_sha);qualified=authenticate(plan,libraries=False)
        pins=merge_pins(qualified['public_pins'],plan['input_sha256'],plan['approval_sha256'],{FINAL:protocol_sha})
        public_before=public_snapshot(pins);resources(plan,pre=True)
        report['input_sha256']=plan['input_sha256'];report['approval_sha256']=plan['approval_sha256']
        report['historical_outer_archive_proof_verified']=qualified['qualified']
        raw_before=book_snapshot();report['raw_artifacts']=raw_before
        payloads=load_books(raw_before);payload_before={name:sha(body) for name,body in payloads.items()}
        projector=held(OLD_PROJECTOR,OLD_PROJECTOR_SHA,('project_books',))['project_books']
        projection=projector(payloads);proof=prove_projection(projection,KNOWN_BYTES,KNOWN_SHA)
        report.update(projection=projection,projection_sha256=proof['sha256'],projection_bytes=proof['bytes'])
        audit=held(AUDITOR,plan['input_sha256'][AUDITOR],('audit',))['audit'](payloads,projection)
        need(payload_before=={name:sha(body) for name,body in payloads.items()}
            and prove_projection(projection,KNOWN_BYTES,KNOWN_SHA)==proof,'RAM_INPUTS_AND_PROJECTION_UNCHANGED')
        need(audit['schema']==PHASE+'_xml_audit' and audit['whole_projection_compared'] is True
            and audit['known_projection_verified'] is True and audit['projection_sha256']==KNOWN_SHA
            and audit['known_book_payloads_verified'] is True
            and audit['held_projector_sha256']==OLD_AUDITOR_SHA and audit['held_projector_function']=='project_workbooks'
            and audit['old_cap_audit_called'] is False and audit['new_HTTP_calls']==audit['new_raw_copies']==0
            and audit['formula_evaluation_calls']==audit['upstream_code_execution_calls']==0
            and audit['projection_bytes']==KNOWN_BYTES and set(audit['books'])==set(BOOK_DESCRIPTORS),
            'INDEPENDENT_FULL_IDENTITY_BINDING')
        for name,row in BOOK_DESCRIPTORS.items():
            need(audit['books'][name]['bytes']==row['bytes'] and audit['books'][name]['sha256']==row['sha256'],
                'INDEPENDENT_BORROWED_BOOK_BINDING')
        saved={'schema':PHASE+'_independent','passed':audit['passed'] is True,'protocol_sha256':protocol_sha,
            'auditor_sha256':plan['input_sha256'][AUDITOR],'audit':audit,'history':{key:value for key,value in qualified.items() if key!='public_pins'},
            'failure':None if audit['passed'] is True else {'code':'INDEPENDENT_AUDIT_FALSE'}}
        saved_body=encoded(saved);write_new(SAVED_REVIEW,saved_body,8192);report['independent_audit_sha256']=sha(saved_body)
        need(audit['passed'] is True,'INDEPENDENT_SAVED_PUBLICATION_FALSE')
        report['passed']=report['saved_publication_accepted']=True
    except Exception as error:
        report['passed']=report['saved_publication_accepted']=False;report['failure']=failure(error)
    finally:
        # Restore the original whole deadline BEFORE hashing or publication.
        signal.setitimer(signal.ITIMER_REAL,max(0.001,45-(time.monotonic()-started)))
    checks={};errors={}
    def check(label,expected,reader):
        if expected is None:checks[label]=False;errors[label]={'code':'BASELINE_UNAVAILABLE'};return
        try:need(reader()==expected,'PRESERVATION:'+label);checks[label]=True
        except Exception as error:checks[label]=False;errors[label]=failure(error)
    try:
        check('public',public_before,lambda:public_snapshot(pins))
        check('raw',raw_before,book_snapshot)
        try:resources(pre=False);checks['resources']=True
        except Exception as error:checks['resources']=False;errors['resources']=failure(error)
        checks['whole_wall']=time.monotonic()-started<45
        report['preservation_checks']=checks;report['postcheck_failures']=errors
        report['all_public_pins_unchanged_after']=checks.get('public') is True
        report['raw_files_unchanged_after']=checks.get('raw') is True
        if not all(checks.values()):
            report['passed']=report['saved_publication_accepted']=False
            if report['failure'] is None:report['failure']={'code':'FINAL_PRESERVATION_CHECK'}
        report['elapsed_seconds']=time.monotonic()-started
        body=bounded_result(report);write_new(RESULT,body,1048576)
        published=strict_json(body);print(encoded({'passed':published['passed'],'result_sha256':sha(body)}).decode().strip())
        return published['passed']
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old_handler)
        if old_timer[0]>0:signal.setitimer(signal.ITIMER_REAL,max(0.001,old_timer[0]-(time.monotonic()-started)),old_timer[1])


if __name__=='__main__':
    import sys
    if len(sys.argv)!=3:raise SystemExit('usage: publisher FINAL_SHA256 PEER_SHA256')
    raise SystemExit(0 if main(sys.argv[1],sys.argv[2]) else 1)
