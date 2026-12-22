"""Table4 lexical IDs only; numeric fits and their interpretation remain closed."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import resource
import shutil
import stat
import time

ROOT=Path(__file__).resolve().parents[1]
PHASE='mcf10a_fit_identifiers_v1'
RESULT='results/mcf10a_fit_identifiers_v1.json'
POLICY='results/resource_budget_phase_v69.json'
PRIVATE=Path('/home/ubuntu/.cache/vhcell-mcf10a-fit-identifiers-v1')
DATA_FILE='table4_fit_identifiers.jsonl'
B2_WORKER='scripts/inspect_mcf10a_processed_source_annotations_v1.py'
B1_WORKER='scripts/inspect_mcf10a_processed_sources_v1.py'
A_WORKER='scripts/acquire_mcf10a_processed_sources_v1.py'
B2_PLAN='models/mcf10a_processed_source_annotations_v1.json'
B2_RESULT='results/mcf10a_processed_source_annotations_v1.json'
B2_REVIEW='results/mcf10a_processed_source_annotations_saved_review_v1.json'
B2_CLOSURE='results/mcf10a_processed_source_annotations_preservation_v1.json'
FIXED_PINS={POLICY:'e8808d5ddd9b4c926be00b5278dc687bcc31b2391c7e55eda5b3ae9ed35575a3',
    B2_PLAN:'a8f64d2d10bfbd95eb066cb49a8518471b43825cddb8bd3c5d744fb511abeb77',
    B2_RESULT:'c365ea0717c3eedaa73ee0435c5b57da3c3e9226ad113b85a96202d57fa87b82',
    B2_REVIEW:'d5c3941c9156b7aff8a44c6a981a98cfb4704fd420e4d81b78bc923f60cc476c',
    B2_CLOSURE:'3d4643c5a1d918c12c5c572004d8c891589ed1d784f5244ec7eaa3aea258bd6e',
    B2_WORKER:'a91f7c85196419c55be9637c61be29303536f531768876ba5290109dfc9e73d1'}
HELPER_PINS={B2_WORKER:FIXED_PINS[B2_WORKER],
    B1_WORKER:'81bbf4a73a429722b8d2124313f65d2648eb975f6357c8a80de6ee6b400dc4f5',
    A_WORKER:'941a18f5637c28d42ecdd4b79e6fb7461d7787c9ed05a6305e325ae2dca4f692'}
AUTHOR_FILES=('scripts/inspect_mcf10a_fit_identifiers_v1.py','tests/test_mcf10a_fit_identifiers_v1.py','docs/MCF10A_FIT_IDENTIFIERS_V1_PLAN.md')
ROOT_PRODUCER='code_history/review_mcf10a_fit_identifiers_root_v1.py'
SAVED_PRODUCER='code_history/review_mcf10a_fit_identifiers_saved_v1.py'
APPROVALS=('results/mcf10a_fit_identifiers_root_review_v1.json','results/mcf10a_fit_identifiers_prelaunch_review_v1.json')
PHASE_FILES=(*AUTHOR_FILES,ROOT_PRODUCER,SAVED_PRODUCER,'results/mcf10a_fit_identifiers_saved_review_v1.json',
    'models/mcf10a_fit_identifiers_draft_v1.json','models/mcf10a_fit_identifiers_v1.json',*APPROVALS,RESULT,
    'results/mcf10a_fit_identifiers_preservation_v1.json')
INPUTS=(*FIXED_PINS,*AUTHOR_FILES,ROOT_PRODUCER,SAVED_PRODUCER)
LIMITS={'CPU_seconds':120,'whole_wall_seconds':150,'RSS_bytes':536870912,
    'prelaunch_MemAvailable_bytes':7516192768,'live_MemAvailable_bytes':6442450944,'CPU_affinity':[0],'core_limit':0}


class FitError(ValueError):
    def __init__(self,code,row=None,column=None):
        self.code,self.row,self.column=code,row,column;super().__init__(code)


def need(condition,code,row=None):
    if not condition:raise FitError(code,row)


def encoded(value):return (json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
def contract_digest(value):return hashlib.sha256(encoded(value)).hexdigest()
def read(path):return json.loads(Path(path).read_text())


def digest(path):
    checksum=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(65536),b''):checksum.update(chunk)
    return checksum.hexdigest()


def match_rows(projected,reference,sink,progress,expected_rows):
    """Persist each complete new row before asserting its old B2 identity.

    Parsing old Description is approved. Its value is discarded: only row and
    the first two strings participate in this comparison or any new export.
    """
    for row in projected:
        sink(row);progress['rows_written']+=1
        number=progress['rows_written']
        line=reference.readline(262145)
        need(line,'B2_REFERENCE_EOF',number)
        try:
            need(len(line)<=262144 and line.endswith(b'\n'),'B2_ROW_FORMAT',number)
            old=json.loads(line)
            need(set(old)=={'row','values'} and type(old['row']) is int and type(old['values']) is list
                and len(old['values'])==3 and all(type(value) is str for value in old['values'][:2]),'B2_ROW_FORMAT',number)
        except (ValueError,TypeError,KeyError):raise FitError('B2_ROW_FORMAT',number) from None
        need(row['row']==old['row']==number
            and all(row['values'][i].encode('utf-8')==old['values'][i].encode('utf-8') for i in (0,1)),
            'B2_ROW_MISMATCH',number)
        progress['rows_matched']+=1
    need(progress['rows_written']==progress['rows_matched']==expected_rows,'ROW_TOTAL')
    need(reference.readline(262145)==b'','B2_REFERENCE_EXTRA')


def id_counts(path):
    a=set();b=set();pairs=set();equal=0
    with Path(path).open('rb') as stream:
        for line in stream:
            values=json.loads(line)['values'];left,right=values[2],values[3]
            a.add(left);b.add(right);pairs.add((left,right));equal+=left==right
    return {'block_A_distinct_strings':len(a),'block_B_distinct_strings':len(b),
        'distinct_id_pairs':len(pairs),'equal_id_rows':equal}


def verify_map(mapping):
    for name,sha in mapping.items():
        path=ROOT/name
        need(not Path(name).is_absolute() and '..' not in Path(name).parts and path.is_file()
            and not path.is_symlink() and path.resolve().is_relative_to(ROOT) and digest(path)==sha,'PUBLIC_PIN_CHANGED')


def load_helper(name):
    need(name in HELPER_PINS,'HELPER_NAME');verify_map({name:HELPER_PINS[name]})
    spec=importlib.util.spec_from_file_location('held_lexical_'+Path(name).stem,ROOT/name)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def parent(phase):
    plan=read(ROOT/('models/'+phase+'.json'));result_path='results/'+phase+'.json'
    verify_map(plan['input_sha256']);verify_map(plan['approval_sha256'])
    result=read(ROOT/result_path);review_path='results/'+phase.replace('_v1','_saved_review_v1')+'.json'
    closure_path='results/'+phase.replace('_v1','_preservation_v1')+'.json'
    review=read(ROOT/review_path);closure=read(ROOT/closure_path)
    verify_map({name:entry['sha256'] for name,entry in closure['entries'].items()})
    need(all((ROOT/name).stat().st_size==entry['bytes'] for name,entry in closure['entries'].items()),'CLOSED_BYTES')
    need(plan['status']=='FROZEN' and result['passed'] is True and result['failure'] is None
        and result['protocol_sha256']==digest(ROOT/('models/'+phase+'.json'))
        and result['input_sha256']==plan['input_sha256'] and result['approval_sha256']==plan['approval_sha256']
        and review['passed'] is True and review['preservation_passed'] is True
        and review['protocol_sha256']==result['protocol_sha256'] and review['result_sha256']==digest(ROOT/result_path)
        and closure['preservation_passed'] is True and closure['independent_replay_passed'] is True
        and closure['protocol_sha256']==result['protocol_sha256'] and closure['result_sha256']==digest(ROOT/result_path)
        and closure['saved_review_sha256']==digest(ROOT/review_path),'ACCEPTED_PARENT')
    return plan,result


def source_evidence():
    verify_map(FIXED_PINS)
    b2_plan,b2=parent('mcf10a_processed_source_annotations_v1')
    b1_plan,b1=parent('mcf10a_processed_source_structure_v1')
    a_plan,a=parent('mcf10a_processed_source_access_v1')
    need(b2['all4_source_private_files_unchanged_before_after'] is True and b2['all_public_pins_unchanged_after'] is True
        and b2['completed_tables']==['Table3','Table4'] and b2['identifier_rows']['Table4']==9013,
        'B2_COMPLETE_TABLE4')
    need(b2_plan['input_sha256'][B1_WORKER]==HELPER_PINS[B1_WORKER]
        and b1_plan['input_sha256'][A_WORKER]==HELPER_PINS[A_WORKER],'TRANSITIVE_HELPER_BINDING')
    return b2_plan,b2,b1,a


def contracts():
    b2_plan,b2,b1,a=source_evidence()
    archive='wellcomeopenres-3-15665-s0006.tgz'
    header=b1['text_headers'][archive]
    need(header['column_count']==31 and [header['fields'][i] for i in (0,1,3,17)]==['Protein','Gene','id','id'],
        'FROZEN_NEUTRAL_HEADER')
    return {'schema':'mcf10a_fit_identifiers_metadata_v1','B2_protocol_sha256':FIXED_PINS[B2_PLAN],
        'B2_result_sha256':FIXED_PINS[B2_RESULT],'B2_review_sha256':FIXED_PINS[B2_REVIEW],
        'B2_closure_sha256':FIXED_PINS[B2_CLOSURE],'expected_rows':9013,
        'table4':{'archive':archive,'member_name':'7d155292-e210-47ad-8d63-a3c5c3946665.txt',
            'member_bytes':2205505,'member_sha256':b1['source_member_sha256'][archive],
            'header':header,'positions':[0,1,3,17],'selected_labels':['Protein','Gene','id','id'],
            'reference_file':'table4_identifiers.jsonl','output':DATA_FILE},
        'source_cache':{'path':a['private_journal']['path'],'maximum_bytes':2097152,'files':a['private_journal']['files']},
        'B2_cache':{'path':b2_plan['private_journal']['path'],'maximum_bytes':4194304,'files':b2['private_journal']['files']},
        'helper_sha256':dict(HELPER_PINS),'Description_scope':'Parse approved old B2 row; discard Description without semantic use or export.'}


def profile_contract():
    return {'schema':PHASE,'maximum_code_bytes':131072,'maximum_result_bytes':8192,
        'independent_saved_review_maximum_bytes':24576,'result_path':RESULT,
        'private_journal':{'path':str(PRIVATE),'maximum_bytes':2097152},'limits':dict(LIMITS),
        'positions':[0,1,3,17],'expected_rows':9013,
        'scope':'All Table4 Protein/Gene/neutral A_id/B_id strings only; exact old B2 identity, no ID numeric/type/missingness interpretation, fit outcomes, filtering or condition assignment. Old approved Description may be parsed then discarded.'}


def require_plan(plan,frozen=True):
    need(all(plan.get(key)==value for key,value in profile_contract().items())
        and plan.get('status') in ('DRAFT','FROZEN') and set(plan.get('input_sha256',{}))==set(INPUTS)
        and plan.get('phase_files')==list(PHASE_FILES)
        and re.fullmatch('[0-9a-f]{64}',str(plan.get('metadata_contract_sha256',''))),'PLAN_CONTRACT')
    if frozen:need(plan['status']=='FROZEN' and set(plan.get('approval_sha256',{}))==set(APPROVALS),'FROZEN_APPROVALS')


def authenticate(plan):
    need(all(plan['input_sha256'].get(name)==sha for name,sha in FIXED_PINS.items()),'FIXED_PINS')
    verify_map(plan['input_sha256']);source_evidence()


def verify_approvals(plan):
    for name,sha in plan['approval_sha256'].items():
        need(name in APPROVALS and digest(ROOT/name)==sha and read(ROOT/name)['passed'] is True,'APPROVAL_CHANGED')


def snapshot(path,maximum,expected=None,hash_files=True):
    status=path.lstat()
    need(path.is_dir() and not path.is_symlink() and path.resolve()==path and status.st_uid==os.getuid()
        and stat.S_IMODE(status.st_mode)==0o700,'CACHE_MODE')
    if expected is not None:need({p.name for p in path.iterdir()}==set(expected),'CACHE_NAMES')
    logical,allocated=status.st_size,status.st_blocks*512;files={}
    for item in path.iterdir():
        row=item.lstat()
        need(stat.S_ISREG(row.st_mode) and not item.is_symlink() and row.st_uid==os.getuid()
            and row.st_nlink==1 and stat.S_IMODE(row.st_mode)==0o600,'CACHE_FILE_MODE')
        logical+=row.st_size;allocated+=row.st_blocks*512
        files[item.name]={'bytes':row.st_size,'allocated_bytes':row.st_blocks*512}
        if hash_files:files[item.name]['sha256']=digest(item)
    need(max(logical,allocated)<=maximum and (expected is None or files==expected),'CACHE_BYTES_HASH_CAP')
    return {'files':files,'logical_bytes':logical,'allocated_bytes':allocated}


class Journal:
    def __init__(self):
        need(not PRIVATE.exists() and not PRIVATE.is_symlink() and PRIVATE.parent.is_dir(),'FRESH_JOURNAL')
        PRIVATE.mkdir(mode=0o700);PRIVATE.chmod(0o700)
        self.stream=(PRIVATE/DATA_FILE).open('xb',buffering=0);(PRIVATE/DATA_FILE).chmod(0o600)
    def append(self,row):
        payload=encoded(row);current=snapshot(PRIVATE,2097152,hash_files=False)
        need(max(current['logical_bytes'],current['allocated_bytes'])+len(payload)+65536+4096<=2097152,'JOURNAL_RESERVE')
        need(self.stream.write(payload)==len(payload),'JOURNAL_SHORT_WRITE')
    def close(self):
        if not self.stream.closed:self.stream.flush();os.fsync(self.stream.fileno());self.stream.close()
    def finish(self,plan,protocol_sha,metadata_sha,progress,failure):
        self.close();before=snapshot(PRIVATE,2097152)
        need(set(before['files'])=={DATA_FILE},'JOURNAL_DATA_NAME')
        inventory={'schema':'mcf10a_fit_identifiers_inventory_v1','protocol_sha256':protocol_sha,
            'input_sha256':plan['input_sha256'],'metadata_contract_sha256':metadata_sha,
            'B2_result_sha256':FIXED_PINS[B2_RESULT],
            'progress':{key:progress[key] for key in ('rows_written','rows_matched','comparison_completed')},
            'data_file':{'name':DATA_FILE,**before['files'][DATA_FILE]},'failure':failure,'numeric_conversions':0}
        payload=encoded(inventory)
        need(len(payload)<=65536 and max(before['logical_bytes'],before['allocated_bytes'])+len(payload)+4096<=2097152,'JOURNAL_INVENTORY_CAP')
        with (PRIVATE/'inventory.json').open('xb') as stream:
            os.fchmod(stream.fileno(),0o600);stream.write(payload);stream.flush();os.fsync(stream.fileno())
        return {'path':str(PRIVATE),'maximum_bytes':2097152,**snapshot(PRIVATE,2097152)}


def inspect(metadata,journal,progress):
    helper=load_helper(B2_WORKER);old=load_helper(B1_WORKER);tools=load_helper(A_WORKER)
    source=metadata['source_cache'];reference=metadata['B2_cache'];target=metadata['table4']
    need(str(old.PRIVATE)==source['path'],'SOURCE_PATH')
    inventory=read(old.PRIVATE/'inventory.json')
    entry=next(row for row in inventory['archives'] if row['name']==target['archive'])
    with helper.source_member(target,entry,old,tools) as stream:
        need(old.read_first_record(stream)==target['header'],'FROZEN_HEADER')
        projected=helper.iter_identifier_rows(stream,b'\t',31,target['positions'],
            initial_skip_LF=target['header']['terminator']=='CR')
        with (Path(reference['path'])/target['reference_file']).open('rb') as accepted:
            match_rows(projected,accepted,journal.append,progress,metadata['expected_rows'])
    journal.close()
    progress['id_counts']=id_counts(PRIVATE/DATA_FILE)
    progress['comparison_completed']=True


def resources(plan,extra=0,prelaunch=False):
    policy=read(ROOT/POLICY)
    code=sum((ROOT/name).stat().st_size for name in PHASE_FILES if (ROOT/name).is_file())+extra
    future=131072-code+policy['reserved_future_output_bytes']+sum(row['remaining_bytes']
        for name,row in policy['open_phases'].items() if name!=PHASE)
    project=sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())+extra
    memory=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    usage=resource.getrusage(resource.RUSAGE_SELF)
    need(0<=code<=131072 and project+future<policy['maximum_project_path_visible_bytes']
        and shutil.disk_usage(ROOT).free-extra-future-sum(policy['new_private_caches'].values())>=1073741824
        and memory>=(7 if prelaunch else 6)*1073741824 and usage.ru_maxrss*1024<=536870912
        and usage.ru_utime+usage.ru_stime<=120,'RESOURCE_LIMIT')


def error_record(error):
    code=getattr(error,'code',str(error))
    if not isinstance(code,str) or re.fullmatch('[A-Z0-9_]{1,80}',code) is None:code='UNEXPECTED_'+type(error).__name__
    return {key:value for key,value in {'type':type(error).__name__,'code':code,
        'row':getattr(error,'row',None),'column':getattr(error,'column',None)}.items() if value is not None}


def run(protocol,expected):
    plan=read(protocol);require_plan(plan);authenticate(plan);verify_approvals(plan)
    need(digest(protocol)==expected,'PROTOCOL_CHANGED')
    output=ROOT/RESULT;need(not output.exists() and not output.is_symlink(),'FRESH_RESULT')
    os.umask(0o077);os.sched_setaffinity(0,{0})
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(120,120))
    resources(plan,prelaunch=True);started=time.monotonic()
    result={'schema':'mcf10a_fit_identifiers_result_v1','passed':False,'failure':None,
        'protocol_sha256':expected,'input_sha256':plan['input_sha256'],'approval_sha256':plan['approval_sha256'],
        'metadata_contract_sha256':plan['metadata_contract_sha256'],'rows_written':0,'rows_matched':0,
        'comparison_completed':False,'numeric_ID_conversions':0,'numeric_outcome_cells_decoded':0,
        'Description_semantic_use':False,'Description_reexported':False,
        'HTTP_or_old_private_writes':0,'condition_or_functional_stock_assignment':False}
    journal=None;before=None
    try:
        metadata=contracts();need(contract_digest(metadata)==plan['metadata_contract_sha256'],'METADATA_CHANGED')
        caches=[metadata['source_cache'],metadata['B2_cache']]
        before=[snapshot(Path(cache['path']),cache['maximum_bytes'],cache['files']) for cache in caches]
        journal=Journal();inspect(metadata,journal,result)
        authenticate(plan);verify_approvals(plan);need(digest(protocol)==expected,'PROTOCOL_CHANGED_AFTER')
        result['all_input_pins_unchanged_after']=True
        resources(plan,extra=len(encoded(result)));result['passed']=True
    except Exception as error:result['failure']=error_record(error)
    finally:
        if before is not None:
            try:
                need([snapshot(Path(cache['path']),cache['maximum_bytes'],cache['files']) for cache in caches]==before,
                    'OLD_EIGHT_FILES_CHANGED')
                result['all4_source_and4_B2_files_unchanged_before_after']=True
            except Exception as error:result['passed']=False;result['failure']=error_record(error)
        if journal is not None:
            try:result['private_journal']=journal.finish(plan,expected,plan['metadata_contract_sha256'],result,result['failure'])
            except Exception as error:journal.close();result['passed']=False;result['failure']=error_record(error)
    result['elapsed_seconds']=time.monotonic()-started;payload=encoded(result)
    if len(payload)>8192:
        result={key:result[key] for key in ('schema','protocol_sha256','input_sha256','approval_sha256','metadata_contract_sha256')}
        result.update(passed=False,failure={'type':'FitError','code':'RESULT_CAP'},
            candidate_bytes=len(payload),candidate_sha256=hashlib.sha256(payload).hexdigest())
        payload=encoded(result)
    need(len(payload)<=8192 and sum((ROOT/name).stat().st_size for name in PHASE_FILES if (ROOT/name).is_file())+len(payload)<=131072,
        'HARD_RESULT_PHASE_CAP')
    with output.open('xb') as stream:stream.write(payload);stream.flush();os.fsync(stream.fileno())
    print(json.dumps({'passed':result['passed'],'result_sha256':digest(output)}))
    return int(not result['passed'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--sha256',required=True)
    args=parser.parse_args();raise SystemExit(run(args.run,args.sha256))
