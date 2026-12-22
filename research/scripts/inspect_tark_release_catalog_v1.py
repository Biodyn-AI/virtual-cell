"""Bounded release-catalogue gateway. No transcript, schema or sequence route."""
import argparse
from contextlib import contextmanager
from datetime import date
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
PHASE='tark_release_catalog_v1'
RESULT='results/tark_release_catalog_v1.json'
POLICY='results/resource_budget_phase_v67.json'
MAX_PAGES=8;PAGE_CAP=32768;RAW_CAP=65536
RAW_FILES=tuple(f'artifacts/tark_release_catalog_v1/page_{n:02}.raw' for n in range(1,9))
URL='https://tark.ensembl.org/api/release/'
FILTERS={'source_name':'Ensembl','assembly_name':'GRCh38'}
FIELDS=('assembly','shortname','description','release_date','source')
KEY_FIELDS=('source','assembly','shortname')
COMMIT='3e44472d0d275b91ce228644d861d14c0437b7eb'
FIXED_PINS={POLICY:'00eefc85aa824bc844abb62cf6e280a173cc328581cc9a31b07aa786fef5fef9',
    'results/resource_budget_phase_v65.json':'a9edfa4410d2ab1149d8440510deda75f5d04a2d6d4d3785865a46646bd7f07b',
    'results/resource_budget_phase_v64.json':'6abf82c28333af3a8f60a53e4ecb48a3cfc40215793400769441cd7c88cefff3'}
AUTHOR_FILES=('scripts/inspect_tark_release_catalog_v1.py','tests/test_tark_release_catalog_v1.py','docs/TARK_RELEASE_CATALOG_V1_PLAN.md')
ROOT_PRODUCER='code_history/review_tark_release_catalog_root_v1.py'
SAVED_PRODUCER='code_history/review_tark_release_catalog_saved_v1.py'
APPROVALS=('results/tark_release_catalog_root_review_v1.json','results/tark_release_catalog_prelaunch_review_v1.json')
PHASE_FILES=(*AUTHOR_FILES,ROOT_PRODUCER,SAVED_PRODUCER,'results/tark_release_catalog_saved_review_v1.json',
    'models/tark_release_catalog_draft_v1.json','models/tark_release_catalog_v1.json',*APPROVALS,RESULT,
    'results/tark_release_catalog_preservation_v1.json',*RAW_FILES)
INPUTS=(*FIXED_PINS,*AUTHOR_FILES,ROOT_PRODUCER,SAVED_PRODUCER)
LIMITS={'CPU_seconds':30,'whole_wall_seconds':100,'request_seconds':10,'RSS_bytes':268435456,
    'prelaunch_MemAvailable_bytes':7516192768,'live_MemAvailable_bytes':6442450944,'CPU_affinity':[0],'core_limit':0}


class GatewayError(ValueError):
    def __init__(self,code,status=None):self.code,self.status=code,status;super().__init__(code)


def need(condition,code):
    if not condition:raise GatewayError(code)


def encoded(value):return (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
def contract_digest(value):return hashlib.sha256(encoded(value)).hexdigest()
def read(path):return json.loads(Path(path).read_text())


def digest(path):
    checksum=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(65536),b''):checksum.update(block)
    return checksum.hexdigest()


def page_url(number):
    need(type(number) is int and number>=1,'PAGE_NUMBER')
    return URL+'?'+urllib.parse.urlencode({**FILTERS,**({'page':str(number)} if number>1 else {})})


def check_link(value,number):
    need(isinstance(value,str) and len(value)<=512 and '#' not in value
        and all(ord(char)>32 for char in value),'PAGINATION_LINK')
    parsed=urllib.parse.urlsplit(value)
    need(parsed.scheme=='https' and parsed.netloc=='tark.ensembl.org' and parsed.path=='/api/release/'
        and not parsed.fragment,'PAGINATION_SCOPE')
    pairs=urllib.parse.parse_qsl(parsed.query,keep_blank_values=True,strict_parsing=True)
    query=dict(pairs)
    need(len(query)==len(pairs) and set(query) in (set(FILTERS),set(FILTERS)|{'page'})
        and all(query.get(key)==val for key,val in FILTERS.items())
        and query.get('page','1')==str(number),'PAGINATION_QUERY')
    return page_url(number)


def unique_object(pairs):
    need(len({key for key,_ in pairs})==len(pairs),'DUPLICATE_JSON_KEY')
    return dict(pairs)


def parse_page(payload,number,expected_count=None):
    try:
        def no_number(value):raise GatewayError('JSON_NUMBER_TYPE')
        result=json.loads(payload.decode('utf-8',errors='strict'),object_pairs_hook=unique_object,
            parse_float=no_number,parse_constant=no_number)
    except (UnicodeError,json.JSONDecodeError):raise GatewayError('JSON_FORMAT') from None
    need(type(result) is dict and set(result)=={'count','next','previous','results'},'PAGE_SCHEMA')
    count=result['count'];rows=result['results']
    need(type(count) is int and count>=0 and (expected_count is None or count==expected_count)
        and type(rows) is list and len(rows)==min(10,max(0,count-(number-1)*10)),'PAGE_COUNT')
    for row in rows:
        need(type(row) is dict and set(row)==set(FIELDS),'RELEASE_FIELDS')
        for key,limit in (('assembly',128),('shortname',24),('description',256),('source',24)):
            need(row[key] is None or (type(row[key]) is str and len(row[key])<=limit),'RELEASE_FIELD_TYPE')
        if row['release_date'] is not None:
            need(type(row['release_date']) is str and re.fullmatch('[0-9]{4}-[0-9]{2}-[0-9]{2}',row['release_date']),'RELEASE_DATE')
            try:date.fromisoformat(row['release_date'])
            except ValueError:raise GatewayError('RELEASE_DATE') from None
    if count>number*10:result['next']=check_link(result['next'],number+1)
    else:need(result['next'] is None,'UNEXPECTED_NEXT_PAGE')
    if number==1:need(result['previous'] is None,'UNEXPECTED_PREVIOUS_PAGE')
    else:result['previous']=check_link(result['previous'],number-1)
    return result


def is_target(row):return tuple(row[key] for key in KEY_FIELDS)==('Ensembl','GRCh38','102')


def contracts():
    return {'schema':'tark_release_catalog_metadata_v1','source_commit':COMMIT,
        'repository':'https://github.com/Ensembl/tark','initial_url':page_url(1),'filters':dict(FILTERS),
        'source_configured_page_size':10,'serializer_fields':list(FIELDS),'nullable_fields':list(FIELDS),
        'release_key_fields':list(KEY_FIELDS),'target':['Ensembl','GRCh38','102'],
        'source_blobs':{'tark/release/drf/serializers.py':'a4d6114f28fd6b0e3508a4952b773177bfe9edb3',
            'tark/tark_drf/utils/drf_fields.py':'d63809f0a9a0bab2373530bd303461faf9082397',
            'tark/tark/settings/base.py':'2e810d1f411bd38328be5af5c30e4e46978aa8ae',
            'tark/release/drf/filters.py':'2927f6580dd8233bb0cbe7d1933c8f483d204750',
            'tark/tark_drf/utils/drf_filters.py':'c152de1355a12473ce2c2096df0defb2297a773f'},
        'source_and_assembly_filters':'case-insensitive substring; exact target checked independently',
        'database_snapshot_or_live_commit_equivalence_proved':False,'transcript_or_sequence_access_authorized':False}


def profile_contract():
    return {'schema':PHASE,'maximum_code_bytes':163840,'maximum_result_bytes':8192,
        'independent_saved_review_maximum_bytes':20480,'result_path':RESULT,'new_private_bytes':0,
        'maximum_pages':8,'maximum_page_bytes':32768,'maximum_raw_bytes':65536,
        'initial_url':page_url(1),'optional_raw_files':list(RAW_FILES),'limits':dict(LIMITS),
        'scope':'Release catalogue only; no schema/transcript/sequence endpoint, expansions, redirects, retries or fallback. Presence only from validated pages; completed walk is not a fixed database snapshot.'}


def require_plan(plan,frozen=True):
    need(all(plan.get(key)==value for key,value in profile_contract().items())
        and plan.get('status') in ('DRAFT','FROZEN') and plan.get('phase_files')==list(PHASE_FILES)
        and set(plan.get('input_sha256',{}))==set(INPUTS)
        and plan.get('metadata_contract_sha256')==contract_digest(contracts()),'PLAN_CONTRACT')
    if frozen:need(plan['status']=='FROZEN' and set(plan.get('approval_sha256',{}))==set(APPROVALS),'FROZEN_APPROVALS')


def authenticate(plan):
    need(all(plan['input_sha256'].get(name)==sha for name,sha in FIXED_PINS.items()),'FIXED_POLICY_PINS')
    for name,sha in plan['input_sha256'].items():
        path=ROOT/name
        need(not Path(name).is_absolute() and '..' not in Path(name).parts and path.is_file()
            and not path.is_symlink() and path.resolve().is_relative_to(ROOT) and digest(path)==sha,'INPUT_CHANGED')


def verify_approvals(plan):
    for name,sha in plan['approval_sha256'].items():
        need(name in APPROVALS and digest(ROOT/name)==sha and read(ROOT/name)['passed'] is True,'APPROVAL_CHANGED')


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None


def make_opener():return urllib.request.build_opener(NoRedirect()).open


@contextmanager
def deadline(seconds):
    previous=signal.getsignal(signal.SIGALRM);timer=signal.getitimer(signal.ITIMER_REAL);started=time.monotonic()
    def expired(*args):raise TimeoutError()
    signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,seconds)
    try:yield
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,previous)
        if timer[0]>0:signal.setitimer(signal.ITIMER_REAL,max(0,timer[0]-(time.monotonic()-started)),timer[1])


def capture_transport(response,record):
    record['status']=getattr(response,'status',getattr(response,'code',None))
    final=response.geturl();need(type(final) is str and len(final)<=512,'HTTP_FINAL_URL_BOUND')
    record['final_url']=final
    for key,maximum in (('Content-Type',128),('Content-Encoding',32),('Content-Length',24)):
        value=(response.headers or {}).get(key)
        need(value is None or (type(value) is str and len(value)<=maximum),'HTTP_HEADER_BOUND')
        record['headers'][key.lower()]=value
    value=record['headers']['content-length']
    need(value is None or value.isdigit(),'CONTENT_LENGTH')
    record['declared_length']=None if value is None else int(value)


def fetch_page(url,path,ledger,opener,record=None):
    record={} if record is None else record
    record.update(status=None,headers=dict.fromkeys(('content-type','content-encoding','content-length')),
        final_url=None,declared_length=None,EOF_observed=False,transport_complete=False)
    remaining=min(PAGE_CAP,RAW_CAP-ledger['bytes']);need(remaining>0,'RAW_TOTAL_CAP')
    request=urllib.request.Request(url,headers={'Accept':'application/json','Accept-Encoding':'identity'})
    response=None
    with path.open('xb') as output:
        try:
            with deadline(10):
                ledger['attempts']=ledger.get('attempts',0)+1
                response=opener(request,timeout=10)
                capture_transport(response,record)
                if response.status!=200:raise GatewayError('HTTP_STATUS',response.status)
                need(response.geturl()==url,'HTTP_URL_CHANGED')
                need(response.headers.get('Content-Encoding','identity').lower()=='identity'
                    and response.headers.get('Content-Type','').split(';')[0].strip().lower()=='application/json','HTTP_REPRESENTATION')
                length=response.headers.get('Content-Length')
                if length is not None:need(length.isdigit() and int(length)<=remaining,'CONTENT_LENGTH')
                received=0
                while received<remaining:
                    amount=min(8192,remaining-received)
                    try:chunk=response.read(amount)
                    except http.client.IncompleteRead as error:
                        chunk=error.partial
                        need(type(chunk) is bytes and len(chunk)<=amount,'HTTP_READ_CONTRACT')
                        output.write(chunk);ledger['bytes']+=len(chunk)
                        raise GatewayError('HTTP_INCOMPLETE') from None
                    need(type(chunk) is bytes and len(chunk)<=amount,'HTTP_READ_CONTRACT')
                    if not chunk:
                        record['EOF_observed']=True
                        need(length is None or received==int(length),'CONTENT_LENGTH_MISMATCH')
                        record['transport_complete']=True
                        return
                    output.write(chunk);received+=len(chunk);ledger['bytes']+=len(chunk)
                raise GatewayError('EOF_NOT_PROVED_WITHIN_CAP')
        except GatewayError as error:
            if error.status is None and response is not None:error.status=response.status
            raise
        except urllib.error.HTTPError as error:
            capture_transport(error,record)
            raise GatewayError('HTTP_STATUS',error.code) from None
        except TimeoutError:raise GatewayError('HTTP_TIMEOUT',response.status if response is not None else None) from None
        except urllib.error.URLError:raise GatewayError('HTTP_OPEN') from None
        finally:
            output.flush();os.fsync(output.fileno())
            if response is not None:response.close()


def collect(plan,opener=None):
    opener=make_opener() if opener is None else opener
    directory=ROOT/Path(RAW_FILES[0]).parent
    need(not directory.exists() and not directory.is_symlink(),'FRESH_RAW_DIRECTORY')
    directory.mkdir(parents=True,mode=0o700)
    ledger={'bytes':0};seen=set();count=None;url=page_url(1)
    result={'catalogue_success':False,'catalogue_complete':False,'target_present':None,'target_observed':False,
        'database_snapshot_equivalence_proved':False,'live_source_commit_verified':False,'pages':[],
        'rows_validated':0,'exact_Ensembl_source_rows':0,'other_source_rows':0,'failure':None}
    for number,name in enumerate(RAW_FILES,1):
        record={'page':number,'url':url,'raw_path':name,'status':None,'validated':False}
        path=ROOT/name
        try:
            resources(plan)
            fetch_page(url,path,ledger,opener,record)
            parsed=parse_page(path.read_bytes(),number,count)
            keys=[tuple(row[key] for key in KEY_FIELDS) for row in parsed['results']]
            need(len(set(keys))==len(keys) and not seen.intersection(keys),'DUPLICATE_RELEASE_KEY')
            seen.update(keys);count=parsed['count']
            record.update(validated=True,row_count=len(keys))
            result['rows_validated']+=len(keys)
            exact=sum(row['source']=='Ensembl' for row in parsed['results'])
            result['exact_Ensembl_source_rows']+=exact;result['other_source_rows']+=len(keys)-exact
            result['target_observed'] |= any(is_target(row) for row in parsed['results'])
            if parsed['next'] is None:
                need(result['rows_validated']==count,'CATALOGUE_COUNT')
                result.update(catalogue_success=True,catalogue_complete=True)
            else:url=parsed['next']
        except Exception as error:
            result['failure']={'code':error.code if isinstance(error,GatewayError) else 'UNEXPECTED_'+type(error).__name__,
                'page':number}
            if getattr(error,'status',None) is not None:record['status']=error.status
        finally:
            record.update(bytes=path.stat().st_size if path.exists() else 0,sha256=digest(path) if path.exists() else None)
            result['pages'].append(record)
        if result['failure'] or result['catalogue_complete']:break
    if not result['catalogue_complete'] and result['failure'] is None:result['failure']={'code':'PAGE_LIMIT','page':MAX_PAGES}
    result['raw_bytes']=ledger['bytes'];result['HTTP_GET_attempts']=ledger.get('attempts',0);result['reported_count']=count
    result['target_present']=True if result['target_observed'] else (False if result['catalogue_complete'] else None)
    result['absence_scope']='not_observed_in_completed_validated_walk' if result['target_present'] is False else 'no_database_absence_claim'
    return result


def resources(plan,extra=0,prelaunch=False):
    policy=read(ROOT/POLICY)
    code=sum((ROOT/name).stat().st_size for name in PHASE_FILES if (ROOT/name).is_file())+extra
    future=163840-code+policy['reserved_future_output_bytes']+sum(row['remaining_bytes']
        for name,row in policy['open_phases'].items() if name!=PHASE)
    project=sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())+extra
    memory=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    usage=resource.getrusage(resource.RUSAGE_SELF)
    need(0<=code<=163840 and project+future<policy['maximum_project_path_visible_bytes']
        and shutil.disk_usage(ROOT).free-extra-future-sum(policy['new_private_caches'].values())>=1073741824
        and memory>=(7 if prelaunch else 6)*1073741824 and usage.ru_maxrss*1024<=268435456
        and usage.ru_utime+usage.ru_stime<=30,'RESOURCE_LIMIT')


def run(protocol,expected):
    plan=read(protocol);require_plan(plan);authenticate(plan);verify_approvals(plan)
    need(digest(protocol)==expected,'PROTOCOL_CHANGED')
    output=ROOT/RESULT;need(not output.exists() and not output.is_symlink(),'FRESH_RESULT')
    os.umask(0o077);os.sched_setaffinity(0,{0})
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(30,30))
    resources(plan,prelaunch=True)
    result={'schema':'tark_release_catalog_result_v1','passed':False,'protocol_sha256':expected,
        'input_sha256':plan['input_sha256'],'approval_sha256':plan['approval_sha256'],
        'metadata_contract_sha256':plan['metadata_contract_sha256'],'new_private_bytes':0,
        'transcript_schema_sequence_requests':0,'redirects_retries_fallbacks':0}
    started=time.monotonic()
    try:
        result.update(collect(plan));authenticate(plan);verify_approvals(plan)
        need(digest(protocol)==expected,'PROTOCOL_CHANGED_AFTER')
        result['all_input_pins_unchanged_after']=True;result['passed']=result['catalogue_success']
        resources(plan,extra=len(encoded(result)))
    except Exception as error:
        result.update(passed=False,failure={'code':error.code if isinstance(error,GatewayError) else 'UNEXPECTED_'+type(error).__name__})
    result['elapsed_seconds']=time.monotonic()-started;payload=encoded(result)
    if len(payload)>8192:
        result={key:result[key] for key in ('schema','protocol_sha256','input_sha256','approval_sha256','metadata_contract_sha256')}
        result.update(passed=False,failure={'code':'RESULT_CAP'},candidate_bytes=len(payload),candidate_sha256=hashlib.sha256(payload).hexdigest())
        payload=encoded(result)
    need(len(payload)<=8192 and sum((ROOT/name).stat().st_size for name in PHASE_FILES if (ROOT/name).is_file())+len(payload)<=163840,'HARD_OUTPUT_CAP')
    with output.open('xb') as stream:stream.write(payload);stream.flush();os.fsync(stream.fileno())
    print(json.dumps({'passed':result['passed'],'result_sha256':digest(output)}))
    return int(not result['passed'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--sha256',required=True)
    args=parser.parse_args();raise SystemExit(run(args.run,args.sha256))
