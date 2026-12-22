"""Bounded source-only construction-code intake; never execute captured members."""
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import runpy
import shutil
import signal
import stat
import sys
import time
import unittest
from types import FunctionType
from urllib import error, parse, request
import zipfile



ROOT=Path(__file__).resolve().parents[1]
PHASE='bouhaddou2018_construction_code_v1'
SELF='scripts/capture_bouhaddou2018_construction_code_v1.py'
NOTE='docs/BOUHADDOU2018_CONSTRUCTION_CODE_V1_PLAN.md'
POLICY='results/resource_budget_phase_v126.json'
POLICY_SHA='919b94ce8ec30768a161b1c814f7b02eb58c332b597e9577d5951274e9ddc776'
INDEX='results/bouhaddou2018_construction_archive_index_v1.json'
INDEX_SHA='97a10335ea1dfe8470bf28d00ba25852befe03ec6afbe894acdb5c7cbf4e88cf'
AUDITOR='code_history/review_bouhaddou2018_construction_code_v1.py'
ROOT_PRODUCER='code_history/review_bouhaddou2018_construction_code_root_v1.py'
DRAFT='models/bouhaddou2018_construction_code_draft_v1.json'
FINAL='models/bouhaddou2018_construction_code_v1.json'
PEER_REVIEW='results/bouhaddou2018_construction_code_prelaunch_v1.json'
ROOT_REVIEW='results/bouhaddou2018_construction_code_root_v1.json'
RESULT='results/bouhaddou2018_construction_code_v1.json'
SAVED_REVIEW='results/bouhaddou2018_construction_code_independent_v1.json'
FINDINGS='docs/BOUHADDOU2018_CONSTRUCTION_CODE_V1_FINDINGS.md'
CLOSURE='results/bouhaddou2018_construction_code_preservation_v1.json'
LOG='runs/bouhaddou2018_construction_code_v1.log'
EXIT='runs/bouhaddou2018_construction_code_v1_exit.json'
OUTPUT_DIR='runs/bouhaddou2018_construction_code_v1'
BASE='code_Pub_Nov2017_FINAL_Revised/'
SELECTED={BASE+'RunPrep.m':7400,BASE+'PARCDL_rateconstants_sd.m':2131,
          BASE+'RunInitialize.m':14571,BASE+'CalcVolumeParams.m':244}
RAW_FILES=tuple(OUTPUT_DIR+'/'+name.rsplit('/',1)[1] for name in SELECTED)
PHASE_FILES=(SELF,NOTE,AUDITOR,SAVED_REVIEW,ROOT_PRODUCER,DRAFT,FINAL,PEER_REVIEW,
             ROOT_REVIEW,RESULT,*RAW_FILES,FINDINGS,CLOSURE,LOG,EXIT)
AUTHOR_FILES=(SELF,NOTE)
INPUTS=(POLICY,INDEX,SELF,NOTE,AUDITOR,ROOT_PRODUCER)
FIXED_PINS={POLICY:POLICY_SHA,INDEX:INDEX_SHA}
URL='https://journals.plos.org/ploscompbiol/article/file?id=10.1371/journal.pcbi.1005985.s011&type=supplementary'
CANONICAL='https://corpus-prod.f505aadad1e46610c8f8563037eb3c4b.r2.cloudflarestorage.com/10.1371/journal.pcbi.1005985/2/pcbi.1005985.s011.zip'
ARCHIVE_BYTES=2605104
ARCHIVE_SHA='bb949cd693f744e6472e84143ff7e141a6b0f6e66d897fe40fcfe9ac43621524'
LIMITS={'CPU_seconds':15,'acquisition_seconds':15,'work_wall_seconds':25,'whole_wall_seconds':35,
        'RSS_bytes':268435456,'CPU_affinity':[0],'core_limit':0,
        'prelaunch_MemAvailable_bytes':7516192768,'live_MemAvailable_bytes':6442450944}


def require(condition,code):
    if not condition:raise ValueError(code)


def digest(payload):return hashlib.sha256(payload).hexdigest()


def encoded(value):
    return (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def read(path):
    def unique(pairs):
        value={}
        for key,item in pairs:
            require(key not in value,'DUPLICATE_JSON_KEY');value[key]=item
        return value
    return json.loads(Path(path).read_bytes(),object_pairs_hook=unique,
                      parse_constant=lambda _:require(False,'NONFINITE_JSON'))


def failure(error_value):
    # URLs can contain publisher credentials. Never serialize exception text.
    code=str(error_value) if type(error_value) is ValueError else type(error_value).__name__
    if not code or any(c not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789' for c in code):
        code=type(error_value).__name__
    return {'type':type(error_value).__name__,'code':code}


def allowed_redirect(url):
    observed=parse.urlsplit(url);accepted=parse.urlsplit(CANONICAL)
    return (observed.scheme,observed.netloc,observed.path)==(accepted.scheme,accepted.netloc,accepted.path) and not observed.fragment


@contextmanager
def request_deadline(seconds,clock=time.monotonic,get_timer=None,set_timer=None,set_handler=None):
    get_timer=get_timer or (lambda:signal.getitimer(signal.ITIMER_REAL))
    set_timer=set_timer or (lambda delay,interval=0.:signal.setitimer(signal.ITIMER_REAL,delay,interval))
    set_handler=set_handler or (lambda handler:signal.signal(signal.SIGALRM,handler))
    start=clock();outer,interval=get_timer();outer_due=start+outer if outer else None
    previous=None
    def restore():
        if previous is not None:set_handler(previous)
        set_timer(max(.001,outer_due-clock()) if outer_due is not None else 0.,interval)
    def expired(*_):
        restore();raise TimeoutError('ACQUISITION_DEADLINE')
    previous=set_handler(expired)
    set_timer(min(seconds,outer) if outer else seconds)
    try:yield restore
    finally:restore()


def acquire(opener=None,expected_bytes=ARCHIVE_BYTES,clock=time.monotonic):
    """One RAM transfer, with a one-byte oversize sentinel; never persist ZIP bytes."""
    class NoRedirect(request.HTTPRedirectHandler):
        def redirect_request(self,*args):return None
    if opener is None:opener=request.build_opener(NoRedirect()).open
    started=clock();chunks=[];current=URL;response=None
    record={'HTTP_calls':0,'status':None,'redirect_followed':False,'eof':False,
            'received_bytes':0,'raw_sha256':digest(b''),'failure':None,'request_elapsed_seconds':0.,
            'final_canonical_URL':None,'response_headers':None}
    def remaining():
        value=15-(clock()-started);require(value>0,'ACQUISITION_DEADLINE');return min(5.,value)
    try:
        with request_deadline(15,clock) as restore:
            for attempt in range(2):
                try:
                    timeout=remaining();record['HTTP_calls']+=1
                    try:response=opener(request.Request(current,headers={'Accept-Encoding':'identity'}),timeout=timeout)
                    except error.HTTPError as observed:response=observed
                    remaining();require(response.geturl()==current,'UNEXPECTED_FINAL_URL')
                    status=response.status;record['status']=status
                    if status in (301,302,303,307,308):
                        require(attempt==0,'REDIRECT_COUNT')
                        location=response.headers.get('Location');require(type(location) is str and allowed_redirect(location),'REDIRECT_SCOPE')
                        current=location;record['redirect_followed']=True
                        continue
                    require(status==200,'HTTP_STATUS')
                    headers={k:response.headers.get(k) for k in ('Content-Type','Content-Encoding','Content-Length')}
                    bounds={'Content-Type':128,'Content-Encoding':32,'Content-Length':24}
                    require(all(v is None or type(v) is str and len(v.encode())<=bounds[k] for k,v in headers.items()),'HTTP_HEADERS')
                    require((headers['Content-Type'] or '').split(';',1)[0].strip().lower() in
                            ('application/zip','application/x-zip-compressed','application/octet-stream','binary/octet-stream') and
                            (headers['Content-Encoding'] or '').strip().lower() in ('','identity'),'HTTP_REPRESENTATION')
                    declared=headers['Content-Length']
                    require(declared is None or declared.isascii() and declared.isdecimal() and int(declared)<=expected_bytes,'CONTENT_LENGTH')
                    record['response_headers']=headers;record['final_canonical_URL']=CANONICAL if attempt else URL
                    while sum(map(len,chunks))<=expected_bytes:
                        remaining();count=min(65536,expected_bytes+1-sum(map(len,chunks)))
                        block=response.read(count)
                        require(type(block) is bytes and len(block)<=count,'HTTP_READ_BOUND')
                        if block:chunks.append(block)
                        remaining()
                        if not block:record['eof']=True;break
                    require(record['eof'] and sum(map(len,chunks))==expected_bytes,'ARCHIVE_SIZE_OR_EOF')
                    require(declared is None or int(declared)==expected_bytes,'CONTENT_LENGTH_MISMATCH')
                    break
                except BaseException:
                    restore();raise
                finally:
                    if response is not None:response.close();response=None
            remaining();require(record['eof'],'NO_COMPLETE_RESPONSE')
    except Exception as observed:record['failure']=failure(observed)
    payload=b''.join(chunks);record.update(received_bytes=len(payload),raw_sha256=digest(payload),
                                        request_elapsed_seconds=float(clock()-started))
    if record['request_elapsed_seconds']>=15 and record['failure'] is None:
        record['failure']={'type':'TimeoutError','code':'ACQUISITION_DEADLINE'}
    return record,payload


def directory_row(item):
    return {'path':item.filename,'compressed_bytes':item.compress_size,'uncompressed_bytes':item.file_size,
            'CRC32':format(item.CRC,'08x'),'method':item.compress_type}


def select_members(payload,index,expected_bytes=ARCHIVE_BYTES,expected_sha=ARCHIVE_SHA,specs=SELECTED):
    # This barrier is deliberately before even constructing ZipFile.
    require(type(payload) is bytes and len(payload)==expected_bytes and digest(payload)==expected_sha,'ARCHIVE_IDENTITY')
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        entries=archive.infolist();require([directory_row(item) for item in entries]==index['entries'],'ORDERED_DIRECTORY')
        require(len({item.filename for item in entries})==len(entries),'DUPLICATE_MEMBER')
        selected={}
        for name,size in specs.items():
            item=archive.getinfo(name)
            require(item.file_size==size and not item.is_dir() and item.compress_type==8 and not item.flag_bits&1,'SELECTED_MEMBER')
            with archive.open(item) as member:content=member.read(size+1)
            require(len(content)==size,'SELECTED_SIZE');selected[name]=content
    return selected


def audited_selection(payload,index,auditor,expected_bytes=ARCHIVE_BYTES,expected_sha=ARCHIVE_SHA,specs=SELECTED):
    selected=select_members(payload,index,expected_bytes,expected_sha,specs)
    proof=auditor(payload,index,selected)
    require(type(proof) is dict and proof.get('passed') is True,'INDEPENDENT_AUDIT')
    return selected,proof



def contracts():
    return {'schema':PHASE+'_metadata','phase':PHASE,'phase_files':list(PHASE_FILES),
        'limits':LIMITS,'publisher_URL':URL,'canonical_redirect_URL':CANONICAL,
        'archive_bytes':ARCHIVE_BYTES,'archive_sha256':ARCHIVE_SHA,'directory_index':INDEX,
        'directory_index_sha256':INDEX_SHA,'directory_entries':79,'selected_members':SELECTED,
        'maximum_HTTP_requests':2,'maximum_redirects':1,'retries':0,
        'maximum_RAM_archive_prefix_bytes':ARCHIVE_BYTES+1,'archive_retained':False,
        'independent_RAM_membership_audit_required':True,'new_private_bytes':0,
        'upstream_code_execution_calls':0,'workbook_members_opened':0,'parameter_adoption':False,
        'maximum_complete_bytes':131072,'partition':{
            'author_plan_embedded_tests':32768,'independent_including_receipt':16384,'root':12288,
            'profiles':12288,'result':8192,'four_literal_members':24576,'findings':8192,
            'closure':8192,'log_exit':4096,'unassigned':4096}}


def profile_contract():return contracts()


def identity(name):
    require(type(name) is str and not Path(name).is_absolute() and '..' not in Path(name).parts,'RELATIVE_PATH')
    path=ROOT/name;item=path.lstat()
    require(path.resolve()==path
            and stat.S_ISREG(item.st_mode) and item.st_nlink==1 and item.st_uid==os.getuid(),'OWNED_REGULAR_PATH')
    return {'bytes':item.st_size,'sha256':digest(path.read_bytes()),'mode':stat.S_IMODE(item.st_mode)}


def verify_map(mapping):
    require(type(mapping) is dict,'INPUT_MAP')
    for name,expected in mapping.items():
        require(type(expected) is str and len(expected)==64 and all(c in '0123456789abcdef' for c in expected)
                and identity(name)['sha256']==expected,'PUBLIC_PIN')


def require_plan(plan,frozen=False):
    require(plan.get('schema')==PHASE+'_plan' and plan.get('phase')==PHASE and
            plan.get('status')==('FROZEN' if frozen else 'DRAFT') and
            plan.get('metadata_contract_sha256')==digest(encoded(contracts())) and
            encoded(plan.get('contract'))==encoded(contracts()) and
            set(plan.get('input_sha256',{}))==set(INPUTS),'PLAN_CONTRACT')
    require(all(plan['input_sha256'].get(name)==value for name,value in FIXED_PINS.items()),'FIXED_PINS')
    require(set(plan.get('approval_sha256',{}))==({PEER_REVIEW,ROOT_REVIEW} if frozen else set()),'APPROVAL_SCOPE')


def authenticate(plan,libraries=False):
    require(libraries is False,'NO_INSTALLED_LIBRARY_ACCESS')
    require_plan(plan,plan.get('status')=='FROZEN');verify_map(plan['input_sha256'])
    index=read(ROOT/INDEX)
    require(index.get('passed') is True and index.get('source_url')==URL and
            index.get('sanitized_final_url')==CANONICAL and index.get('network_bytes')==ARCHIVE_BYTES and
            index.get('sha256')==ARCHIVE_SHA and len(index.get('entries',[]))==79,'ACCEPTED_INDEX')
    return index


def verify_approvals(plan,plan_sha,peer_sha):
    require_plan(plan,True);verify_map({FINAL:plan_sha,**plan['approval_sha256']})
    require(plan['approval_sha256'][PEER_REVIEW]==peer_sha,'PEER_SHA')
    draft_sha=identity(DRAFT)['sha256'];metadata=plan['metadata_contract_sha256']
    peer=read(ROOT/PEER_REVIEW);root_review=read(ROOT/ROOT_REVIEW);draft=read(ROOT/DRAFT)
    require(peer.get('passed') is True and root_review.get('passed') is True and
            all(row.get('draft_sha256')==draft_sha and row.get('metadata_contract_sha256')==metadata
                for row in (peer,root_review)) and root_review.get('peer_sha256')==peer_sha,'ACYCLIC_APPROVALS')
    require_plan(draft,False)
    require(encoded(plan)==encoded({**draft,'status':'FROZEN','approval_sha256':plan['approval_sha256']}),'FINAL_DELTA')


def resources(plan=None,extra=0,pre=True,target=RESULT):
    """Only this open phase receives credit; closed parent files are nonphase bytes."""
    require(type(extra) is int and extra>=0 and target in PHASE_FILES,'NEXT_WRITE')
    require(identity(POLICY)['sha256']==POLICY_SHA,'POLICY_SHA')
    policy=read(ROOT/POLICY);scope=policy[PHASE+'_scope']
    require(scope['phase_files']==list(PHASE_FILES) and scope['maximum_complete_bytes']==131072,'RESOURCE_SCOPE')
    sizes={};inodes=set()
    for name in PHASE_FILES:
        path=ROOT/name
        if not path.exists():require(not path.is_symlink(),'DANGLING_OWNED_LINK');continue
        item=path.lstat();identity(name)
        require((item.st_dev,item.st_ino) not in inodes,'HARDLINK_ALIAS')
        inodes.add((item.st_dev,item.st_ino));sizes[name]=item.st_size
    if (ROOT/OUTPUT_DIR).exists():
        directory=ROOT/OUTPUT_DIR;item=directory.lstat()
        require(item.st_uid==os.getuid() and stat.S_IMODE(item.st_mode)==0o700 and directory.resolve()==directory and directory.is_dir() and not directory.is_symlink() and
                set(p.name for p in directory.iterdir())<=set(Path(n).name for n in RAW_FILES),'OUTPUT_DIRECTORY')
    pending={**sizes};pending[target]=pending.get(target,0)+extra
    groups=((AUTHOR_FILES,32768),((AUDITOR,SAVED_REVIEW),16384),((ROOT_PRODUCER,),12288),
            ((DRAFT,FINAL,PEER_REVIEW,ROOT_REVIEW),12288),((RESULT,),8192),(RAW_FILES,24576),
            ((FINDINGS,),8192),((CLOSURE,),8192),((LOG,EXIT),4096))
    require(sum(pending.values())<=131072 and all(sum(pending.get(n,0) for n in names)<=cap for names,cap in groups),'PHASE_COMPONENT_CAP')
    # Scan nonphase files separately, so an append cannot be counted twice.
    excluded=set(PHASE_FILES)
    nonphase=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file() and p.relative_to(ROOT).as_posix() not in excluded)
    future=sum(r['remaining_bytes'] for r in policy['open_phases'].values())
    future+=policy['reserved_future_output_bytes']+sum(policy['new_private_caches'].values())
    require(PHASE in policy['open_phases'] and policy['open_phases'][PHASE]['remaining_bytes']==131072,'OPEN_PHASE_RESERVE')
    memory=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    usage=resource.getrusage(resource.RUSAGE_SELF)
    require(nonphase+future<=policy['maximum_project_path_visible_bytes'] and
            shutil.disk_usage(ROOT).free-future-extra>=policy['minimum_filesystem_free_bytes'] and
            memory>=LIMITS['prelaunch_MemAvailable_bytes' if pre else 'live_MemAvailable_bytes'] and
            usage.ru_maxrss*1024<=LIMITS['RSS_bytes'] and usage.ru_utime+usage.ru_stime<15 and
            os.sched_getaffinity(0)=={0} and resource.getrlimit(resource.RLIMIT_CORE)==(0,0),'RESOURCE_ENVELOPE')
    return {'phase_bytes':sum(sizes.values()),'project_upper':nonphase+future,'free_lower':shutil.disk_usage(ROOT).free-future}


def write_new(name,payload,mode=0o600):
    resources(extra=len(payload),pre=False,target=name)
    path=ROOT/name
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
    with os.fdopen(fd,'wb') as stream:
        require(stream.write(payload)==len(payload),'SHORT_WRITE');stream.flush()
        os.fchmod(stream.fileno(),mode);os.fsync(stream.fileno())


def main(plan_sha,peer_sha):
    started=time.monotonic();os.umask(0o077);os.sched_setaffinity(0,{0})
    resource.setrlimit(resource.RLIMIT_CPU,(15,15));resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    def expired(*_):raise TimeoutError('WORK_OR_WHOLE_DEADLINE')
    previous=signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,25)
    def final_deadline():signal.setitimer(signal.ITIMER_REAL,max(.001,started+35-time.monotonic()))
    report={'schema':PHASE+'_result','passed':False,'failure':None,'protocol_sha256':plan_sha,
            'peer_sha256':peer_sha,'capture':None,'selected':{},'independent_audit_sha256':None,
            'all_public_pins_unchanged_after':False,'selected_files_unchanged_after':False,
            'archive_retained':False,'new_private_bytes':0,'upstream_code_execution_calls':0,
            'workbook_members_opened':0,'parameter_adoption':False}
    before=None;plan=None
    try:
        verify_map({FINAL:plan_sha});plan=read(ROOT/FINAL);verify_approvals(plan,plan_sha,peer_sha)
        index=authenticate(plan);resources(plan,pre=True)
        report.update(metadata_contract_sha256=plan['metadata_contract_sha256'],input_sha256=plan['input_sha256'],
                      approval_sha256=plan['approval_sha256'])
        require(all(not (ROOT/n).exists() and not (ROOT/n).is_symlink() for n in (*RAW_FILES,RESULT,SAVED_REVIEW))
                and not (ROOT/OUTPUT_DIR).exists() and not (ROOT/OUTPUT_DIR).is_symlink(),'FRESH_OUTPUTS')
        before={name:identity(name) for name in (*INPUTS,DRAFT,FINAL,PEER_REVIEW,ROOT_REVIEW)}
        auditor_namespace=runpy.run_path(str(ROOT/AUDITOR),run_name='held_independent_RAM_auditor')
        capture,payload=acquire();report['capture']=capture
        require(capture['failure'] is None,'CAPTURE_FAILED')
        selected,proof=audited_selection(payload,index,auditor_namespace['audit'])
        require(proof.get('schema')=='bouhaddou2018_construction_code_audit_v1' and
                proof.get('whole_bytes')==ARCHIVE_BYTES and proof.get('whole_sha256')==ARCHIVE_SHA,'AUDIT_CONTEXT')
        proof_payload=encoded({'audit':proof,'auditor_sha256':plan['input_sha256'][AUDITOR],
                               'protocol_sha256':plan_sha})
        write_new(SAVED_REVIEW,proof_payload);report['independent_audit_sha256']=digest(proof_payload)
        (ROOT/OUTPUT_DIR).mkdir(mode=0o700)
        for name,content in selected.items():
            output=OUTPUT_DIR+'/'+name.rsplit('/',1)[1];write_new(output,content,0o400)
            report['selected'][name]={'output':output,**identity(output)}
        del payload,selected
        report['passed']=True
    except Exception as observed:report['passed']=False;report['failure']=failure(observed)
    finally:final_deadline()
    try:
        require(before is not None and all(identity(n)==row for n,row in before.items()),'PUBLIC_PRESERVATION')
        report['all_public_pins_unchanged_after']=True
        require(all(identity(row['output'])=={k:row[k] for k in ('bytes','sha256','mode')}
                    for row in report['selected'].values()),'SELECTED_PRESERVATION')
        report['selected_files_unchanged_after']=True
        if report['passed']:
            require(len(report['selected'])==4 and all(row['mode']==0o400 for row in report['selected'].values()) and
                    identity(SAVED_REVIEW)['sha256']==report['independent_audit_sha256'],'COMPLETE_OUTPUT_BINDING')
        resources(plan,pre=False)
    except Exception as observed:
        report['passed']=False;report['final_check_failure']=failure(observed)
    report['elapsed_seconds']=time.monotonic()-started
    if report['elapsed_seconds']>=35:report['passed']=False;report['terminal_limit_failure']=True
    payload=encoded(report)
    if len(payload)>8192:
        report={**report,'passed':False,'pre_publication_failure':report.get('failure'),
                'failure':{'code':'RESULT_CAP'},'capture':None,'candidate_bytes':len(payload),'candidate_sha256':digest(payload)}
        payload=encoded(report)
    require(len(payload)<=8192,'RESULT_CAP');write_new(RESULT,payload)
    signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,previous)
    return 0 if report['passed'] else 1


class ManufacturedTests(unittest.TestCase):
    def fixture(self):
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('code/a.m',b'first\r\n')
            archive.writestr('code/closed.xlsx',b'closed')
            archive.writestr('code/b.m',b'second\n')
        payload=stream.getvalue()
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            rows=[directory_row(item) for item in archive.infolist()]
        specs={'code/a.m':7,'code/b.m':7}
        return payload,{'entries':rows},specs

    def test_identity_barrier_and_selection(self):
        payload,index,specs=self.fixture()
        selected=select_members(payload,index,len(payload),digest(payload),specs)
        self.assertEqual(selected,{'code/a.m':b'first\r\n','code/b.m':b'second\n'})
        with self.assertRaisesRegex(ValueError,'ARCHIVE_IDENTITY'):
            select_members(payload,index,len(payload),'0'*64,specs)
        bad=json.loads(json.dumps(index));bad['entries'][0]['CRC32']='00000000'
        with self.assertRaisesRegex(ValueError,'ORDERED_DIRECTORY'):
            select_members(payload,bad,len(payload),digest(payload),specs)

    def test_redirect_scope_and_request_cap(self):
        calls=[]
        class Response:
            def __init__(self,status,url,headers,body=b''):
                self.status=status;self.url=url;self.headers=headers;self.body=io.BytesIO(body)
            def geturl(self):return self.url
            def read(self,n):return self.body.read(n)
            def close(self):pass
        def opener(req,timeout):
            calls.append(req.full_url)
            if len(calls)==1:return Response(302,req.full_url,{'Location':CANONICAL+'?signature=private'})
            return Response(200,req.full_url,{'Content-Type':'application/zip','Content-Length':'3'},b'zip')
        record,payload=acquire(opener,expected_bytes=3)
        self.assertIsNone(record['failure']);self.assertEqual(payload,b'zip')
        self.assertEqual(record['HTTP_calls'],2);self.assertEqual(len(calls),2)
        self.assertNotIn('signature',json.dumps(record));self.assertTrue(record['eof'])
        self.assertFalse(allowed_redirect(CANONICAL+'/extra'))
        self.assertFalse(allowed_redirect('http:'+CANONICAL[6:]))
        self.assertFalse(allowed_redirect(CANONICAL+'#fragment'))
        def hostile(req,timeout):return Response(302,req.full_url,{'Location':'https://example.com/archive.zip'})
        rejected,_=acquire(hostile,expected_bytes=3)
        self.assertIsNotNone(rejected['failure']);self.assertEqual(rejected['HTTP_calls'],1)

    def test_transport_failure_and_size(self):
        class Response:
            status=200;headers={'Content-Type':'application/zip'}
            def __init__(self,url):self.url=url;self.body=io.BytesIO(b'abcd')
            def geturl(self):return self.url
            def read(self,n):return self.body.read(n)
            def close(self):pass
        record,payload=acquire(lambda req,timeout:Response(req.full_url),expected_bytes=3)
        self.assertIsNotNone(record['failure']);self.assertEqual(len(payload),4)
        self.assertFalse(record['eof']);self.assertEqual(record['HTTP_calls'],1)
        def broken(req,timeout):raise OSError('open failure')
        record,payload=acquire(broken,expected_bytes=3)
        self.assertEqual(record['HTTP_calls'],1);self.assertEqual(payload,b'')
        self.assertIsNotNone(record['failure'])
        class CloseFailure(Response):
            def close(self):raise OSError('private query must not escape')
        record,payload=acquire(lambda req,timeout:CloseFailure(req.full_url),expected_bytes=4)
        self.assertTrue(record['eof']);self.assertIsNotNone(record['failure'])
        self.assertNotIn('private',json.dumps(record))
        clock=[0.]
        class Dribble(Response):
            def read(self,n):clock[0]=16.;return super().read(n)
        record,prefix=acquire(lambda req,timeout:Dribble(req.full_url),expected_bytes=4,clock=lambda:clock[0])
        self.assertIsNotNone(record['failure']);self.assertEqual(record['request_elapsed_seconds'],16.)
        self.assertEqual(prefix,b'abcd');self.assertEqual(record['received_bytes'],4)
        self.assertEqual(record['raw_sha256'],digest(prefix))

    def test_audit_before_publication_and_no_promotion(self):
        payload,index,specs=self.fixture();calls=[]
        def auditor(raw,accepted,selected):
            calls.append(('audit',raw is payload,len(selected)));return {'passed':False}
        with self.assertRaisesRegex(ValueError,'INDEPENDENT_AUDIT'):
            audited_selection(payload,index,auditor,len(payload),digest(payload),specs)
        self.assertEqual(calls,[('audit',True,2)])
        def good(raw,accepted,selected):return {'passed':True,'whole_sha256':digest(raw)}
        selected,proof=audited_selection(payload,index,good,len(payload),digest(payload),specs)
        self.assertEqual(proof['whole_sha256'],digest(payload));self.assertEqual(len(selected),2)

    def test_static_contract_and_approval_scope(self):
        contract=contracts();self.assertEqual(len(set(PHASE_FILES)),18)
        self.assertEqual(sum(contract['partition'].values()),131072)
        self.assertEqual(json.loads(encoded(contract)),contract)
        self.assertTrue(encoded(contract).endswith(b'\n'))
        plan={'schema':PHASE+'_plan','phase':PHASE,'status':'DRAFT','contract':contract,
              'metadata_contract_sha256':digest(encoded(contract)),
              'input_sha256':{**dict.fromkeys(INPUTS,'1'*64),**FIXED_PINS},'approval_sha256':{}}
        require_plan(plan)
        plan['approval_sha256']={'unregistered':'1'*64}
        with self.assertRaisesRegex(ValueError,'APPROVAL_SCOPE'):require_plan(plan)
        # Isolate the owned function with fake readers; never mutate its globals.
        touched=[]
        def identify(name):
            if name==DRAFT:raise ValueError('DRAFT_NOT_REGULAR')
            return {}
        context={**verify_approvals.__globals__,'require_plan':lambda *a:None,'verify_map':lambda *a:None,
                 'identity':identify,'read':lambda n:touched.append(Path(n).relative_to(ROOT).as_posix()) or {}}
        copied=FunctionType(verify_approvals.__code__,context)
        with self.assertRaisesRegex(ValueError,'DRAFT_NOT_REGULAR'):
            copied({'approval_sha256':{PEER_REVIEW:'peer'},'metadata_contract_sha256':'meta'},'final','peer')
        self.assertNotIn(DRAFT,touched)

    def test_deadline_restores_outer_timer(self):
        # No sleeps: advance a fake monotonic clock through an injected callback.
        class Alarm:
            now=10.;handler='outer';timer=(30.,0.)
            def get(self):return self.timer
            def set(self,seconds,interval=0.):self.timer=(seconds,interval)
            def signal(self,handler):old=self.handler;self.handler=handler;return old
        alarm=Alarm()
        with request_deadline(15,lambda:alarm.now,alarm.get,alarm.set,alarm.signal):
            self.assertEqual(alarm.timer,(15,0.));alarm.now=26.
        self.assertEqual(alarm.handler,'outer');self.assertEqual(alarm.timer,(14.,0.))


if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:unittest.main(argv=[sys.argv[0]])
    else:raise SystemExit(main(*sys.argv[1:]))
