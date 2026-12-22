"""Fresh, separately reviewed stages around the immutable Ram v1 primitives."""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import resource
import shutil
import stat
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
CORE_PATH='scripts/ram_schema_access.py'
CORE_SHA='7a43ba75f3bc440d1cc9678255a17abd64f8bb6d88d678c3ab8132af004d25c6'
def sha(path):
    checksum=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(262144),b''):checksum.update(chunk)
    return checksum.hexdigest()
if sha(ROOT/CORE_PATH)!=CORE_SHA:raise RuntimeError('Immutable core identity')
spec=importlib.util.spec_from_file_location('ram_immutable_core_v1',ROOT/CORE_PATH)
CORE=importlib.util.module_from_spec(spec);spec.loader.exec_module(CORE)
CACHE=Path('/home/ubuntu/.cache/vhcell-ram-schema-v2')
POLICY='results/resource_budget_phase_v31.json'
FIXED={CORE_PATH:CORE_SHA,POLICY:'da0da1759783aa178d6b9741fbc407b419b347a71f918ef5b53460fc5b22e4c2',
 'src/vhcell/archive_window.py':'52a5dbbe3968f94fab19dcd11ffaab9a6f531199ba85bc7fa7cac256f3a92e0d',
 'src/vhcell/__init__.py':'93c4b2327038a02172fa979c295876e569b4768899f899f4a4c99a8db99b8c6e',
 'models/signaling_benchmark_selection.json':CORE.SELECTION_SHA,CORE.EXPORT:CORE.EXPORT_SHA,
 'results/ram_schema_completed_v1.json':'9dd98e14d2c3276563dffec08e0e69cc42695cf3c170b0a5ba001816c4c9030d',
 'runs/ram_schema_A_v1.json':'7a37c53cc81f743bd1757ce30c8872a44c814f210213eccc9b0834c5043e3334',
 'results/ram_transport_metadata_diagnostic_v1.json':'e750e68df4e43f91789b100564bce5a7497c7615bcb4467321a6e54dac29097e',
 'results/ram_redirect_headers_diagnostic_v1.json':'72d1b2b550b6bb69ee39adc5a6ca5e95dac5555a68a0a0f344c1121098ab263b'}
INPUTS=['scripts/ram_schema_access_v2.py','scripts/run_ram_schema_access_v2.sh',
        'tests/test_ram_schema_access_v2.py','docs/RAM_SCHEMA_ACCESS_V2_PLAN.md',*FIXED]
LIMITS={**CORE.LIMITS,'code_bytes':131072,'HTTP_trace_bytes':32768}
CODE_FILES=[*INPUTS[:4],'results/ram_schema_v2_completed_v1.json']
for stage in 'ABC':
    CODE_FILES += [f'models/ram_schema_v2_{stage}_draft_v1.json',f'models/ram_schema_v2_{stage}_v1.json',
                  f'runs/ram_schema_v2_{stage}_v1.json',*[f'{folder}/ram_schema_v2_{stage}_{who}_review_v1.json'
                  for folder in ['results'] for who in ['root','peer']],
                  *[f'code_history/review_ram_schema_v2_{stage}_{who}_v1.py' for who in ['root','peer']]]


class RequestError(CORE.AccessError):
    def __init__(self,code,status=None):super().__init__(code);self.status=status


class FixedOpener:
    """New Request per hop: copy semantic headers, never urllib's injected Host."""
    def __init__(self,guard,opener=None):
        self.guard=guard;self.opener=opener or urllib.request.build_opener(CORE.NoRedirect())
        self.requests=[];self.origins=[]
    def origin(self,url):
        p=urllib.parse.urlsplit(url);host=(p.hostname or '').lower()
        if (p.scheme!='https' or p.username or p.password or p.fragment or p.port not in {None,443}
            or not any(host==s or host.endswith('.'+s) for s in ['figshare.com','amazonaws.com'])):
            raise RequestError('HTTP_REDIRECT_HOST')
        safe=urllib.parse.urlunsplit((p.scheme,p.netloc,p.path,'',''))
        if safe not in self.origins:self.origins.append(safe)
        return self.origins.index(safe)
    def evidence(self):return {'origins_without_queries':self.origins,'requests':self.requests}
    def bound(self):
        if len(CORE.canonical(self.evidence()))>LIMITS['HTTP_trace_bytes']:raise RequestError('HTTP_TRACE_CAP')
    def __call__(self,original):
        CORE.check(original.full_url==CORE.URL,'OFFICIAL_INITIAL_URL')
        fields={k.lower():v for k,v in original.header_items()}
        headers={'Range':fields['range'],'Accept-Encoding':fields['accept-encoding']}
        item={'range':headers['Range'],'hops':[]};self.requests.append(item);url=original.full_url
        for _ in range(4):
            self.guard();hop={'origin':self.origin(url),'status':None};item['hops'].append(hop);self.bound()
            # Do not forward original.header_items(): it merges unredirected
            # Host into ordinary headers and pins the previous origin's Host.
            request=urllib.request.Request(url,headers=dict(headers))
            try:response=self.opener.open(request,timeout=30)
            except urllib.error.HTTPError as error:response=error
            except Exception:raise RequestError('HTTP_IO') from None
            status=response.status;hop['status']=status
            try:
                self.bound()
                if status in {301,302,303,307,308}:
                    location=response.headers.get('Location')
                    if location is None:raise RequestError('HTTP_REDIRECT_LOCATION',status)
                    target=urllib.parse.urljoin(url,location);hop['to']=self.origin(target);self.bound();url=target
                elif status>=400:raise RequestError('HTTP_STATUS',status)
                else:return response
            except Exception:response.close();raise
            response.close()
        raise RequestError('HTTP_REDIRECT_COUNT',item['hops'][-1]['status'])


def cache_usage():
    CORE.check(not CORE.CACHE.exists() and not CORE.CACHE.is_symlink(),'OLD_CACHE_MUST_REMAIN_ABSENT')
    if not CACHE.exists():CORE.check(not CACHE.is_symlink(),'CACHE_ALIAS');return 0,0
    CORE.check(CACHE.resolve()==CACHE and CACHE.stat().st_uid==1000 and stat.S_IMODE(CACHE.stat().st_mode)==0o700,'CACHE_OWNER')
    logical=0;allocated=CACHE.stat().st_blocks*512
    for p in CACHE.iterdir():
        s=p.lstat();CORE.check(stat.S_ISREG(s.st_mode) and s.st_uid==1000 and s.st_nlink==1 and stat.S_IMODE(s.st_mode)==0o600,'CACHE_FILE')
        logical+=s.st_size;allocated+=s.st_blocks*512
    CORE.check(max(logical,allocated)<=LIMITS['private_bytes'],'CACHE_CAP');return logical,allocated


def resources(prelaunch=False,pending=0):
    CORE.check(sha(ROOT/POLICY)==FIXED[POLICY],'POLICY_PIN');p=CORE.read(ROOT/POLICY)
    code=sum((ROOT/n).stat().st_size for n in CODE_FILES if (ROOT/n).is_file())+pending
    CORE.check(code<=LIMITS['code_bytes'],'CODE_CAP');logical,allocated=cache_usage()
    other=sum(v['remaining_bytes'] for k,v in p['open_phases'].items() if k!='ram_transport_v2')
    future=LIMITS['code_bytes']-code+other+p['reserved_future_output_bytes']
    project=sum(n.stat().st_size for n in ROOT.rglob('*') if n.is_file());free=shutil.disk_usage(ROOT).free
    memory=next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
    rss=next(int(x.split()[1])*1024 for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('VmRSS:'))
    CORE.check(project+pending+future<1024**3 and free-pending-future-(LIMITS['private_bytes']-max(logical,allocated))>=1024**3,'PROJECT_OR_FREE_FLOOR')
    CORE.check(memory>=LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes'] and rss<=LIMITS['RSS_bytes'],'MEMORY_FLOOR_OR_RSS')
    return dict(code_bytes=code,project_bytes=project,free_bytes=free,MemAvailable_bytes=memory,RSS_bytes=rss,private_logical_bytes=logical,private_allocated_bytes=allocated)


def require_plan(p):
    CORE.check(p.get('schema')=='ram_schema_access.v2' and p.get('status')=='FROZEN_ROOT_REVIEWED','FROZEN_V2_REQUIRED')
    CORE.check(p.get('stage') in ('A','B','C') and p.get('limits')==LIMITS and p.get('url')==CORE.URL
               and p.get('archive_bytes')==CORE.TOTAL and p.get('members')==CORE.MEMBERS
               and p.get('numeric_response_access') is False and set(p.get('input_SHA256',{}))==set(INPUTS),'EXACT_V2_CONTRACT')
    CORE.check(all(p['input_SHA256'].get(n)==h for n,h in FIXED.items()),'FIXED_PROVENANCE')
    CORE.check(set(p.get('approval_SHA256',{}))=={f'results/ram_schema_v2_{p["stage"]}_{who}_review_v1.json' for who in ['root','peer']},'BOTH_REVIEWS_REQUIRED')
    CORE.check(p.get('prior_receipt') is None if p['stage']=='A' else isinstance(p.get('prior_receipt'),dict),'PRIOR_STAGE_GATE')


def prior(p):
    stage='A' if p['stage']=='B' else 'B';name=f'runs/ram_schema_v2_{stage}_v1.json';item=p['prior_receipt']
    CORE.check(item['path']==name and sha(ROOT/name)==item['SHA256'],'PRIOR_RECEIPT_PIN')
    r=CORE.read(ROOT/name);CORE.check(r.get('passed') is True and r.get('stage')==stage,'PRIOR_STAGE_FAILED');return r


def authenticate(p,path,expected):
    require_plan(p);CORE.check(sha(path)==expected,'PROTOCOL_PIN')
    for n,h in {**p['input_SHA256'],**p['approval_SHA256']}.items():CORE.check(sha(ROOT/n)==h,'INPUT_PIN')
    for n in p['approval_SHA256']:CORE.check(CORE.read(ROOT/n).get('passed') is True,'REVIEW_FAILED')
    if p['stage']!='A':prior(p)


def pairing_scope(erk,tx):
    pairing=CORE.positional_pair(erk,tx)
    pairing.pop('authenticated_positional_pairing',None)
    pairing.update(positional_compatibility_verified=True,exact_export_execution_lineage_verified=False,
                   depositor_declared_alignment_assumed=True,
                   source='Candidate export has same-j/same-mask logic; deposited suffixed filenames and executed export lineage are unverified.')
    return pairing


def run(path,expected):
    path=Path(path);p=CORE.read(path);authenticate(p,path,expected);os.umask(0o077)
    os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(180,180))
    resource.setrlimit(resource.RLIMIT_AS,(LIMITS['RSS_bytes'],LIMITS['RSS_bytes']))
    stage=p['stage'];output=ROOT/f'runs/ram_schema_v2_{stage}_v1.json'
    CORE.check(not output.exists() and not output.is_symlink(),'FRESH_OUTPUT');before=resources(True);started=time.monotonic();last=[0.]
    def guard():
        CORE.check(time.monotonic()-started<235,'WORK_WALL')
        if time.monotonic()-last[0]>=.5:authenticate(p,path,expected);resources();last[0]=time.monotonic()
    http=FixedOpener(guard);transport=None;r={'passed':False,'stage':stage,'protocol_SHA256':expected,'input_SHA256':p['input_SHA256'],
        'resources_before':before,'failure':None,'numeric_response_values_interpreted':False,'model_or_score_calls':0,
        'ERK_member_body_bytes_read':0,'verified_complete_ERK_workbook':False}
    try:
        if stage=='A':
            CORE.check(not CACHE.exists() and not CACHE.is_symlink(),'FRESH_CACHE')
            transport=CORE.Transport(CORE.TOTAL,LIMITS['network_A_bytes'],guard,opener=http)
            r['outer']=CORE.inspect_archive(transport.fetch,CORE.TOTAL,CORE.MEMBERS)
        elif stage=='B':
            a=prior(p);CORE.check(p.get('frozen_outer_members')==a['outer']['members'],'FROZEN_RANGES')
            CORE.check(a['network_bytes']+sum(x['compressed_bytes']+1 for x in a['outer']['members'].values())<=LIMITS['network_total_bytes'],'NETWORK_CAP')
            CORE.check(not CACHE.exists() and not CACHE.is_symlink() and CACHE.parent.resolve()==CACHE.parent and CACHE.parent.stat().st_uid==1000,'FRESH_CACHE')
            CACHE.mkdir(mode=0o700);transport=CORE.Transport(CORE.TOTAL,LIMITS['network_total_bytes']-a['network_bytes'],guard,
                opener=http,validators=a.get('HTTP_object_validators',{}));stored={}
            for name,row in a['outer']['members'].items():
                target=CACHE/PurePosixPath(name).name;partial=target.with_suffix('.xlsx.partial')
                before_member=transport.received
                try:item=CORE.stream_member(transport.chunks(row['body_start'],row['compressed_bytes']),partial,row,guard)
                finally:
                    if name.endswith('df_erk_MCF10A.xlsx'):r['ERK_member_body_bytes_read']=transport.received-before_member
                if name.endswith('df_tx_MCF10A.xlsx'):CORE.check(item['SHA256']==CORE.TX_SHA,'TX_ORIGINAL_SHA256')
                partial.rename(target);stored[name]={**item,'path':str(target)}
                if name.endswith('df_erk_MCF10A.xlsx'):r['verified_complete_ERK_workbook']=True
            r['workbooks']=stored
        else:
            b=prior(p);facts={};meter=[0]
            for name,item in b['workbooks'].items():
                target=CACHE/PurePosixPath(name).name
                CORE.check(str(target)==item['path'] and target.stat().st_size==item['bytes'] and sha(target)==item['SHA256'],'OPAQUE_WORKBOOK_PIN')
                if name.endswith('df_erk_MCF10A.xlsx'):r['verified_complete_ERK_workbook']=True
                kind='tx' if name.endswith('df_tx_MCF10A.xlsx') else 'erk';facts[kind]=CORE.workbook_metadata(target,kind,guard,meter)
            body=CORE.canonical(facts)+b'\n';CORE.check(len(body)<=LIMITS['metadata_XML_bytes'],'METADATA_CAP')
            target=CACHE/'structural_metadata.json'
            with os.fdopen(os.open(target,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb') as f:f.write(body);f.flush();os.fsync(f.fileno())
            r.update(metadata={k:{**{a:v for a,v in x.items() if a not in {'groups','headers'}},'header_count':len(x['headers']),
                'ordered_headers_SHA256':hashlib.sha256(CORE.canonical(x['headers'])).hexdigest()} for k,x in facts.items()},
                structural_metadata={'path':str(target),'bytes':len(body),'SHA256':sha(target)},
                pairing=pairing_scope(facts['erk'],facts['tx']),inflated_XML_bytes=meter[0])
        authenticate(p,path,expected);r['resources_after']=resources();r['passed']=True
    except Exception as error:
        r['failure']={'code':getattr(error,'code','UNEXPECTED_FAILURE'),'HTTP_status':getattr(error,'status',None),
                      'row':getattr(error,'row',None),'column':getattr(error,'column',None)}
    if transport is not None:r.update(network_bytes=transport.received,range_count=len(transport.requests),
        ranges_SHA256=hashlib.sha256(CORE.canonical(transport.requests)).hexdigest(),HTTP_object_validators=transport.validators,
        missing_HTTP_validator_responses=transport.missing_validators)
    if not r['passed'] and stage!='A':
        try:
            logical,allocated=cache_usage();r['failure_cache_inventory']={'logical':logical,'allocated':allocated,
                'files':[[f.name,f.stat().st_size,sha(f)] for f in sorted(CACHE.iterdir())] if CACHE.exists() else []}
        except Exception as error:r['failure_cache_inventory']={'code':getattr(error,'code','CACHE_INVENTORY_FAILED')}
    r.update(HTTP=http.evidence(),opaque_outcome_bytes_acquired=r['ERK_member_body_bytes_read']>0,
             elapsed_seconds=time.monotonic()-started,producer_SHA256=sha(__file__))
    try:resources()
    except Exception as error:r.update(passed=False,post_resource_failure=getattr(error,'code','RESOURCE_FAILURE'))
    body=CORE.canonical(r)+b'\n';CORE.check(sum((ROOT/n).stat().st_size for n in CODE_FILES if (ROOT/n).is_file())+len(body)<=LIMITS['code_bytes'],'RECEIPT_CODE_CAP')
    CORE.check(sum(n.stat().st_size for n in ROOT.rglob('*') if n.is_file())+len(body)<1024**3 and shutil.disk_usage(ROOT).free-len(body)>=1024**3,'RECEIPT_HARD_FLOOR')
    with output.open('xb') as f:f.write(body)
    print(json.dumps({'passed':r['passed'],'stage':stage,'receipt_SHA256':sha(output),'failure':r['failure']}));return int(not r['passed'])


def prepare(stage,output,previous=None):
    CORE.check(stage in ('A','B','C'),'STAGE')
    for n,h in FIXED.items():CORE.check(sha(ROOT/n)==h,'FIXED_INPUT')
    p={'schema':'ram_schema_access.v2','status':'DRAFT','stage':stage,'url':CORE.URL,'archive_bytes':CORE.TOTAL,
       'members':CORE.MEMBERS,'limits':LIMITS,'numeric_response_access':False,'approval_SHA256':{},'prior_receipt':None,
       'input_SHA256':{n:sha(ROOT/n) for n in INPUTS}}
    if stage!='A':
        name=f'runs/ram_schema_v2_{"A" if stage=="B" else "B"}_v1.json';CORE.check(previous==name,'PRIOR_PATH')
        p['prior_receipt']={'path':name,'SHA256':sha(ROOT/name)};old=prior(p)
        if stage=='B':p['frozen_outer_members']=old['outer']['members']
    output=Path(output);CORE.check(output==ROOT/f'models/ram_schema_v2_{stage}_draft_v1.json','DRAFT_PATH')
    body=CORE.canonical(p)+b'\n';resources(True,pending=len(body))
    with output.open('xb') as f:f.write(body)
    print(json.dumps({'DRAFT_SHA256':sha(output),'stage':stage,'HTTP_or_target_parser_calls':0}))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True);g.add_argument('--prepare',choices=list('ABC'));g.add_argument('--run')
    parser.add_argument('--output');parser.add_argument('--prior');parser.add_argument('--sha256');a=parser.parse_args()
    if a.prepare:prepare(a.prepare,a.output,a.prior)
    else:raise SystemExit(run(a.run,a.sha256))
