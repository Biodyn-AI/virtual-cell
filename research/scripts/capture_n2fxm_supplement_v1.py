"""One frozen supplement capture; PDF interpretation belongs to the root's local read."""
import hashlib
from http.client import IncompleteRead
import io
import json
import math
import os
from pathlib import Path
import resource
import runpy
import shutil
import signal
import stat
import sys
import tempfile
import time
import unittest

ROOT=Path(__file__).resolve().parents[1]
PHASE='n2fxm_supplement_v1'
SELF='scripts/capture_n2fxm_supplement_v1.py'
NOTE='docs/N2FXM_SUPPLEMENT_V1_PLAN.md'
POLICY='results/resource_budget_phase_v117.json'
POLICY_SHA='441eb2ffe4d35776f61dc239b940c1882e900e517d8618ff04c9eca215c7b84c'
HELPER='scripts/capture_n2fxm_source_data_v1.py'
HELPER_SHA='7789bb1b2f5b134a796f3fabfdddc7bac148d530e431cf7e39216fccdb41e4be'
PLAN='models/n2fxm_supplement_v1.json'
PEER='results/n2fxm_supplement_prelaunch_review_v1.json'
RESULT='results/n2fxm_supplement_v1.json'
FINDINGS='docs/N2FXM_SUPPLEMENT_V1_RESULT.md'
REVIEW='results/n2fxm_supplement_saved_review_v1.json'
CLOSURE='results/n2fxm_supplement_preservation_v1.json'
FILES=(SELF,NOTE,PLAN,PEER,RESULT,FINDINGS,REVIEW,CLOSURE)
INPUTS=(POLICY,HELPER,SELF,NOTE)
CACHE=Path('/home/ubuntu/.cache/vhcell-n2fxm-supplement-v1')
OLD_MANIFEST=Path('/home/ubuntu/.cache/vhcell-n2fxm-source-data-intake-v1/manifest.json')
MANIFEST_SHA='d54afe81f72f9f2d2c6aa17a70b2e2f1250d7f5e7d515a8f4a2f16e17279609d'
MD5='d9df8085cee0c9823f6fc608165b3956'
MEDIA='s3://pmc-oa-opendata/PMC10850064.1/41467_2024_45168_MOESM1_ESM.pdf?md5='+MD5
URL='https://pmc-oa-opendata.s3.amazonaws.com/PMC10850064.1/41467_2024_45168_MOESM1_ESM.pdf'
SPEC={'name':'supplement.pdf','URL':URL,'cap':4177920,'expected_bytes':None,
      'MIME':['application/pdf','application/octet-stream','binary/octet-stream']}
LIMITS={'CPU_seconds':15,'request_seconds':10,'work_wall_seconds':25,'whole_wall_seconds':30,
        'RSS_bytes':268435456,'prelaunch_MemAvailable_bytes':7516192768,
        'live_MemAvailable_bytes':6442450944,'CPU_affinity':[0],'core_limit':0}


def require(condition,code):
    if not condition:raise ValueError(code)


def encoded(value):
    return (json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    def unique(pairs):
        output={}
        for key,value in pairs:
            require(key not in output,'DUPLICATE_JSON_KEY');output[key]=value
        return output
    return json.loads(Path(path).read_bytes(),object_pairs_hook=unique,
        parse_constant=lambda _:require(False,'NONFINITE_JSON'))


def failure(error):
    message=str(error);kind=type(error).__name__[:40]
    code=message if 0<len(message)<=100 and all(c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789' for c in message) else kind
    return {'type':kind,'code':code,'detail_sha256':hashlib.sha256(message.encode(errors='replace')).hexdigest()}


def write_new(path,payload):
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
    with os.fdopen(fd,'wb') as stream:
        require(stream.write(payload)==len(payload),'SHORT_WRITE');stream.flush();os.fsync(stream.fileno())


def select_manifest(payload):
    value=json.loads(payload)
    identity={'pmcid':'PMC10850064','version':1,'doi':'10.1038/s41467-024-45168-4'}
    require(type(value) is dict and all(type(value.get(k)) is type(v) and value[k]==v for k,v in identity.items()),'MANIFEST_IDENTITY')
    media=value.get('media_urls');basename=MEDIA.split('?',1)[0].rsplit('/',1)[-1]
    require(type(media) is list and all(type(u) is str for u in media) and
        [u for u in media if u.split('?',1)[0].split('#',1)[0].rsplit('/',1)[-1]==basename]==[MEDIA],'UNIQUE_SUPPLEMENT_URI')
    return {**identity,'media_uri':MEDIA,'declared_MD5':MD5}


def manifest_identity():
    item=OLD_MANIFEST.lstat()
    require(stat.S_ISREG(item.st_mode) and not OLD_MANIFEST.is_symlink() and item.st_uid==1000
        and item.st_nlink==1 and stat.S_IMODE(item.st_mode)==0o600 and item.st_size==1868,'OLD_MANIFEST_MODE')
    payload=OLD_MANIFEST.read_bytes();require(len(payload)==1868 and hashlib.sha256(payload).hexdigest()==MANIFEST_SHA,'OLD_MANIFEST_SHA')
    return {'path':str(OLD_MANIFEST),'bytes':1868,'sha256':MANIFEST_SHA,'mode':0o600,'uid':1000,**select_manifest(payload)}


def load_getter():
    require(sha(ROOT/HELPER)==HELPER_SHA,'HELD_HELPER_SHA')
    return runpy.run_path(str(ROOT/HELPER),run_name='held_explicit_supplement_capture')['capture_object']


def audit_pdf(capture,payload,expected_md5=MD5):
    require(type(payload) is bytes and 0<len(payload)<SPEC['cap'] and payload.startswith(b'%PDF-'),'PDF_MAGIC_SIZE')
    require(capture['name']==SPEC['name'] and capture['URL']==URL and capture['attempted'] is True
        and type(capture['status']) is int and capture['status']==200 and capture['failure'] is None
        and capture['eof'] is True and capture['final_URL_matches'] is True
        and capture['final_URL_sha256']==hashlib.sha256(URL.encode()).hexdigest(),'COMPLETE_HTTP_CAPTURE')
    require(capture['received_bytes']==len(payload) and capture['raw_sha256']==hashlib.sha256(payload).hexdigest()
        and type(capture['request_elapsed_seconds']) is float and math.isfinite(capture['request_elapsed_seconds'])
        and 0<=capture['request_elapsed_seconds']<=10,'CAPTURE_BYTES_TIME')
    headers=capture['response_headers'];length=headers['Content-Length']
    require((headers['Content-Type'] or '').split(';',1)[0].strip().lower() in SPEC['MIME']
        and (headers['Content-Encoding'] or '').lower() in ('','identity')
        and (length is None or (length.isascii() and length.isdecimal() and int(length)==len(payload))),'PDF_REPRESENTATION')
    observed=hashlib.md5(payload).hexdigest();require(observed==expected_md5,'SUPPLEMENT_MD5')
    return {'bytes':len(payload),'sha256':capture['raw_sha256'],'MD5':observed,'PDF_magic_verified':True}


def inspect_pdf(path,getter,expected_md5=MD5,after_capture=None):
    report={'passed':False,'failure':None,'capture':None,'HTTP_calls':None,'PDF_identity':None}
    try:
        try:
            capture=getter(path,SPEC);report['capture']=capture
            require(type(capture['attempted']) is bool,'HTTP_ATTEMPT_FACT');report['HTTP_calls']=int(capture['attempted'])
        finally:
            if after_capture is not None:after_capture()
        report['PDF_identity']=audit_pdf(capture,path.read_bytes(),expected_md5);report['passed']=True
    except Exception as error:report['passed']=False;report['failure']=failure(error)
    return report


def snapshot(cache,uid=1000):
    item=cache.lstat();require(stat.S_ISDIR(item.st_mode) and not cache.is_symlink()
        and cache.resolve()==cache and item.st_uid==uid and stat.S_IMODE(item.st_mode)==0o700,'CACHE_MODE')
    directory_bytes=item.st_size;directory_allocated=max(item.st_size,item.st_blocks*512)
    rows={};allocated=directory_allocated
    for path in cache.iterdir():
        item=path.lstat();cap=SPEC['cap'] if path.name=='supplement.pdf' else 8192
        require(path.name in ('supplement.pdf','inventory.json') and stat.S_ISREG(item.st_mode)
            and not path.is_symlink() and item.st_uid==uid and item.st_nlink==1
            and stat.S_IMODE(item.st_mode)==0o600 and item.st_size<=cap,'PRIVATE_FILE')
        used=max(item.st_size,item.st_blocks*512);allocated+=used
        rows[path.name]={'bytes':item.st_size,'sha256':sha(path),'allocated_bytes':used,'mode':0o600}
    logical=directory_bytes+sum(row['bytes'] for row in rows.values())
    require(max(logical,allocated)<=4194304,'PRIVATE_BYTES')
    return {'path':str(cache),'files':rows,'directory_bytes':directory_bytes,'directory_allocated_bytes':directory_allocated,
        'logical_bytes':logical,'allocated_bytes':allocated,'maximum_bytes':4194304}


def profile_contract():
    return {'schema':PHASE,'phase_files':list(FILES),'limits':LIMITS,'capture_spec':SPEC,
        'manifest_source':{'path':str(OLD_MANIFEST),'bytes':1868,'sha256':MANIFEST_SHA,'mode':0o600,'uid':1000},
        'media_uri':MEDIA,'MD5':MD5,'private_path':str(CACHE),'private_files':['supplement.pdf','inventory.json'],
        'maximum_private_bytes':4194304,'maximum_complete_project_bytes':65536,'author_maximum_bytes':24576,
        'profiles_maximum_bytes':8192,'maximum_result_bytes':8192,'findings_maximum_bytes':8192,
        'review_maximum_bytes':8192,'closure_maximum_bytes':8192,'maximum_GET_calls':1,
        'redirects_retries_installs':0,'remote_PDF_parsing':False,'calibration_adopted':False}


def verify_map(mapping):
    for name,digest in mapping.items():
        path=ROOT/name
        require(not Path(name).is_absolute() and '..' not in Path(name).parts and path.resolve()==path
            and path.is_file() and not path.is_symlink() and type(digest) is str and len(digest)==64
            and all(c in '0123456789abcdef' for c in digest) and sha(path)==digest,'PUBLIC_PIN')


def authenticate(plan,protocol_sha=None,peer_sha=None):
    require(plan.get('status')=='FROZEN' and all(encoded(plan.get(k))==encoded(v) for k,v in profile_contract().items())
        and set(plan.get('input_sha256',{}))==set(INPUTS) and plan['input_sha256'].get(POLICY)==POLICY_SHA
        and plan['input_sha256'].get(HELPER)==HELPER_SHA,'FROZEN_PROFILE')
    verify_map(plan['input_sha256'])
    if protocol_sha is not None:
        verify_map({PLAN:protocol_sha,PEER:peer_sha});peer=read(ROOT/PEER)
        require(peer.get('passed') is True and peer.get('protocol_sha256')==protocol_sha
            and peer.get('producer_sha256')==plan['input_sha256'][SELF],'PEER_BINDING')


def resources(extra=0,prelaunch=False):
    def size(names):return sum((ROOT/n).stat().st_size for n in names if (ROOT/n).is_file())
    require(size(FILES)+extra<=65536 and size((SELF,NOTE))<=24576 and size((PLAN,PEER))<=8192
        and size((RESULT,))+extra<=8192 and all(size((n,))<=8192 for n in (FINDINGS,REVIEW,CLOSURE)),'PUBLIC_CAPS')
    policy=read(ROOT/POLICY);future=sum(r['remaining_bytes'] for r in policy['open_phases'].values())
    future+=policy['reserved_future_output_bytes']+sum(policy['new_private_caches'].values())
    memory=next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    usage=resource.getrusage(resource.RUSAGE_SELF)
    require(PHASE in policy['open_phases'] and policy['project_upper_bound_after_remaining']<policy['maximum_project_path_visible_bytes']
        and shutil.disk_usage(ROOT).free-future-extra>=policy['minimum_filesystem_free_bytes']
        and memory>=LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes']
        and usage.ru_maxrss*1024<=268435456 and usage.ru_utime+usage.ru_stime<15,'RESOURCE_ENVELOPE')


def remaining(started,seconds,now):return max(.001,started+seconds-now)


def bounded_result(report):
    payload=encoded(report)
    if len(payload)>8192:
        report={**report,'passed':False,'pre_publication_failure':report.get('failure'),'failure':{'code':'RESULT_CAP'},
            'capture':None,'complete_candidate_bytes':len(payload),'complete_candidate_sha256':hashlib.sha256(payload).hexdigest()}
        payload=encoded(report)
    require(len(payload)<=8192,'BOUNDED_FALSE_RESULT');return payload


def main(protocol_sha,peer_sha):
    started=time.monotonic();os.umask(0o077);os.sched_setaffinity(0,{0})
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(15,15))
    def expired(*_):raise TimeoutError('WORK_OR_WHOLE_DEADLINE')
    signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,remaining(started,25,time.monotonic()))
    def publication_deadline():signal.setitimer(signal.ITIMER_REAL,remaining(started,30,time.monotonic()))
    verify_map({PLAN:protocol_sha,PEER:peer_sha});plan=read(ROOT/PLAN);authenticate(plan,protocol_sha,peer_sha)
    require(os.getuid()==1000 and not CACHE.exists() and not CACHE.is_symlink()
        and not (ROOT/RESULT).exists() and not (ROOT/RESULT).is_symlink(),'FRESH_OWNED_OUTPUTS')
    resources(prelaunch=True);before=manifest_identity();getter=load_getter()
    report={'schema':PHASE+'_result','passed':False,'failure':None,'protocol_sha256':protocol_sha,'peer_sha256':peer_sha,
        'input_sha256':plan['input_sha256'],'manifest_source':before,'private_journal':None,'inventory_finalized':False,
        'HTTP_calls':None,'capture':None,'PDF_identity':None,'all_public_pins_unchanged_after':False,
        'old_manifest_unchanged_before_after':False,'all_private_files_unchanged_after':False,
        'remote_PDF_parsing':False,'workbook_values_accessed':False,'calibration_adopted':False,'new_installs':0}
    try:
        CACHE.mkdir(mode=0o700)
        report.update(inspect_pdf(CACHE/SPEC['name'],getter,after_capture=publication_deadline))
    except Exception as error:report['passed']=False;report['failure']=failure(error)
    finally:publication_deadline()
    try:
        inventory={k:report[k] for k in ('passed','failure','protocol_sha256','input_sha256','manifest_source','HTTP_calls','capture','PDF_identity')}
        inventory['schema']=PHASE+'_inventory';payload=encoded(inventory);require(len(payload)<=8192,'INVENTORY_CAP')
        write_new(CACHE/'inventory.json',payload);report['private_journal']=snapshot(CACHE);report['inventory_finalized']=True
    except Exception as error:
        report['passed']=False;report['private_inventory_failure']=failure(error)
        if report['failure'] is None:report['failure']=report['private_inventory_failure']
        try:report['private_journal']=snapshot(CACHE)
        except Exception as error:report['private_snapshot_failure']=failure(error)
    try:
        authenticate(plan,protocol_sha,peer_sha);report['all_public_pins_unchanged_after']=True
        require(manifest_identity()==before,'OLD_MANIFEST_CHANGED');report['old_manifest_unchanged_before_after']=True
        require(report['private_journal'] is not None and snapshot(CACHE)==report['private_journal'],'PRIVATE_BYTES_CHANGED')
        if report['capture'] is not None:
            raw=report['private_journal']['files'][SPEC['name']]
            require(raw['bytes']==report['capture']['received_bytes'] and raw['sha256']==report['capture']['raw_sha256'],'CAPTURE_PREFIX_CHANGED')
        report['all_private_files_unchanged_after']=True;resources()
    except Exception as error:
        report['passed']=False;report['final_check_failure']=failure(error)
        if report['failure'] is None:report['failure']=report['final_check_failure']
    report['elapsed_seconds']=time.monotonic()-started;payload=bounded_result(report)
    try:resources(len(payload))
    except Exception as error:
        report['passed']=False;report['final_publication_failure']=failure(error)
        if report['failure'] is None:report['failure']=report['final_publication_failure']
        payload=bounded_result(report)
    require(time.monotonic()-started<30,'WHOLE_PUBLICATION_WALL');write_new(ROOT/RESULT,payload)
    passed=json.loads(payload)['passed']
    print(json.dumps({'passed':passed,'result_sha256':sha(ROOT/RESULT)}));return passed


class Manufactured(unittest.TestCase):
    def test_unique_manifest_link_and_typed_identity(self):
        value={'pmcid':'PMC10850064','version':1,'doi':'10.1038/s41467-024-45168-4','media_urls':[MEDIA]}
        self.assertEqual(select_manifest(encoded(value))['media_uri'],MEDIA)
        for changed in ({**value,'version':True},{**value,'media_urls':[MEDIA,MEDIA]},
                        {**value,'media_urls':[MEDIA,MEDIA.split('?')[0]+'?md5=wrong']}):
            with self.assertRaises(ValueError):select_manifest(encoded(changed))

    def test_one_get_complete_identity_and_close_failure(self):
        getter=load_getter();payload=b'%PDF-1.7\nsynthetic\n%%EOF\n'
        class Response(io.BytesIO):
            status=200
            headers={'Content-Type':'application/pdf','Content-Length':str(len(payload))}
            def geturl(self):return URL
        class Opener:
            calls=0
            def open(self,*_,**__):self.calls+=1;return Response(payload)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'supplement.pdf';opener=Opener()
            report=inspect_pdf(path,lambda p,s:getter(p,s,opener),hashlib.md5(payload).hexdigest())
            self.assertTrue(report['passed']);self.assertEqual(opener.calls,1)
            self.assertEqual(path.read_bytes(),payload)
        class BrokenClose(Response):
            def close(self):super().close();raise OSError('synthetic close failure')
        class Interrupted(Response):
            def read(self,n):raise IncompleteRead(payload[:8],len(payload)-8)
        class BadOpener(Opener):
            def open(self,*_,**__):self.calls+=1;return self.reply(payload)
        for response,prefix in ((BrokenClose,payload),(Interrupted,payload[:8])):
            with tempfile.TemporaryDirectory() as directory:
                path=Path(directory)/'supplement.pdf';opener=BadOpener();opener.reply=response
                report=inspect_pdf(path,lambda p,s:getter(p,s,opener),hashlib.md5(payload).hexdigest())
                self.assertFalse(report['passed']);self.assertEqual(opener.calls,1)
                self.assertEqual(path.read_bytes(),prefix)

    def test_checksum_magic_and_raising_getter_preserve_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'supplement.pdf';calls=[];events=[]
            def interrupted(p,s):
                calls.append(s['URL']);p.write_bytes(b'%PDF-prefix');events.append('getter')
                raise TimeoutError('synthetic deadline after attempted GET')
            report=inspect_pdf(path,interrupted,after_capture=lambda:events.append('remaining_whole_deadline'))
            self.assertFalse(report['passed']);self.assertIsNone(report['HTTP_calls'])
            self.assertEqual(calls,[URL]);self.assertEqual(path.read_bytes(),b'%PDF-prefix')
            self.assertEqual(events,['getter','remaining_whole_deadline'])
        payload=b'%PDF-1.7\nsynthetic\n%%EOF\n'
        capture={'attempted':True,'status':200,'final_URL_matches':True,
                 'final_URL_sha256':hashlib.sha256(URL.encode()).hexdigest(),'eof':True,'failure':None,
                 'received_bytes':len(payload),'raw_sha256':hashlib.sha256(payload).hexdigest(),
                 'request_elapsed_seconds':.01,'name':SPEC['name'],'URL':URL,
                 'response_headers':{'Content-Type':'application/pdf','Content-Encoding':None,'Content-Length':str(len(payload))}}
        with self.assertRaises(ValueError):audit_pdf(capture,payload,'0'*32)
        with self.assertRaises(ValueError):audit_pdf(capture,b'not a PDF',hashlib.md5(b'not a PDF').hexdigest())

    def test_owned_prefix_and_partial_inventory_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            cache=Path(directory).resolve();cache.chmod(0o700)
            write_new(cache/'supplement.pdf',b'%PDF-prefix')
            write_new(cache/'inventory.json',b'{')
            journal=snapshot(cache,uid=os.getuid())
            self.assertEqual(journal['files']['inventory.json']['bytes'],1)
            self.assertEqual(journal['files']['supplement.pdf']['sha256'],hashlib.sha256(b'%PDF-prefix').hexdigest())
            self.assertEqual(journal['logical_bytes'],12+cache.stat().st_size)
            expected=max(cache.stat().st_size,cache.stat().st_blocks*512)
            expected+=sum(max(p.stat().st_size,p.stat().st_blocks*512) for p in cache.iterdir())
            self.assertEqual(journal['allocated_bytes'],expected)
            self.assertLessEqual(journal['allocated_bytes'],4194304)
            (cache/'supplement.pdf').chmod(0o644)
            with self.assertRaises(ValueError):snapshot(cache,uid=os.getuid())

    def test_original_deadlines_and_bounded_failure(self):
        self.assertEqual(remaining(100,25,123),2)
        self.assertEqual(remaining(100,30,123),7)
        self.assertEqual(remaining(100,30,131),.001)
        report={'schema':PHASE+'_result','passed':False,'failure':{'code':'EARLIER'},
                'capture':{'synthetic':'x'*20000},'HTTP_calls':None}
        bounded=json.loads(bounded_result(report))
        self.assertFalse(bounded['passed']);self.assertEqual(bounded['failure']['code'],'RESULT_CAP')
        self.assertEqual(bounded['pre_publication_failure'],{'code':'EARLIER'})
        self.assertIsNone(bounded['capture']);self.assertIsNone(bounded['HTTP_calls'])


if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:unittest.main(argv=[sys.argv[0]])
    else:
        require(len(sys.argv)==3,'Use PLAN_SHA PEER_SHA or --self-test')
        raise SystemExit(0 if main(*sys.argv[1:]) else 1)
