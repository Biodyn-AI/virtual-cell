"""Acquire one bounded journal BNGL source; never parse or execute its commands."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import urllib.error
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
CACHE=Path('/home/ubuntu/.cache/vhcell-mtor-source-v1')
TARGET=CACHE/'pone.0116550.s001.txt'
OUTPUT=ROOT/'results/szymanska_source_acquisition_v2.json'
REDIRECT=json.loads((ROOT/'results/szymanska_source_redirect_v1.json').read_bytes())
URL=REDIRECT['location']
assert REDIRECT['status']==302 and REDIRECT['body_read'] is False
assert URL.startswith('https://corpus-prod.f505aadad1e46610c8f8563037eb3c4b.r2.cloudflarestorage.com/10.1371/journal.pone.0116550/1/pone.0116550.s001.txt?')
PINS={'results/resource_budget_phase_v6.json':'0f66e38d19cd710f7fab43b43130ac60eafb72c444291eb4b7c8842874756665',
      'results/ampk_feedback_model_candidates_v1.json':'25499354e491b06e274ba2fe1ef86bbb426be79f05f8b8e2152add5a861a3db7',
      'results/szymanska_source_redirect_v1.json':'e30a312df309f1e71fcc66b46efad5350a8ad0f5e3a7a1068b2328b0c5cc5660',
      'results/szymanska_source_acquisition_v1.json':'eb26139407153a3c1e1f54720bd9e1f6e9d5ecd45f17e5ca623870973f7b3c7d'}
PHASE=['scripts/acquire_szymanska_source_v1.py','results/szymanska_source_acquisition_v1.json',
       'scripts/audit_szymanska_static_v1.py','results/szymanska_static_readiness_v1.json','docs/SZYMANSKA_STATIC_READINESS.md','scripts/acquire_szymanska_source_v2.py',
       'results/szymanska_source_acquisition_v2.json','results/szymanska_source_redirect_v1.json']

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def guard():
    for name,expected in PINS.items():assert sha(ROOT/name)==expected
    paths=[CACHE,*CACHE.rglob('*')]
    assert all(not p.is_symlink() and p.stat().st_uid==os.getuid() for p in paths)
    logical=sum(p.stat().st_size for p in paths if p.is_file());allocated=sum(p.stat().st_blocks*512 for p in paths)
    assert max(logical,allocated)+32768<2*1024**2
    project=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    current=sum((ROOT/n).stat().st_size for n in PHASE if (ROOT/n).is_file())
    free=shutil.disk_usage(ROOT).free
    assert current<32768 and project+2*1024**2+(32768-current)<1024**3
    assert free-2*1024**2>1024**3
    mem=next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
    assert mem>=6*1024**3
    return {'project_visible_bytes':project,'root_free_bytes':free,'MemAvailable_bytes':mem,
            'private_logical_allocated':[logical,allocated],'code_current_bytes':current}

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None

def main():
    os.umask(0o077);os.sched_setaffinity(0,{0})
    assert not TARGET.exists() and not TARGET.is_symlink() and not OUTPUT.exists()
    before=guard();old={str(p):sha(p) for p in CACHE.rglob('*') if p.is_file()}
    result={'schema':'vhcell.szymanska_source_acquisition.v1','created_UTC':datetime.now(timezone.utc).isoformat(),
        'producer_SHA256':sha(Path(__file__)),'input_SHA256':PINS,'passed':False,'url':URL,
        'source_doi':'10.1371/journal.pone.0116550.s001','expected_bytes':9702,
        'expected_prefix_SHA256':'13b45b9104c1acd905419618a6a8e2ff15bc20cb8acae1b2139c418cd1544e7d',
        'license_basis':'Journal Supporting Information; article CC BY4.0 and PLOS reuse policy. Complete source header retained.',
        'phase_cap_bytes':32768,'private_cache_cap_bytes':2*1024**2,'prior_failed_acquisition':'results/szymanska_source_acquisition_v1.json',
        'resource_before':before,'automatic_retries':0,'model_parse_or_execution':False,
        'network_body_bytes':0,'failure':None}
    try:
        opener=urllib.request.build_opener(NoRedirect())
        request=urllib.request.Request(URL,headers={'User-Agent':'virtual-human-cell-source-audit/1.0','Accept-Encoding':'identity'})
        with opener.open(request,timeout=15) as response:
            assert response.status==200 and response.geturl()==URL
            body=response.read(16385);result['network_body_bytes']=len(body)
            result['response_headers']={k:response.headers.get(k) for k in ['Content-Type','Content-Length','ETag']}
        # Preserve the bounded received source before identity assessment.
        assert len(body)<=16384
        with TARGET.open('xb') as stream:stream.write(body)
        result['source']={'path':str(TARGET),'bytes':len(body),'sha256':sha(TARGET),'mode':oct(TARGET.stat().st_mode&0o777),'uid':TARGET.stat().st_uid}
        assert len(body)==9702 and hashlib.sha256(body[:1024]).hexdigest()==result['expected_prefix_SHA256']
        assert all(sha(Path(p))==h for p,h in old.items())
        result['resource_after']=guard();result['old_source_files_unchanged']=len(old);result['passed']=True
    except Exception as error:
        result['failure']={'type':type(error).__name__,'message':str(error)}
    payload=(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n').encode()
    assert len(payload)<4096
    with OUTPUT.open('xb') as stream:stream.write(payload)
    print(json.dumps({'passed':result['passed'],'failure':result['failure'],'receipt_SHA256':sha(OUTPUT),'source':result.get('source')}))
    return int(not result['passed'])

if __name__=='__main__':raise SystemExit(main())
