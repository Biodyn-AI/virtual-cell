"""Fetch only three immutable UPR reference blobs; never execute source models."""
from datetime import datetime,timezone
import hashlib
import http.client
import json
import os
from pathlib import Path
import resource
import shutil
import urllib.error
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
PRIVATE=Path('/home/ubuntu/.cache/vhcell-upr-source-v1')
COMMIT='eada7cb90e70616e04bdfd5c7eed37f508885320'
BASE='https://raw.githubusercontent.com/biomodels/BIOMD0000000446/'+COMMIT+'/'
BLOBS={'BIOMD0000000446/BIOMD0000000446.xml':(88106,'669a0a84db2eec526d9f1c1264028cb9a55f557a'),
 'README.md':(4886,'55e09f69935bf221a0095254cd74cb7bd913a470'),
 'LICENSE.txt':(6554,'3bbbc1ee92562e6a2eebfc6a366f4309d06c7d54')}
RESOURCE='results/resource_budget_phase_v22.json'
RESOURCE_SHA='913d71716446e2e62e2518d3f81d7380356b52c48c2ea446ec7fd1f26d054861'
OUT='results/upr_source_acquisition_v1.json'
PHASE_FILES=('scripts/acquire_upr_source_v1.py','scripts/audit_upr_source_v1.py','tests/test_upr_static_v1.py',
 'docs/UPR_SOURCE_AUDIT.md',OUT,'results/upr_source_audit_v1.json','results/upr_source_preservation_v1.json')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify(body,size,expected):
    observed=hashlib.sha1(b'blob '+str(len(body)).encode()+b'\0'+body).hexdigest()
    if len(body)!=size or observed!=expected:raise ValueError('Exact size and pinned Git blob required')


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,request,response,status,message,headers,target):return None


def read_response(response,url,size):
    headers={n:response.headers.get(n) for n in ['Content-Length','Content-Encoding','Date','ETag','Last-Modified','Content-Type']}
    if (response.status!=200 or response.geturl()!=url or headers['Content-Encoding'] not in [None,'','identity']
            or headers['Content-Length'] not in [None,str(size)]):raise ValueError('Exact identity HTTP200 response required')
    metadata={'status':response.status,'headers':headers}
    try:body=response.read(size+1)
    except http.client.IncompleteRead as error:
        body=error.partial[:size+1];metadata['read_error']='IncompleteRead'
    return body,metadata


def check_limits(logical,allocated,project,free,memory,own_bytes):
    budget=json.loads((ROOT/RESOURCE).read_text())
    other=budget['remaining_phase_bytes']-budget['open_phases']['upr_static_audit_v1']['remaining_bytes']
    future=1048576+other+max(0,32768-own_bytes)+8192
    private_remaining=max(0,262144-max(logical,allocated))
    other_private=budget['fresh_or_unused_private_reserve_bytes']-262144
    if (max(logical,allocated)>262144 or own_bytes>32768 or project+future>=1073741824
            or free-future-private_remaining-other_private<=1073741824 or memory<6442450944):
        raise ValueError('UPR cache/complete phase/project/free/memory guard')


def resources():
    if sha(ROOT/RESOURCE)!=RESOURCE_SHA:raise ValueError('Resource receipt changed')
    paths=[PRIVATE,*PRIVATE.rglob('*')] if PRIVATE.exists() else []
    if PRIVATE.is_symlink() or any(p.is_symlink() or p.stat().st_uid!=1000 for p in paths):raise ValueError('Owned nonsymlink private cache required')
    for p in paths:
        if p.stat().st_mode&0o777!=(0o700 if p.is_dir() else 0o600):raise ValueError('Private mode700/files600 required')
    logical=sum(p.stat().st_size for p in paths);allocated=sum(p.stat().st_blocks*512 for p in paths)
    own=sum((ROOT/n).stat().st_size for n in PHASE_FILES if (ROOT/n).is_file())
    project=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file());free=shutil.disk_usage(ROOT).free
    memory=next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    check_limits(logical,allocated,project,free,memory,own)
    return dict(private_logical_bytes=logical,private_allocated_bytes=allocated,phase_bytes=own,
        project_bytes=project,root_free_bytes=free,MemAvailable_bytes=memory)


def main():
    if (ROOT/OUT).exists() or PRIVATE.exists() or PRIVATE.is_symlink():raise ValueError('Fresh once-only acquisition paths required')
    os.umask(0o077);os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(30,30))
    before=None;entries=[];failure=None;received=0
    try:
        before=resources()
        if PRIVATE.parent.is_symlink():raise ValueError('Private parent symlink forbidden')
        PRIVATE.mkdir(mode=0o700)
        opener=urllib.request.build_opener(NoRedirect()).open
        for name,(size,blob) in BLOBS.items():
            resources();url=BASE+name;target=PRIVATE/Path(name).name;body=b''
            row={'source_path':name,'private_path':str(target),'url':url,'expected_bytes':size,'expected_git_blob_sha1':blob,
                'retrieved_UTC':datetime.now(timezone.utc).isoformat(),'authenticated':False};entries.append(row)
            try:
                request=urllib.request.Request(url,headers={'Accept-Encoding':'identity','User-Agent':'vhcell-static-upr-audit'})
                try:response=opener(request,timeout=20)
                except urllib.error.HTTPError as error:response=error
                with response:
                    row['status']=response.status;row['headers']=dict(response.headers.items())
                    body,transport=read_response(response,url,size);row.update(transport)
            finally:
                received+=len(body);row.update(bytes=len(body),sha256=hashlib.sha256(body).hexdigest())
                with target.open('xb') as stream:stream.write(body)
            if received>sum(n+1 for n,b in BLOBS.values()):raise ValueError('Whole bounded HTTP body cap')
            if row.get('read_error'):raise ValueError('Incomplete raw response')
            verify(body,size,blob);row['authenticated']=True
            print('Authenticated '+name+' '+str(len(body))+' bytes',flush=True)
    except Exception as error:failure={'type':type(error).__name__,'message':str(error)}
    try:after=resources()
    except Exception as error:
        after={'guard_error':str(error)};failure=failure or {'type':type(error).__name__,'message':str(error)}
    result={'schema':'upr_source_acquisition_v1','passed':failure is None,'failure':failure,'source_commit':COMMIT,
        'entries':entries,'HTTP_body_bytes':received,'maximum_HTTP_body_bytes':sum(n+1 for n,b in BLOBS.values()),
        'resources_before':before,'resources_after':after,'resource_sha256':RESOURCE_SHA,
        'producer_sha256':sha(__file__),'test_sha256':sha(ROOT/'tests/test_upr_static_v1.py'),
        'redirects_followed':0,'automatic_retries':0,'model_or_rate_or_solver_or_install_calls':0}
    manifest=(json.dumps({'commit':COMMIT,'all_entries_authenticated':len(entries)==len(BLOBS) and all(e['authenticated'] for e in entries),'entries':entries},separators=(',',':'))+'\n').encode()
    if len(manifest)>8192:raise ValueError('Small private manifest cap')
    if PRIVATE.exists():
        with (PRIVATE/'manifest.json').open('xb') as stream:stream.write(manifest)
        result['private_manifest_sha256']=sha(PRIVATE/'manifest.json')
        try:result['final_resources']=resources()
        except Exception as error:
            result.update(passed=False,final_resource_error=str(error))
    body=(json.dumps(result,separators=(',',':'))+'\n').encode()
    if len(body)>8192 or sum((ROOT/n).stat().st_size for n in PHASE_FILES if (ROOT/n).is_file())+len(body)>32768:
        raise ValueError('Complete static phase receipt guard')
    with (ROOT/OUT).open('xb') as stream:stream.write(body)
    print(json.dumps({'passed':result['passed'],'failure':failure,'receipt_sha256':sha(ROOT/OUT),'receipt_bytes':len(body),'body_bytes':received}))
    return int(not result['passed'])


if __name__=='__main__':raise SystemExit(main())
