"""Acquire only five pinned notice/helper blobs; never import downloaded code."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import urllib.request
import urllib.parse
import urllib.error

ROOT=Path(__file__).resolve().parents[1]
META='results/ficos_repository_metadata_v1.json'
META_SHA='fe0cd096f7c9e2512b9c9ada25097e1b82efdb7d82b4c66c8f96f7757847b913'
PARENT=Path('/home/ubuntu/.cache/vhcell-mtor-source-v1')
PRIVATE=PARENT/'ficos_notice_helpers_v1'
NAMES=['LICENSE','README.md','Simulators/src/GenerateODEs.py','Simulators/src/Integrator.py','Simulators/simulator.py']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(body,row):
    blob=hashlib.sha1(b'blob '+str(len(body)).encode()+b'\0'+body).hexdigest()
    if (len(body)!=row['bytes'] or hashlib.sha256(body).hexdigest()!=row['claimed_content_sha256']
            or blob!=row['git_blob_sha1']):raise ValueError('Exact pinned file bytes/SHA256/Gitblob required')


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def http_error_302(self,request,response,status,message,headers):
        response.close();raise ValueError('Automatic redirects are not authorized')
    http_error_301=http_error_303=http_error_307=http_error_308=http_error_302


def check_limits(logical,allocated,project,free,memory):
    if (max(logical,allocated)+65536>2*1024**2 or project+2*1024**2+32768>=1024**3
            or free-2*1024**2-65536<=1024**3 or memory<6*1024**3):
        raise ValueError('Source cache/project/free-space/memory floor')


def resources():
    paths=[PARENT]+list(PARENT.rglob('*'))
    if any(p.is_symlink() or p.stat().st_uid!=os.getuid() for p in paths):raise ValueError('Owned non-symlink source prefix required')
    logical=sum(p.stat().st_size for p in paths if p.is_file());allocated=sum(p.stat().st_blocks*512 for p in paths)
    project=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file());free=shutil.disk_usage(ROOT).free
    memory=next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
    check_limits(logical,allocated,project,free,memory)
    return {'shared_source_logical_bytes':logical,'shared_source_allocated_bytes':allocated,
            'project_bytes':project,'root_free_bytes':free,'MemAvailable_bytes':memory}


def main():
    if sha(ROOT/META)!=META_SHA:raise ValueError('Prior immutable metadata changed')
    phase=ROOT/'results/resource_budget_phase_v6.json'
    if sha(phase)!='0f66e38d19cd710f7fab43b43130ac60eafb72c444291eb4b7c8842874756665':raise ValueError('Resource phase changed')
    metadata=json.loads((ROOT/META).read_text());selected={r['path']:r for r in metadata['files'] if r['path'] in NAMES}
    if set(selected)!=set(NAMES) or sum(r['bytes'] for r in selected.values())!=24691:raise ValueError('Exact five-file scope required')
    output=ROOT/'results/ficos_notice_helpers_acquisition_v1.json'
    if output.exists() or PRIVATE.exists() or PRIVATE.is_symlink():raise ValueError('Fresh once-only acquisition paths required')
    os.umask(0o077);os.sched_setaffinity(0,{0});before=resources();PRIVATE.mkdir(mode=0o700)
    opener=urllib.request.build_opener(NoRedirect()).open;entries=[];received=0;failure=None
    try:
        for name in NAMES:
            resources();row=selected[name]
            url='https://gitlab.com/api/v4/projects/26857437/repository/files/'+urllib.parse.quote(name,safe='')+'/raw?ref='+metadata['head_commit']['id']
            request=urllib.request.Request(url,headers={'Accept-Encoding':'identity','User-Agent':'vhcell-reviewed-source-only'})
            try:response=opener(request,timeout=15)
            except urllib.error.HTTPError as error:
                error.close();raise ValueError('Source HTTP status '+str(error.code))
            with response:
                if response.status!=200 or response.geturl()!=url:raise ValueError('Exact raw URL/status required')
                declared=response.headers.get('Content-Length')
                if declared is not None and int(declared)!=row['bytes']:raise ValueError('Declared raw size changed')
                body=response.read(row['bytes']+1);received+=len(body)
            if received>32768:raise ValueError('Source body cap32KiB')
            target=PRIVATE/name;target.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
            with target.open('xb') as stream:stream.write(body)
            target.chmod(0o600)
            verify(body,row)
            entries.append({'path':name,'private_path':str(target),'bytes':len(body),'sha256':sha(target),
                'git_blob_sha1':row['git_blob_sha1'],'url':url})
        if received!=24691:raise ValueError('One-pass body total changed')
        if sha(ROOT/META)!=META_SHA:raise ValueError('Metadata changed during acquisition')
    except Exception as error:failure={'type':type(error).__name__,'message':str(error)}
    try:after=resources()
    except Exception as error:
        after={'guard_error':str(error)};failure=failure or {'type':type(error).__name__,'message':str(error)}
    result={'schema':'ficos_notice_helpers_acquisition_v1','passed':failure is None,'failure':failure,
        'source_commit':metadata['head_commit']['id'],'metadata_sha256':META_SHA,'resource_v6_sha256':sha(phase),
        'private_prefix':str(PRIVATE),'entries':entries,'received_HTTP_body_bytes':received,
        'maximum_HTTP_body_bytes':32768,'private_payload_cap_bytes':65536,'shared_private_cap_bytes':2*1024**2,
        'resources_before':before,'resources_after':after,'automatic_retries':0,'redirects_followed':0,
        'model_payload_or_array_or_notebook_downloaded':False,'downloaded_source_import_exec_model_or_rate_calls':0,
        'producer_sha256':sha(__file__),'test_sha256':sha(ROOT/'tests/test_ficos_notice_audit.py')}
    encoded=(json.dumps(result,separators=(',',':'))+'\n').encode()
    if len(encoded)>8192:raise ValueError('Compact receipt cap8KiB')
    with output.open('xb') as stream:stream.write(encoded)
    output.chmod(0o600)
    print(json.dumps({'passed':result['passed'],'failure':failure,'receipt_sha256':sha(output),'receipt_bytes':len(encoded),'body_bytes':received}))
    return int(not result['passed'])


if __name__=='__main__':raise SystemExit(main())
