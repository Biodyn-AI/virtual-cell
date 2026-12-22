"""Acquire four exact official RBC source blobs remotely; no model execution."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
COMMIT='784bda55a74550d7a6e3659bec4639a8dd1a8c8b'
BASE='https://raw.githubusercontent.com/SBRG/MASSpy/'+COMMIT+'/'
SELECTED={'src/mass/example_data/models/WholeCellRBC_MA_Rates.xml':(251490,'54cb5c44c67af85868780a3ca69caecf89f5e000'),
 'src/mass/example_data/models/WholeCellRBC_MM_Rates.xml':(365655,'3497c5320db9cb54db44eb500ac2e0965196516a'),
 'src/mass/example_data/models/WholeCellRBC_MA_Rates.json':(127758,'eeac938288db213c6fc85a57532cec64e45aa4ea'),
 'LICENSE':(1087,'e624e7764be446a8ee036445196b939e699b9218')}


def fetch_blob(url,size,expected_blob,*,opener=urllib.request.urlopen):
    request=urllib.request.Request(url,headers={'Accept-Encoding':'identity'})
    with opener(request,timeout=30) as response:
        if response.status!=200 or response.headers.get('Content-Encoding','identity')!='identity' or response.headers.get('Content-Length') not in {None,str(size)}:
            raise ValueError('Exact successful identity response required')
        content=bytearray()
        while len(content)<size:
            block=response.read(min(65536,size-len(content)))
            if not block:raise ValueError('Truncated blob body')
            content.extend(block)
        if len(content)!=size or response.read(1):raise ValueError('Overlong blob body')
    raw=bytes(content)
    if hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()!=expected_blob:
        raise ValueError('Pinned Git blob identity mismatch')
    return raw


def main():
    private=Path('/run/user/1000/vhcell-rbc-source-xuruoe30')
    if not private.is_dir() or sum(p.stat().st_size for p in private.rglob('*') if p.is_file())+sum(x[0] for x in SELECTED.values())>16*1024**2:
        raise ValueError('Private cached-source16MiB guard failed')
    if sum(x[0]+1 for x in SELECTED.values())>1024**2:raise ValueError('Authorized network budget exceeded')
    destination=private/('masspy_'+COMMIT[:12]);destination.mkdir(mode=0o700)
    entries=[]
    for name,(size,blob) in SELECTED.items():
        raw=fetch_blob(BASE+name,size,blob);path=destination/Path(name).name
        descriptor=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(descriptor,'wb') as stream:stream.write(raw)
        entries.append({'source_path':name,'private_path':str(path),'url':BASE+name,'bytes':size,
             'git_blob_sha1':blob,'sha256':hashlib.sha256(raw).hexdigest()})
    checked={'created_utc':datetime.now(timezone.utc).isoformat(),'repository':'SBRG/MASSpy','commit':COMMIT,
        'entries':entries,'aggregate_response_bytes':sum(x['bytes'] for x in entries),
        'maximum_authorized_network_bytes':1024**2,'private_total_bytes':sum(p.stat().st_size for p in private.rglob('*') if p.is_file()),
        'license':'MIT, copyright2020 SBRG; complete notice retained in private/LICENSE',
        'source_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'network_transport':'Exact selected raw blobs streamed remotely; plugin metadata supplied immutable Git identities, no repository clone.',
        'native_model_or_ODE_or_package_install_calls':0,'durable_source_copies':0}
    encoded=(json.dumps(checked,indent=2,allow_nan=False)+'\n').encode();assert len(encoded)<8192
    output=ROOT/'results/masspy_rbc_source_acquisition_v1.json'
    with output.open('xb') as stream:stream.write(encoded)
    print(json.dumps({'receipt':str(output.relative_to(ROOT)),'sha256':hashlib.sha256(encoded).hexdigest(),'bytes':len(encoded),'network_body_bytes':checked['aggregate_response_bytes']}))


if __name__=='__main__':main()
