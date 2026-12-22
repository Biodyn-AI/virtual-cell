"""Archive only registered, processed validation files. No outcome parsing."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from urllib.parse import quote
import requests


def geo_files(text):
    return [Path(row.split(' = ',1)[1]).name for row in text.splitlines()
            if row.startswith('!Series_supplementary_file = ftp://ftp.ncbi.nlm.nih.gov/')]


def url_for(series,key):
    if not re.fullmatch('GSE[0-9]+',series) or not key.startswith(series+'_') or key!=Path(key).name:
        raise ValueError('Expected a file from this series')
    return f'https://ftp.ncbi.nlm.nih.gov/geo/series/{series[:-3]}nnn/{series}/suppl/{quote(key)}'


def verify(path,size):
    if path.stat().st_size==0 or size and path.stat().st_size!=size:
        raise ValueError('Incomplete file')
    with path.open('rb') as f:
        head=f.read(128).lstrip()
        if head.lower().startswith((b'<!doctype',b'<html',b'<?xml')):
            raise ValueError('Web response')
        for ext,signature in [('.gz',b'\x1f\x8b'),('.h5ad',b'\x89HDF'),('.xlsx',b'PK')]:
            if path.name.lower().endswith(ext) and not head.startswith(signature):
                raise ValueError('Unexpected format')
        f.seek(0)
        return hashlib.file_digest(f,'sha256').hexdigest()


def acquire(folder,key,urls,max_bytes=1_000_000_000,expected=None):
    if Path(key).name!=key:
        raise ValueError('Invalid filename')
    folder.mkdir(parents=True,exist_ok=True)
    file=folder/key
    receipt=folder/(key+'.receipt.json')
    staging=folder/('.partial-'+key)
    if file.exists():
        record=json.loads(receipt.read_text())
        if verify(file,record['bytes'])!=record['sha256']:
            raise ValueError('Archived file changed')
        return
    attempts=[]
    for url in urls:
        try:
            time.sleep(.65)
            with requests.get(url,timeout=(15,100),stream=True) as response:
                response.raise_for_status()
                if response.status_code!=200:
                    raise ValueError('Unexpected HTTP status')
                size=int(response.headers.get('Content-Length',0))
                if size>max_bytes:
                    raise ValueError('Above size limit')
                sha=hashlib.sha256()
                # Some GEO archives are gzip files mislabeled as HTTP transport compression.
                encoded=response.headers.get('Content-Encoding','').lower()
                preserve=key.lower().endswith(('.rds','.gz')) and encoded in ('x-gzip','gzip')
                chunks=response.raw.stream(2**20,decode_content=False) if preserve else response.iter_content(2**20)
                with staging.open('wb') as out:
                    for part in chunks:
                        if out.tell()+len(part)>max_bytes:
                            raise ValueError('Above size limit')
                        sha.update(part)
                        out.write(part)
                actual=verify(staging,None if encoded and not preserve else size)
                if actual!=sha.hexdigest() or (expected and expected!=actual):
                    raise ValueError('SHA-256 mismatch')
                record=dict(file=key,source=url,sha256=actual,bytes=staging.stat().st_size,
                            time=datetime.now(timezone.utc).isoformat(),role='validation candidate',
                            provider_hash=expected,last_modified=response.headers.get('Last-Modified'),
                            earlier_attempts=attempts)
                staging.rename(file)
                receipt.write_text(json.dumps(record,indent=2)+'\n')
                print('OK',key,record['bytes'],flush=True)
                return
        except (ValueError,requests.RequestException) as error:
            status=getattr(getattr(error,'response',None),'status_code',None)
            attempts.append(dict(source=url,reason=type(error).__name__,status=status))
            print('Failed',key,status,type(error).__name__,flush=True)
    print('UNAVAILABLE',key,flush=True)


def series(root,register):
    entries=[]
    for name,keys in register.items():
        candidates=geo_files((root/'register'/(name+'.soft')).read_text())
        for key in keys:
            if key not in candidates:
                raise ValueError(f'Unregistered file {key}')
            link=url_for(name,key)
            alternative=f'https://www.ncbi.nlm.nih.gov/geo/download/?acc={name}&format=file&file={quote(key)}'
            entries.append((root/'rna'/name,key,[link,alternative]))
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda row:acquire(*row),entries))


if __name__=='__main__':
    series(Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_text()))
