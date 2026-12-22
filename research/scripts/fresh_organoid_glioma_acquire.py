"""Archive the unmodified public GSC growth workbooks after checking the prediction seal."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile
from organoid_trplet import digest

STUDY='2026-12-05-fresh-glioma'


def require_frozen(study):
    seal=json.loads((study/'global_seal.json').read_text())
    if not seal['files'] or not seal['ids']:raise ValueError('The numerical prediction seal is incomplete')
    for name,value in seal['files'].items():
        if digest(study/name)!=value:raise ValueError(f'Changed prediction archive {name}')
    return seal


def acquire(root):
    study=root/'analyses'/STUDY;source=root/'source-archives'/STUDY;require_frozen(study)
    records=[]
    for number,article in [(3,32740830),(4,32740824),(6,32740818)]:
        meta=json.loads((source/f'{article}.meta.json').read_text())['files'][0]
        records.append((f'assay_macleod_s{number}.xlsx',meta['download_url'],meta['computed_md5']))
    for number,obj in [(8,10),(9,11)]:
        url=f'https://static-content.springer.com/esm/art%3A10.1038%2Fs43018-020-00154-9/MediaObjects/43018_2020_154_MOESM{obj}_ESM.xlsx'
        records.append((f'assay_richards_s{number}.xlsx',url,None))
    def retrieve(record):
        name,url,md5=record;p=source/name
        if not p.exists():
            req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0 (public research archive download)'})
            tmp=p.with_suffix('.partial')
            with urllib.request.urlopen(req,timeout=90) as response,tmp.open('wb') as out:
                while block:=response.read(2**20):out.write(block)
            with zipfile.ZipFile(tmp) as z:
                if 'xl/workbook.xml' not in z.namelist() or z.testzip() is not None:raise ValueError('Incomplete original workbook')
            if md5 and hashlib.md5(tmp.read_bytes()).hexdigest()!=md5:raise ValueError('Publisher checksum mismatch')
            tmp.replace(p)
        if md5 and hashlib.md5(p.read_bytes()).hexdigest()!=md5:raise ValueError('Stored source differs from the original')
        return dict(name=name,url=url,publisher_md5=md5,sha256=digest(p),bytes=p.stat().st_size)
    with ThreadPoolExecutor(5) as pool:archive=list(pool.map(retrieve,records))
    receipt=dict(utc=datetime.now(timezone.utc).isoformat(),global_seal_sha256=digest(study/'global_seal.json'),files=archive)
    (source/'assay_originals.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args();acquire(args.root)
