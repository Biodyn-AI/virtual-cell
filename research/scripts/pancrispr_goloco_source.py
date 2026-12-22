"""Recover the checksum-pinned goloco model release on an external research volume."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import os
from pathlib import Path
import time
import urllib.request
import zipfile

RECORD='https://zenodo.org/api/records/14251390'
TOTAL=5130807234
MD5='3811e49729e22d3146d2d57c04f0834c'
BLOCK=8*1024**2

def acquire(folder):
    folder.mkdir(exist_ok=True,parents=True);pieces=folder/'checked-ranges';pieces.mkdir(exist_ok=True)
    record=folder/'ceres-release.json'
    if not record.exists():
        with urllib.request.urlopen(RECORD,timeout=30) as reply:record.write_bytes(reply.read())
    item=json.loads(record.read_text())['files'][0]
    if item['size']!=TOTAL or item['checksum']!='md5:'+MD5:raise ValueError('Unexpected public model release')
    final=folder/'ceres-infer.zip';incomplete=folder/'directory-only.partial'
    if final.exists():return
    with incomplete.open('ab') as stream:stream.truncate(TOTAL)
    handle=os.open(incomplete,os.O_RDWR)
    def fetch(start):
        stop=min(start+BLOCK,TOTAL)-1;receipt=pieces/(str(start)+'.json');length=stop-start+1
        if receipt.exists():
            info=json.loads(receipt.read_text())
            if hashlib.sha256(os.pread(handle,length,start)).hexdigest()==info['sha256']:return
        for attempt in range(6):
            try:
                step=length if attempt<2 else 2*1024**2
                buffers=[]
                for lo in range(start,stop+1,step):
                    hi=min(stop,lo+step-1)
                    url=item['links']['self']+f'?goloco_block={lo}-{hi}&try={attempt}'
                    request=urllib.request.Request(url,headers={'Range':f'bytes={lo}-{hi}','User-Agent':'Virtual-cell-research/1.0'})
                    with urllib.request.urlopen(request,timeout=65) as resp:
                        if resp.status!=206 or resp.headers.get('Content-Range')!=f'bytes {lo}-{hi}/{TOTAL}':raise ValueError('Incomplete range response')
                        buffers.append(resp.read())
                buf=b''.join(buffers)
                if len(buf)!=length or os.pwrite(handle,buf,start)!=length:raise ValueError('Incomplete archive write')
                receipt.write_text(json.dumps({'first':start,'bytes':length,'sha256':hashlib.sha256(buf).hexdigest()}));return
            except (OSError,ValueError,http.client.HTTPException):
                if attempt==5:raise
                time.sleep(min(2**attempt,20))
    starts=list(range(0,TOTAL,BLOCK));boundary=2650381313//BLOCK*BLOCK
    try:
        for part in ([s for s in starts if s>=boundary],[s for s in starts if s<boundary]):
            with ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(fetch,part))
            os.fsync(handle)
            if part[0]==boundary:
                with zipfile.ZipFile(incomplete) as z:
                    count=sum(n.startswith('ceres-infer/L200_models/model_rd10_') for n in z.namelist())
                    if count<15000:raise ValueError('Missing published forests')
                (folder/'l200_ready.json').write_text(json.dumps({'forests':count,'first_range':boundary,'through':TOTAL-1}))
    finally:os.close(handle)
    h=hashlib.md5()
    with incomplete.open('rb') as src:
        for buf in iter(lambda:src.read(BLOCK),b''):h.update(buf)
    if h.hexdigest()!=MD5:raise ValueError('Full model release differs from publisher MD5')
    incomplete.replace(final);(folder/'full_archive_receipt.json').write_text(json.dumps({'bytes':TOTAL,'md5':MD5})+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);acquire(p.parse_args().folder)
