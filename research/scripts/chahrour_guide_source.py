"""Losslessly read the fixed IGVF guide assignment as sparse blocks without executing pickle."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import pickletools
import re
import time
from urllib.request import Request,urlopen

import numpy as np

URL="https://igvf-public.s3.amazonaws.com/2026/10/29/2bdd99cf-8927-4d30-8547-a22d97df2578/IGVFFI9448NBQC.pkl"
SIZE, OFFSET, CELLS, GUIDES = 46073788938,345,566699,10160
ROWS=512
ETAG='"46aa2460e3460d00e3d2241db063a506-5493"'
HEADER_SHA="aca67a85b06dc9f7efab0562c793151a5f4dee4a3b8ad58285b6a4c6e56f94cf"
TRAILER_SHA="fa5d9b6968dc2dbbc85e2b235ba60e87564ddf8cc07953fa0301e47d6fd7c127"
SOURCE_MD5="1bd318e170c011564b65be3c52fc58a6"


def sparse_pack(raw):
    # Using bit patterns also preserves signed zero and any noncanonical NaN payload.
    bits=np.frombuffer(raw,dtype='<u8')
    pos=np.flatnonzero(bits).astype('u4')
    return pos,bits[pos]


def recover(pos, bits, rows, columns):
    if len(pos)!=len(bits) or (len(pos) and (pos[-1]>=rows*columns or np.any(pos[1:]<=pos[:-1]))):
        raise ValueError("Invalid sparse range record")
    out=np.zeros(rows*columns,dtype='<u8')
    out[pos]=bits
    values=bits.view('<f8')
    group=pos//columns
    valid=(values>0)&np.isfinite(values)
    bad=(values<0)|~np.isfinite(values)
    count=np.bincount(group[valid].astype(int),minlength=rows)
    contaminated=np.bincount(group[bad].astype(int),minlength=rows)>0
    keep=valid & (count[group]==1) & ~contaminated[group]
    cols=np.full(rows,-1,dtype=np.int32)
    umis=np.zeros(rows,dtype=float)
    cols[group[keep]]=pos[keep]%columns
    umis[group[keep]]=values[keep]
    return out.view('<f8').reshape(rows,columns),cols,umis


def fetch(lo,hi):
    for attempt in range(6):
        try:
            req=Request(URL,headers={'Range':f'bytes={lo}-{hi-1}','If-Match':ETAG})
            with urlopen(req,timeout=55) as r:
                if r.status!=206 or r.headers.get('Content-Range')!=f'bytes {lo}-{hi-1}/{SIZE}' or r.headers.get('ETag')!=ETAG:
                    raise ValueError("Unexpected S3 range or revision")
                block=r.read()
            if len(block)!=hi-lo:raise OSError("Short S3 read")
            return block
        except OSError:
            if attempt==5:raise
            time.sleep(2**attempt)


def download(folder,workers,reverse=False):
    folder.mkdir(exist_ok=True,parents=True)
    def pack(start):
        dest=folder/f'rows-{start:06d}.npz'
        if dest.exists():return
        end=min(start+ROWS,CELLS)
        raw=fetch(OFFSET+8*GUIDES*start,OFFSET+8*GUIDES*end)
        pos,val=sparse_pack(raw)
        with dest.with_suffix('.part').open('wb') as f:
            np.savez_compressed(f,pos=pos,bits=val,sha=np.array(hashlib.sha256(raw).hexdigest()))
        dest.with_suffix('.part').replace(dest)
    chunks=list(range(0,CELLS,ROWS))
    if reverse:chunks.reverse()
    with ThreadPoolExecutor(workers) as ex:
        for n,_ in enumerate(ex.map(pack,chunks)):
            if n%100==0:print(f"{min((n+1)*ROWS,CELLS)}/{CELLS} guide rows",flush=True)


def assemble(folder):
    header,trailer=fetch(0,OFFSET),fetch(OFFSET+8*GUIDES*CELLS,SIZE)
    if hashlib.sha256(header).hexdigest()!=HEADER_SHA or hashlib.sha256(trailer).hexdigest()!=TRAILER_SHA:
        raise ValueError("Wrong axis or numeric layout")
    # The two string lists in this pinned trailer appear in numeric row, then column order.
    strings=[a for op,a,_ in pickletools.genops(trailer) if op.name in ('SHORT_BINUNICODE','BINUNICODE')]
    start=next(i for i,s in enumerate(strings) if re.fullmatch(r'[ACGT]{16}-\d+',s))
    barcodes=strings[start:start+CELLS]
    at=start+CELLS
    if strings[at]!='name':raise ValueError("Expected DataFrame axis separator")
    guides=strings[at+1:at+1+GUIDES]
    if (len(set(barcodes))!=CELLS or not all(re.fullmatch(r'[ACGT]{16}-\d+',s) for s in barcodes)
            or len(set(guides))!=GUIDES or strings[at+1+GUIDES]!='_typ'):
        raise ValueError("Non-unique or truncated axes")
    check=hashlib.md5(header)
    calls=[];amount=[]
    for start in range(0,CELLS,ROWS):
        with np.load(folder/f'rows-{start:06d}.npz',allow_pickle=False) as x:
            dense,col,umi=recover(x['pos'],x['bits'],min(ROWS,CELLS-start),GUIDES)
            if hashlib.sha256(dense).hexdigest()!=str(x['sha']):raise ValueError("Range did not restore")
        check.update(dense)
        calls.append(col);amount.append(umi)
    check.update(trailer)
    if check.hexdigest()!=SOURCE_MD5:raise ValueError("Reconstructed original does not match IGVF")
    col=np.concatenate(calls);score=np.concatenate(amount);ok=col>=0
    np.savez_compressed(folder/'sole_guide.npz',barcodes=np.asarray(barcodes)[ok],
                        guides=np.asarray(guides)[col[ok]],values=score[ok])
    (folder/'header.bin').write_bytes(header);(folder/'trailer.bin').write_bytes(trailer)
    (folder/'checked.json').write_text(json.dumps(dict(source=URL,md5=check.hexdigest(),
        original_bytes=SIZE,rows=CELLS,cols=GUIDES,eligible=int(ok.sum())),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['download','assemble']);p.add_argument('folder',type=Path)
    p.add_argument('--workers',type=int,default=12);p.add_argument('--reverse',action='store_true')
    a=p.parse_args()
    if a.action=='download':download(a.folder,a.workers,a.reverse)
    else:assemble(a.folder)
