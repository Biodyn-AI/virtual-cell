"""Sealed GEO transfer. Inspect only file digests, technical headers and feature dictionaries."""
from collections import Counter
import csv
from datetime import datetime,timezone
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import h5py
import requests

MARKERS='CD3 CD25 CD27 CD127 CD279 CD4 CD8 CD14 CD19 CD56 CD45RA'.split()
ASSIGNED={'GSE'+s for s in '168264 144434 183716 213282 285659 236099 223527 280319 316527 193181 229791'.split()}


def panel(names):
    codes=[]
    for name in names:
        key=name.strip().upper()
        key=re.sub(r'^(?:ANTI[-_ ]HUMAN[-_ ]|ANTI[-_ ]|ADT[-_ ])','',key)
        if key.endswith('-PABO'):
            key=re.split(r'[:-]',key,1)[0]
        key=re.sub(r'(?:[-_ ]TOTALSEQ[-_]?[ABC](?:\d+(?:_[ABC]\d+)?)?|[-_ ]ADT|_AB)$','',key)
        codes.append({'PD-1':'CD279','CD8A':'CD8','CD56 (NCAM)':'CD56',
                      'IL-7RA':'CD127','CD127_IL-7RA':'CD127'}.get(key,key))
    counts=Counter(codes)
    return dict(n=len(names),present=[m for m in MARKERS if counts[m]],missing=[m for m in MARKERS if not counts[m]],
                duplicated=[m for m in MARKERS if counts[m]>1])


def matrix_shape(stream):
    if not stream.readline(150).lower().startswith(b'%%matrixmarket matrix coordinate'):
        raise ValueError('Invalid Matrix Market header')
    while True:
        line=stream.readline(4096)
        if not line.startswith(b'%'):
            rows,cols,_=map(int,line.split())
            return [rows,cols]


def route(sid,name):
    if sid not in ASSIGNED or not re.fullmatch(r'(?:GSM|GSE)\d+_[\w.-]*(?:features\.tsv\.gz|matrix\.mtx\.gz|filtered_feature_bc_matrix\.h5|_Ab_counts\.csv\.gz|\.adt\.matrix\.txt\.gz|_raw\.csv\.gz|_count\.csv\.gz)',name):
        raise ValueError('Not a designated matrix or dictionary')
    code=name.split('_')[0]
    group='samples' if code.startswith('GSM') else 'series'
    if group=='series' and code!=sid:
        raise ValueError('Mismatch')
    return f'https://ftp.ncbi.nlm.nih.gov/geo/{group}/{code[:-3]}nnn/{code}/suppl/{name}'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def acquire(root,sid,name,size=None):
    url=route(sid,name)
    folder=root/'private'
    path=folder/name
    receipt=root/'receipts'/(name+'.json')
    if receipt.exists():
        record=json.loads(receipt.read_bytes())
        assert record['sha256']==sha(path) and record['source']==url and record['study']==sid
        return record
    if path.exists():
        raise ValueError('Unreceipted file')
    with requests.get(url,timeout=(15,75),allow_redirects=False,headers={'Accept-Encoding':'identity'},stream=True) as response:
        if response.status_code!=200:
            raise ValueError(f'HTTP {response.status_code}')
        expected=int(response.headers.get('Content-Length',size or 0))
        if not 0<expected<=175_000_000 or (size and size!=expected):
            raise ValueError('Check size')
        tmp=folder/(name+'.partial')
        digest=hashlib.sha256()
        with tmp.open('wb') as f:
            for chunk in response.iter_content(262144):
                if f.tell()+len(chunk)>expected:
                    raise ValueError('Overlength')
                digest.update(chunk)
                f.write(chunk)
        assert tmp.stat().st_size==expected and digest.hexdigest()==sha(tmp)
        tmp.rename(path)
        record=dict(study=sid,source=url,bytes=expected,sha256=digest.hexdigest(),
                    utc=datetime.now(timezone.utc).isoformat(),modified=response.headers.get('Last-Modified'),
                    etag=response.headers.get('ETag'))
        with receipt.open('x') as out:
            json.dump(record,out,indent=2)
        return record


def roster(root,sid):
    catalog=root/'catalog'
    members=catalog/(sid+'_members.txt')
    if members.exists():
        with members.open() as f:
            for row in csv.reader(f,delimiter='\t'):
                name=row[1]
                if (sid=='GSE168264' and '_ADT_dilute' in name or
                    sid=='GSE144434' and 'Antibodies_count' in name or
                    sid=='GSE280319' and name.endswith(('features.tsv.gz','matrix.mtx.gz'))):
                    yield name,int(row[3])
    else:
        text=(catalog/(sid+'_inventory.txt')).read_text()
        for name in re.findall(r'href="([^"]+)"',text):
            if not name.startswith(sid+'_'):
                continue
            if (sid in ('GSE183716','GSE236099') and name.endswith('filtered_feature_bc_matrix.h5') or
                sid in ('GSE213282','GSE223527','GSE285659','GSE316527') and
                name.endswith(('features.tsv.gz','matrix.mtx.gz')) and 'ischemic' not in name
                and (sid!='GSE316527' or '-A_' in name) or
                sid=='GSE193181' and name.endswith('_Ab_counts.csv.gz') or
                sid=='GSE229791' and name.endswith('_PDC101.adt.matrix.txt.gz')):
                yield name,None


def gather(root,studies):
    for sid in studies:
        for name,size in roster(root,sid):
            try:
                entry=acquire(root,sid,name,size)
                print(name,entry['bytes'],flush=True)
            except (ValueError,requests.RequestException) as exc:
                print(name,'FAILED',str(exc),flush=True)
            time.sleep(.45)


def technical(path):
    """Do not open expression, index or barcode datasets within the object."""
    if path.name.endswith('.h5'):
        with h5py.File(path,'r') as f:
            m=f['matrix']
            shape=m['shape'][()].tolist()
            kinds=m['features/feature_type'][()]
            names=m['features/name'][()]
            assert len(kinds)==len(names)==shape[0]
            adt=[n.decode() for n,t in zip(names,kinds) if t==b'Antibody Capture']
            return dict(shape=shape,panel=panel(adt))
    if path.name.endswith('features.tsv.gz'):
        with gzip.open(path,'rt') as f:
            features=list(csv.reader(f,delimiter='\t'))
        adt=[v[1] for v in features if len(v)==3 and v[2]=='Antibody Capture']
        ids=[v[0] for v in features if len(v)==3 and v[2]=='Antibody Capture']
        return dict(features=len(features),panel=panel(adt),identifier_panel=panel(ids),
                    id_cd8_display=[n for k,n in zip(ids,adt) if k=='anti-human_CD8'])
    if path.name.endswith('.mtx.gz'):
        with gzip.open(path,'rb') as f:
            return dict(shape=matrix_shape(f))
    if path.name=='GSM4288255_Antibodies_count.csv.gz':
        with gzip.open(path,'rb') as f:
            header=f.readline(2048).decode().strip().split('\t')
        assert header[0]=='id' and all(k.endswith('_Ab') for k in header[1:])
        return dict(panel=panel(header[1:]))
    return dict(panel=None)


def link(files):
    for name,row in files.items():
        if not name.endswith('matrix.mtx.gz'):
            continue
        features=name.replace('matrix.mtx.gz','features.tsv.gz')
        if name.startswith('GSE285659_'):
            features='GSE285659_features.tsv.gz'
        if files.get(features,{}).get('features')!=row['shape'][0]:
            raise ValueError('Dictionary or shape mismatch')
        row['dictionary']=features


def proof(root):
    if not __debug__:
        raise ValueError('Require assertions')
    private=root/'private'
    records={}
    matrix_digests=set()
    for sid in sorted(ASSIGNED):
        files={}
        for name,size in roster(root,sid):
            if sid=='GSE280319' and size==0:
                continue
            info=json.loads((root/'receipts'/(name+'.json')).read_bytes())
            path=private/name
            assert info['source']==route(sid,name) and info['study']==sid
            assert info['bytes']==path.stat().st_size and (not size or info['bytes']==size)
            assert sha(path)==info['sha256']
            if not name.endswith('features.tsv.gz'):
                assert info['sha256'] not in matrix_digests
                matrix_digests.add(info['sha256'])
            files[name]=dict(**info,**technical(path))
        assert files
        link(files)
        records[sid]=files
    names={n for rows in records.values() for n in rows}
    assert names=={p.name for p in private.iterdir()}
    return dict(acquisitions=records,matrix_files=len(matrix_digests),files=len(names),
                total_bytes=sum(p.stat().st_size for p in private.iterdir()))


if __name__=='__main__':
    if sys.argv[2:]==['verify']:
        print(json.dumps(proof(Path(sys.argv[1])),indent=2))
    else:
        gather(Path(sys.argv[1]),['GSE'+s for s in sys.argv[2:]])
