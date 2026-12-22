"""1078. Build the O'Neil-only pretraining bank from the three CC BY supplements."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
import numpy as np
from openpyxl import load_workbook

PINS = {
    '22503127':'4a0622c074b9c505661fb6e5edf8dbbb018f1be33b2bec8058fb7d933ed66dec',
    '22503130':'4a85ebffc9a3c94b7cb3c0f26a8d90accb363282913bfbbf708e56cb6c6b3d6b',
    '22503133':'a0e2e002dc06c34e8aedf3206877a93bab7e45190ad8bb8e70ed79ff24c14818'}


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def write(path,record):
    with path.open('x') as out:
        json.dump(record,out,indent=2,allow_nan=False)
        out.write('\n')
    print(path,digest(path),flush=True)


def provenance(raw):
    files = {}
    for key,pin in PINS.items():
        path = raw/(key+'.xlsx')
        metadata = path.with_suffix('.json')
        info = json.loads(metadata.read_text())
        desc = info['files'][0]
        assert info['license']['name']=='CC BY' and info['doi'].endswith(key+'.v1')
        assert digest(path)==pin and path.stat().st_size==desc['size']
        with path.open('rb') as f:
            assert hashlib.file_digest(f,'md5').hexdigest()==desc['computed_md5']
        files[key] = dict(doi=info['doi'],url=desc['download_url'],size=desc['size'],
                          md5=desc['computed_md5'],sha256=pin,license=info['license']['url'],
                          title=info['title'],metadata_sha256=digest(metadata))
    return files


def rows(raw,key):
    book = load_workbook(raw/(key+'.xlsx'),read_only=True,data_only=True)
    try:
        table = book.active
        header = next(table.values)
        assert header[:2]==('BatchID','cell_line') and header[-2]=='mu/muMax'
        assert header[4 if key=='22503127' else 7]=='viability1'
        yield from table.iter_rows(min_row=2,values_only=True)
    finally:
        book.close()


def value(replicates,relative):
    v = [k for k in replicates if isinstance(k,(int,float))]
    if not v or not isinstance(relative,(int,float)):
        return None
    return median(v),relative


def put(blocks,batch,line,a,x,b,y,reps,relative):
    if b<a:
        a,x,b,y = b,y,a,x
    sub = blocks.setdefault((batch,line,a,b),{})
    val = value(reps,relative)
    if (x,y) in sub:
        if sub[x,y]!=val:
            raise ValueError('Conflicting combination')
        return True
    sub[x,y] = val
    return False


def interpolate(curve,doses):
    x = sorted(k for k in curve if curve[k] is not None)
    if len(x)<3 or min(doses)<.95*x[0] or max(doses)>1.05*x[-1]:
        return None
    vals = np.array([curve[k] for k in x])
    return np.column_stack([np.interp(np.log(doses),np.log(x),y) for y in vals.T])


def windows(curves,key,block):
    a,b = [sorted(set(k)) for k in zip(*block)]
    if not (len(a)==len(b)==4 and len(block)==16 and None not in block.values()):
        return None
    x,y = [interpolate(curves.get((*key[:2],drug),{}),doses)
           for drug,doses in zip(key[2:],(a,b),strict=True)]
    if x is None or y is None:
        return None
    return np.stack([np.vstack((x[i:i+3],y[j:j+3],[block[u,v] for u in a[i:i+3] for v in b[j:j+3]]))
                     for i in range(2) for j in range(2)])


def build(root):
    assert __debug__
    raw = root/'raw'
    sources = provenance(raw)
    curves,blocks = defaultdict(dict),{}
    repeated = Counter()
    for i,(batch,line,a,x,*r) in enumerate(rows(raw,'22503127'),1):
        dose = curves[batch,line,a]
        response = value(r[:6],r[-2])
        if x in dose:
            assert dose[x]==response
            repeated['single'] += 1
        dose[x] = response
    for j,(batch,line,a,x,b,y,_,*r) in enumerate(rows(raw,'22503133'),1):
        assert batch in (1,2,3) and a!=b and x>0 and y>0
        repeated['combination'] += int(put(blocks,batch,line,a,x,b,y,r[:4],r[-2]))
    inputs,ids = [],[]
    split = Counter()
    for key,block in sorted(blocks.items()):
        z = windows(curves,key,block)
        if z is None:
            continue
        inputs.append(z)
        ids.append(key)
        split[key[0]] += 1
    features = np.stack(inputs)
    assert features.shape==(len(ids),4,15,2) and np.isfinite(features).all()
    assert len(set(ids))==len(ids)
    path = root/'merck.npz'
    with path.open('xb') as f:
        np.savez_compressed(f,profiles=features,groups=np.array(ids,dtype=str))
    report = dict(study=1078,role='pretraining only',inputs=sources,raw_singles=i,raw_combinations=j,
                  duplicates=dict(repeated),matrices=len(blocks),retained=len(inputs),batches=dict(split),
                  lines=len(set(k[1] for k in ids)),pairs=len(set(k[2:] for k in ids)),
                  drugs=len({d for k in ids for d in k[2:]}),windows=4*len(ids),output=digest(path),
                  source_plan=digest(root/'growth1078_sources.md'),builder=digest(__file__),
                  dream_metadata=digest(raw/'dream_metadata.json'))
    print({k:v for k,v in report.items() if k!='inputs'},flush=True)
    write(root/'source.json',report)


if __name__=='__main__':
    build(Path(sys.argv[1]))
