"""Issue and score the four registered studies in separate steps."""
import csv
import json
from pathlib import Path
import sys
import time
import numpy as np
import requests
from scripts.transfer1084 import STUDIES, roster, channel, profiles, apply, freeze, digest, aggregate, comparisons


def read_table(lines,ids):
    rows=csv.reader(lines,delimiter='\t')
    header=next(rows)
    columns=[(channel(key),j) for j,key in enumerate(header) if channel(key) is not None]
    if sorted(i for i,_ in columns)!=list(range(16)):
        raise ValueError('Missing or repeated isotope column')
    received={}
    for row in rows:
        if not row or row[0] not in ids:
            continue
        if row[0] in received or len(row)!=len(header):
            raise ValueError('Ambiguous sample row')
        x=np.full(16,np.nan)
        for i,j in columns:
            try:
                x[i]=float(row[j])
            except ValueError:
                continue
        received[row[0]]=x
    if set(received)!=set(ids) or len(ids)!=len(set(ids)):
        raise ValueError('Sample join failed')
    return np.stack([received[i] for i in ids])


def load(root,study,path):
    rows=roster(root,study)
    x=read_table(path.read_text().splitlines(),[r['local_sample_id'] for r in rows])
    valid,features,y=profiles(x)
    conditions=np.array([r['factors'].strip() for r in rows])[valid]
    counts=dict(nonfinite=int((~np.isfinite(x)).any(1).sum()),negative=int((x<0).any(1).sum()),
                empty=int(np.any(np.column_stack([x[:,a:b].sum(1)<=0 for a,b in [(1,4),(5,9),(10,16)]]),axis=1).sum()))
    return features,y,conditions,counts


def issue(root):
    fit=freeze(root)
    folder=root/'tracer'
    if digest(folder/'freeze.json')!=digest(Path('results/transfer1084_freeze.json')):
        raise ValueError('Freeze receipts differ')
    receipt={}
    for study,(site,analysis,_,count) in STUDIES.items():
        path=folder/(analysis+'.datatable')
        url='https://www.metabolomicsworkbench.org/rest/study/analysis_id/'+analysis+'/datatable'
        if not path.exists():
            response=requests.get(url,timeout=60)
            response.raise_for_status()
            path.write_bytes(response.content)
            time.sleep(.8)
        x,_,groups,reasons=load(root,study,path)
        metadata=dict(site=site,source=url,sha256=digest(path),selected=count,valid=len(x),
                      conditions=len(np.unique(groups)),exclusion_flags=reasons)
        if len(x):
            bank=apply(fit,x)
            for forecast in bank.values():
                np.testing.assert_allclose(forecast.sum(1),x[:,-1],atol=1.e-10)
            file=folder/(study+'.npz')
            with file.open('xb') as f:
                np.savez_compressed(f,**bank)
            metadata['predictions']=digest(file)
        receipt[study]=metadata
    with (folder/'issued.json').open('x') as out:
        json.dump(dict(code=digest(Path(__file__)),studies=receipt),out,indent=2)


def compare(names,means):
    idx=names.index('hybrid1084')
    best=min((i for i in range(len(names)) if i!=idx),key=lambda i:means[i])
    return dict(best=names[best],vs_best=1-means[idx]/means[best],
                vs_no_chem=1-means[idx]/means[names.index('no_chem')],errors=dict(zip(names,means)))


def score(root):
    folder=root/'tracer'
    receipt=json.loads(Path('results/transfer1084_issued.json').read_bytes())
    if receipt['code']!=digest(Path(__file__)):
        raise ValueError('Changed reader')
    results,programs,paired={},{},{}
    for study,meta in receipt['studies'].items():
        if not meta['valid']:
            results[study]=None
            continue
        path=folder/(STUDIES[study][1]+'.datatable')
        file=folder/(study+'.npz')
        if digest(path)!=meta['sha256'] or digest(file)!=meta['predictions']:
            raise ValueError('Changed measurements or predictions')
        _,y,groups,_=load(root,study,path)
        with np.load(file) as bank:
            names,loss=comparisons(dict(bank),y)
        point=aggregate(loss,groups)
        results[study]=compare(names,point)
        if 2*meta['valid']>=meta['selected'] and meta['conditions']>=2:
            paired[study]=[point]+[aggregate(loss[groups!=k],groups[groups!=k]) for k in np.unique(groups)]
    for site in ['Kentucky','Wistar']:
        a,b=[s for s in STUDIES if STUDIES[s][0]==site]
        if a not in paired or b not in paired:
            programs[site]=None
            continue
        report=compare(names,(paired[a][0]+paired[b][0])/2)
        drops=[compare(names,(x+paired[j][0])/2)['vs_best'] for i,j in [(a,b),(b,a)] for x in paired[i][1:]]
        report.update(worst_omission=min(drops),omissions=len(drops))
        programs[site]=report
    print(json.dumps(dict(programs=programs,studies=results),indent=2,allow_nan=False))


if __name__=='__main__':
    {'issue':issue,'score':score}[sys.argv[1]](Path(sys.argv[2]))
