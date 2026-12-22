"""Extract causal MCF7 reporter windows without exposing held outcomes during fitting."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.io import loadmat


def trailing(signal, end):
    window = signal[end-2:end+1]
    finite = window[np.isfinite(window)]
    return float(np.median(finite)) if len(finite) >= 2 else np.nan


def partition(families):
    unique = sorted(set(map(int, families)),key=lambda i: hashlib.sha256(f'vhcell-time-20261206/{i}'.encode()).digest())
    train_end, primary_end = int(.55*len(unique)), int(.80*len(unique))
    return {f:'history' if i < train_end else 'primary' if i < primary_end else 'reserve'
            for i,f in enumerate(unique)}


def panel_rows(raw, hours):
    lineage, divisions = raw['lineagetree'], raw['cell_divisions']
    cyt, nuc, p21 = (np.asarray(raw[k],float) for k in ('CDK2_cyt','CDK2_nuc','p21_sampled'))
    usable = (cyt>=0) & (nuc>=0) & ((cyt+nuc)>0)
    ratio = np.divide(cyt,cyt+nuc,out=np.full_like(cyt,np.nan),where=usable)
    p21 = np.log1p(np.where(p21>=0,p21,np.nan))
    for h in hours:
        t = 144+3*h
        cells, first = np.unique(lineage[:,t],return_index=True)
        for label,i in zip(cells,first):
            if np.any(divisions[i,t-17:t+1]):
                continue
            c = [trailing(ratio[i],t+d) for d in (-12,-6,0)]
            p = [trailing(p21[i],t+d) for d in (-12,-6,0)]
            if not np.all(np.isfinite(c+p)):
                continue
            seen = np.flatnonzero(divisions[i,:t+1])
            age = (t-seen[-1])/3 if len(seen) else t/3
            x = np.asarray([*c,*p,h,age,float(len(seen)>0)])
            y = np.array([trailing(ratio[i],t+j) if not divisions[i,t+1:t+j+1].any() else np.nan
                          for j in (9,18,27)])
            yield f'{h}/{label}', int(lineage[i,0]), x, y


def extract(folder):
    archive = folder/'source/41540_2024_428_MOESM2_ESM.zip'
    with zipfile.ZipFile(archive) as z:
        names = [s for s in z.namelist() if s.endswith('/p21Cdk2Measurements_Hypoxia.mat') and not s.startswith('__MACOSX')]
        if len(names)!=1:
            raise ValueError('Ambiguous MATLAB measurement archive')
        raw = loadmat(io.BytesIO(z.read(names[0])))
    family_split = partition(raw['lineagetree'][:,0])
    rows = list(panel_rows(raw,list(range(-42,-8,3))+list(range(6,61,3))))
    names,g,x,y = map(np.array,zip(*rows))
    split = np.asarray([family_split[int(r)] for r in g])
    published = (set(range(-39,-8,6))|set(range(6,61,6)))
    summary = {}
    for key in ('history','primary','reserve'):
        kept = (split==key) & (np.ones(len(g),bool) if key=='history' else np.isin(x[:,6],list(published)))
        np.savez_compressed(folder/f'{key}_pilots.npz',names=names[kept],families=g[kept],x=x[kept])
        np.savez_compressed(folder/f'{key}_outcomes.npz',names=names[kept],families=g[kept],y=y[kept])
        summary[key] = dict(rows=int(kept.sum()), families=len(set(g[kept])))
    summary['source_sha256'] = hashlib.sha256(archive.read_bytes()).hexdigest()
    summary['source_url'] = 'https://pmc-oa-opendata.s3.amazonaws.com/PMC11447052.1/41540_2024_428_MOESM2_ESM.zip'
    (folder/'cohort.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    extract(parser.parse_args().folder)
