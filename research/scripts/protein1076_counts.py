"""Derive count-only auxiliary panels. Never read names, subject assignments or sequence data."""
from pathlib import Path
import gzip
import json
import sys
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scripts.protein1076_sources import REGISTER, sha
from scripts import systems_cd4_sources as old

MARKERS = ['CD3','CD25','CD27','CD127','CD279','CD4','CD8','CD14','CD19','CD56','CD45RA']
ALIASES = {'CD3':['CD3.1','CD3.2','CD3-1','CD3-2'],'CD4':['CD4.1','CD4.2','CD4-1','CD4-2'],
           'CD8':['CD8a'],'CD56':['CD56.NCAM.','CD56.NCAM.Recombinant','CD56(NCAM)','CD56(NCAM)Recombinant']}


def mapping(names):
    tokens = [s.removesuffix('_protein') for s in names]
    return [[i for i,t in enumerate(tokens) if t==k or t in ALIASES.get(k,[])] for k in MARKERS]


def labels(names):
    return [[names[i] for i in g] for g in mapping(names)]


def combine(matrix,names):
    groups = mapping(names)
    return np.column_stack([np.asarray(matrix[:,g].sum(1)).reshape(-1) if g else
                            np.full(matrix.shape[0],np.nan) for g in groups]).astype(np.float32)


def table(path):
    sep = ',' if path.name.endswith('csv.gz') else '\t'
    with gzip.open(path,'rt') as f:
        names = f.readline().strip().split(sep)[1:]
    has_total = names[0]=='total'
    if has_total:
        names = names[1:]
    chunks,totals = [],[]
    for block in pd.read_csv(path,sep=sep,usecols=range(1,len(names)+1+int(has_total)),
                             dtype=np.float32,chunksize=16384):
        z = block.to_numpy()
        if has_total:
            totals.append(z[:,0].copy())
            z = z[:,1:]
        else:
            totals.append(z.sum(1))
        chunks.append(combine(z,names))
    return np.vstack(chunks),np.concatenate(totals),labels(names)


def matrix(path):
    with gzip.open(path.with_name(path.name.replace('.mtx.gz','.proteins.txt.gz')),'rt') as f:
        names = f.read().split()
    with gzip.open(path,'rt') as f:
        assert 'matrix coordinate' in f.readline()
        dims = next(line for line in f if not line.startswith('%'))
        n,d,entries = map(int,dims.split())
        assert len(names)==d
        groups = mapping(names)
        index = np.full(d,-1,int)
        x = np.zeros((n,len(groups)),np.float32)
        total = np.zeros(n,np.float32)
        for k,g in enumerate(groups):
            index[g] = k
            if not g:
                x[:,k] = np.nan
        seen = 0
        for block in pd.read_csv(f,sep=' ',header=None,chunksize=200000):
            i,j,v = block.to_numpy().T
            assert np.all(v>=0) and np.all(v==np.floor(v))
            row,col = i.astype(int)-1,index[j.astype(int)-1]
            keep = col>=0
            np.add.at(total,row,v)
            np.add.at(x,(row[keep],col[keep]),v[keep])
            seen += len(row)
        assert seen==entries
    return x,total,labels(names)


def scito(path):
    with h5py.File(path) as h:
        names = h['var/_index'].asstr()[:].tolist()
        layer = h['layers/counts']
        cls = {'csr_matrix':sparse.csr_matrix,'csc_matrix':sparse.csc_matrix}[layer.attrs['encoding-type']]
        z = cls(tuple(layer[k][:] for k in ['data','indices','indptr']),shape=tuple(layer.attrs['shape']))
        return combine(z,names),np.asarray(z.sum(1)).ravel(),labels(names)


def select(x,total,limit=4096):
    seen = x[:,np.isfinite(x[0])]
    if not np.isfinite(seen).all() or np.any(seen<0) or not np.all(seen==np.floor(seen)):
        raise ValueError('Not raw counts')
    assert np.isnan(x[:,np.isnan(x[0])]).all() and np.isfinite(total).all()
    # Restrict unfiltered droplet tables to high-antibody barcodes. Break ties reproducibly.
    keep = (np.nansum(x,1)>0)&(total>=20)
    order = np.argsort(-total.astype(float),kind='stable')
    return x[order[keep[order]][:limit]]


def profiles(x):
    # Repeated high-complexity count tuples can flag duplicated deposits, not establish identity.
    sel = x[(x>0).sum(1)>=8]
    return set(map(bytes,np.ascontiguousarray(sel,dtype='<u4')))


def extract(root):
    receipt = json.loads((root/'acquisition.json').read_text())
    assert receipt['register']==REGISTER and sha(old.BANK)==old.PIN
    with np.load(old.BANK) as f:
        historical = profiles(np.concatenate([f['x'],f['y']],-1).reshape(-1,11))
    files,panels,info = set(),{},{}
    other = set()
    for entry in receipt['files']:
        f = root/'raw'/entry['file']
        assert sha(f)==entry['sha256']
        if f.name.endswith(('txt.gz','reference.csv.gz')):
            continue
        assert entry['sha256'] not in files
        files.add(entry['sha256'])
        reader = matrix if f.name.endswith('mtx.gz') else scito if f.suffix=='.h5ad' else table
        x,t,labs = reader(f)
        panel = select(x,t)
        k = entry['sample']
        assert len(panel)>=768 and k not in panels and sum(map(bool,labs))>=6
        keys = profiles(panel) if all(labs) else set()
        info[k] = dict(series=entry['series'],rows=len(t),selected=len(panel),features=labs,
                       min_total=float(np.sort(t)[-len(panel)]),complex_profiles=len(keys),
                       matches_old=len(keys&historical),matches_earlier=len(keys&other))
        print(k,len(t),len(panel),len(keys),len(keys&historical),len(keys&other),flush=True)
        other.update(keys)
        panels[k] = panel
        del x,t
    assert len(panels)==16
    with (root/'panels.npz').open('xb') as f:
        np.savez(f,**panels)
    with (root/'counts.json').open('x') as f:
        json.dump(dict(inputs=sha(root/'acquisition.json'),old=old.PIN,sha256=sha(root/'panels.npz'),
                       markers=MARKERS,libraries=info),f,indent=2)


if __name__=='__main__':
    extract(Path(sys.argv[1]))
