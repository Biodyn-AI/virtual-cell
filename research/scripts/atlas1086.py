"""Cross-program covariance pretraining from human RNA assays only."""
from pathlib import Path
import json
import sys
import h5py
import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
from scipy.linalg import solve
from scripts.acquire1079 import split_key,validate
from scripts.paired1081 import column,index
from scripts.response1079 import moment

TEAM={'AdamsonWeissman','DatlingerBock','DixitRegev','FrangiehIzar','PapalexiSatija',
      'SchraivogelSteinmetz','TianKampmann','WesselsSatija','XieHon'}


def bulk(x,depth,labels,minimum=20):
    values,ids,counts=np.unique(labels,return_counts=True,return_inverse=True)
    order=np.argsort(-counts,kind='stable')
    use=order[counts[order]>=minimum][:256]
    if len(use)<2:
        raise ValueError('Insufficient group support')
    reducer=sparse.csr_matrix((np.ones(len(ids)),(ids,np.arange(len(ids)))),shape=(len(values),len(ids)))[use]
    totals=reducer@depth
    if np.min(totals)<=0:
        raise ValueError('Empty group')
    pooled=reducer@x
    if sparse.issparse(pooled):
        pooled=pooled.toarray()
    profile=np.log1p(1.e4*pooled/totals[:,None])
    return profile-profile.mean(0)


def extract(path,names):
    receipt=json.loads(path.with_suffix('.h5ad.json').read_text())
    if validate(path,receipt['size'],receipt['upstream_checksum'])!=receipt['sha256']:
        raise ValueError('Unknown file revision')
    with h5py.File(path) as f:
        obs=f['obs']
        if set(column(obs,'organism').astype(str))!={'human'}:
            raise ValueError('Expected human observations')
        groups=column(obs,'perturbation')
        depth=column(obs,'ncounts').astype(float)
        source=index(f['var'])
        if len(set(source))!=len(source):
            raise ValueError('Ambiguous RNA index')
        _,src,dst=np.intersect1d(source,names,return_indices=True)
        x=f['X']
        kind=x.attrs['encoding-type']
        if kind=='csc_matrix':
            # Avoid materializing the full gene-by-cell matrix from the larger cohorts.
            ptr=x['indptr'][:]
            parts=[]
            for start in range(0,len(source),512):
                cols=src[(src>=start)&(src<start+512)]
                if not len(cols):
                    continue
                stop=min(start+512,len(source))
                sl=slice(ptr[start],ptr[stop])
                block=sparse.csc_matrix((x['data'][sl],x['indices'][sl],ptr[start:stop+1]-ptr[start]),
                                        shape=(len(depth),stop-start))
                parts.append(block[:,cols-start])
            values=sparse.hstack(parts,format='csr')
            dst=dst[np.argsort(src//512,kind='stable')]
        elif kind=='csr_matrix':
            full=sparse.csr_matrix((x['data'][:],x['indices'][:],x['indptr'][:]),shape=x.attrs['shape'])
            values=full[:,src]
        elif kind=='array':
            values=np.vstack([x[i:i+512,:][:,src] for i in range(0,len(depth),512)])
        else:
            raise ValueError('Unrecognized matrix')
        response=bulk(values,depth,groups)
        out=np.zeros((len(response),len(names)))
        out[:,dst]=response
        if not np.isfinite(out).all():
            raise ValueError('Nonfinite direction')
        return out,dict(rows=len(depth),genes=len(src),groups=len(response),team=split_key(path.name))


def shared(teams,selected):
    return np.mean([moment(x[:,selected],np.arange(len(x))) for x in teams],axis=0)


def kernel_model(x,y,q):
    # Squared distance in the concatenation of normalized direction and log magnitude.
    norm=np.linalg.norm(x,axis=1)
    scale=max(1.e-9,np.median(norm))
    def embed(z):
        length=np.linalg.norm(z,axis=1,keepdims=True)
        return np.hstack([z/np.maximum(length,1.e-9),np.log1p(length/scale)])
    a,b=embed(x),embed(q)
    def kernel(u):
        dist=(u*u).sum(1)[:,None]+(a*a).sum(1)-2*u@a.T
        return np.exp(-dist/2.)
    weights=solve(kernel(a)+.2*np.eye(len(a)),y,assume_a='pos')
    return kernel(b)@weights


def run(root):
    folder=root/'atlas'
    folder.mkdir(exist_ok=True)
    panels=np.unique(np.concatenate([np.load(x)['genes'] for x in (root/'blocked').glob('*.npz')]))
    genes=pq.read_table(root/'acquisition'/'gene_metadata.parquet',columns=['gene_symbol']).column(0).to_numpy()[panels]
    np.save(folder/'panels.npy',panels)
    sources={}
    for path in sorted((root/'acquisition').glob('*.h5ad')):
        if split_key(path.name) not in TEAM or 'protein' in path.name or '2019_iPSC' in path.name or '10X010' in path.name or '13_days' in path.name:
            continue
        out=folder/path.with_suffix('.npz').name
        if out.exists():
            with np.load(out) as f:
                sources[path.name]=json.loads(str(f['spec']))
        else:
            values,meta=extract(path,genes)
            np.savez_compressed(out,x=values,spec=json.dumps(meta))
            sources[path.name]=meta
        print(path.name,sources[path.name],flush=True)
    if len(sources)!=16:
        raise ValueError('Incorrect source roster')
    (folder/'sources.json').write_text(json.dumps(sources,indent=2))


if __name__=='__main__':
    run(Path(sys.argv[1]))
