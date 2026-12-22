"""One-way assessment of the immutable expression checkpoint on other human assays."""
import json
from pathlib import Path
import sys
import h5py
import numpy as np
from scipy import sparse
from scripts.acquire1079 import split_key,validate
from scripts.paired1081 import index,column
from scripts.mask1092 import recover,context
from scripts.response1079 import credit
from scripts.stress1088 import cross_losses,mixture_grid

TEAMS={'AissaBenevolenskaya','ChangYe','GasperiniShendure','NormanWeissman','ShifrutMarson','ZhaoSims'}


def summarize(x,labels,depth,minimum=20):
    names,ids,n=np.unique(labels,return_inverse=True,return_counts=True)
    order=np.argsort(-n,kind='stable')
    selected=[j for j in order if n[j]>=minimum and str(names[j]).strip() not in ('','nan','None')][:256]
    if len(selected)<2:
        return None
    reducer=sparse.csr_matrix((np.ones(len(ids)),(ids,np.arange(len(ids)))),shape=(len(n),len(ids)))[selected]
    merged=reducer@x
    if sparse.issparse(merged):
        merged=merged.toarray()
    size=reducer@depth
    if size.min()<=0:
        raise ValueError('Cannot normalize a group without any nonpanel counts')
    average=np.asarray(x.sum(axis=0)).reshape(-1)/depth.sum()
    return np.log2(1+1.e4*merged/size[:,None])-np.log2(1+1.e4*average)


def read_sparse(x,cols):
    """Stream blocks and derive depth from disjoint non-panel columns."""
    rows,width=x.attrs['shape']
    kind=x.attrs['encoding-type']
    ptr=x['indptr'][:]
    depth=np.zeros(rows)
    outside=np.ones(width,dtype=bool)
    outside[cols]=False
    parts=[]
    axis=width if kind=='csc_matrix' else rows
    for start in range(0,axis,512 if kind=='csc_matrix' else 4096):
        end=min(start+(512 if kind=='csc_matrix' else 4096),axis)
        sl=slice(ptr[start],ptr[end])
        args=(x['data'][sl],x['indices'][sl],ptr[start:end+1]-ptr[start])
        if not np.isfinite(args[0]).all() or args[0].min(initial=0)<0:
            raise ValueError('Need nonnegative expression counts')
        if kind=='csc_matrix':
            z=sparse.csc_matrix(args,shape=(rows,end-start))
            depth+=z@outside[start:end].astype(float)
            parts.append(z[:,~outside[start:end]])
        elif kind=='csr_matrix':
            z=sparse.csr_matrix(args,shape=(end-start,width))
            depth[start:end]=z@outside.astype(float)
            parts.append(z[:,cols])
        else:
            raise ValueError('Unsupported layout')
    values=sparse.hstack(parts,format='csr') if kind=='csc_matrix' else sparse.vstack(parts,format='csr')
    return values,depth


def read_dense(x,cols):
    """Match the sparse reader, aligned to complete HDF5 row chunks."""
    rows,_=x.shape
    block_size=x.chunks[0] if x.chunks else 1024
    depth=np.zeros(rows)
    values=np.empty((rows,len(cols)),dtype=x.dtype)
    for start in range(0,rows,block_size):
        use=slice(start,start+block_size)
        block=x[use]
        if not np.isfinite(block).all() or block.min()<0:
            raise ValueError('Need nonnegative expression counts')
        values[use]=block[:,cols]
        block[:,cols]=0
        depth[use]=block.sum(1,dtype=float)
    return values,depth


def process(path,panel):
    receipt=json.loads(path.with_suffix('.h5ad.json').read_text())
    assert validate(path,receipt['size'],receipt['upstream_checksum'])==receipt['sha256']
    with h5py.File(path) as f:
        meta=dict(team=split_key(path.name),sha256=receipt['sha256'])
        if set(column(f['obs'],'organism').astype(str))!={'human'}:
            return dict(meta,excluded='species'),None
        symbols=index(f['var'])
        if len(set(symbols))!=len(symbols):
            return dict(meta,excluded='nonunique features'),None
        _,src,dst=np.intersect1d(symbols,panel,return_indices=True)
        dst=dst[np.argsort(src)]
        src.sort()
        meta.update(visible=int((dst<512).sum()),hidden=int((dst>=512).sum()))
        if min(meta['visible'],meta['hidden'])<256:
            return dict(meta,excluded='insufficient panel'),None
        groups=column(f['obs'],'perturbation').astype(str)
        reader=read_dense if isinstance(f['X'],h5py.Dataset) else read_sparse
        values,depth=reader(f['X'],src)
        responses=summarize(values,groups,depth)
        if responses is None:
            return dict(meta,excluded='insufficient groups'),None
        full=np.full((len(responses),1024),np.nan)
        full[:,dst]=responses
        meta.update(groups=len(full),rows=len(groups))
        return meta,full


def run(root):
    folder=root/'other'
    folder.mkdir(exist_ok=True)
    checkpoint=root/'masked_rna_1092.npz'
    expected=json.loads(Path('results/mask1092_checkpoint.json').read_text())
    validate(checkpoint,expected['bytes'],'sha256:'+expected['sha256'])
    with np.load(checkpoint) as f:
        gene_list=np.r_[f['visible'],f['hidden']]
        a,b=f['a'],f['b']
        trained=(f['coeff'],f['size'],float(f['scale']))
        basis=f['basis']
    # Rebuild the comparison ablations from the original training data only.
    labels,matrix,names,fit=context(root)
    idx={k:i for i,k in enumerate(names)}
    x,y,factors=fit(np.arange(len(labels)),np.array([idx[k] for k in gene_list]))
    np.testing.assert_equal(a,x)
    np.testing.assert_equal(b,y)
    np.testing.assert_allclose(factors['complete'],basis,atol=1.e-10)
    factors['complete']=basis
    del matrix
    sources={}
    for path in sorted((root/'acquisition').glob('*.h5ad')):
        if split_key(path.name) not in TEAMS:
            continue
        file=folder/(path.stem+'.npz')
        if file.exists():
            with np.load(file) as saved:
                meta=json.loads(str(saved['meta']))
                full=None if 'excluded' in meta else saved['profiles']
        else:
            meta,full=process(path,gene_list)
            args={} if full is None else dict(profiles=full)
            np.savez_compressed(file,meta=json.dumps(meta),**args)
        sources[path.name]=meta
        print(path.name,meta.get('groups',meta.get('excluded')),file=sys.stderr,flush=True)
        if full is None:
            continue
        v=full[:,:512]
        predictions=recover(a,b,v,factors,trained)
        predictions['zero']=np.zeros_like(predictions['ridge'])
        predictions['training_average']=np.broadcast_to(b.mean(0),predictions['ridge'].shape)
        predictions['row_mean']=np.repeat(np.nanmean(v,axis=1)[:,None],512,axis=1)
        np.savez_compressed(folder/(path.stem+'_forecast.npz'),**predictions)
    (folder/'issued.json').write_text(json.dumps(sources,indent=2))
    print(json.dumps(sources,indent=2))


def score(root):
    folder=root/'other'
    sources=json.loads((folder/'issued.json').read_text())
    if len(sources)!=8 or {entry['team'] for entry in sources.values()}!=TEAMS:
        raise ValueError('Not all development records are available')
    tasks={}
    for name,meta in sources.items():
        if 'excluded' in meta:
            continue
        with np.load(folder/(Path(name).stem+'.npz')) as file:
            y=file['profiles'][:,512:]
        with np.load(folder/(Path(name).stem+'_forecast.npz')) as file:
            names=file.files
            p=np.stack([file[k] for k in names])
        loss=cross_losses(p,y).mean(0)
        meta.update(mse=dict(zip(names,loss.diagonal())),
                    top1={k:credit(y,v) for k,v in zip(names,p,strict=True)})
        tasks.setdefault(meta['team'],[]).append(loss)
    names_grid,w=mixture_grid(names,'fixed_complete')
    def compare(loss):
        others=((w@loss)*w).sum(1)
        best=others.argmin()
        mse=loss[names.index('fixed_complete'),names.index('fixed_complete')]
        return dict(error=mse,controls=len(w),best=names_grid[best],best_error=others[best],
                    gain_pct=100*(1-mse/others[best]),single=dict(zip(names,loss.diagonal())))
    averages={k:np.mean(v,axis=0) for k,v in tasks.items()}
    report=dict(summary=compare(np.mean(list(averages.values()),axis=0)),
                teams={k:compare(v) for k,v in averages.items()},files=sources)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    {'issue':run,'score':score}[sys.argv[1]](Path(sys.argv[2]))
