"""Partial signature pretraining and reciprocal held-line RNA transfer."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.distance import cdist
from scripts.tahoe1079 import masked_loss, fold


def choose(counts,hashes,n=512):
    order=np.lexsort((hashes,-counts))
    return np.concatenate([order[hashes[order]%2==k][:n] for k in (0,1)])


def signatures(entries,symbols):
    lookup={name:i for i,name in enumerate(symbols)}
    records=[d for d in entries if d['organism']=='human']
    # Unlisted genes supply no direction. Never use these zeros as response labels.
    directions=np.zeros((len(records),len(lookup)),dtype=np.int8)
    for i,rec in enumerate(records):
        for key,sign in [('up_genes',1),('down_genes',-1)]:
            for name,_ in rec[key]:
                if name in lookup:
                    directions[i,lookup[name]]=sign
    return directions,np.array([rec['geo_id'] for rec in records])


def credit(y,p):
    mask=np.isfinite(y).all(0)
    if len(y)<2 or mask.sum()<2:
        return None
    def unit(v):
        part=v[:,mask]
        part=part-part.mean(1,keepdims=True)
        return part/np.maximum(np.linalg.norm(part,axis=1,keepdims=True),1.e-12)
    similarity=unit(p)@unit(y).T
    best=similarity>=similarity.max(axis=1,keepdims=True)-1.e-10
    return float((best.diagonal()/best.sum(1)).mean())


def moment(x,ids):
    # Unit vector per observed signature. Equal total contribution per series.
    norm=np.linalg.norm(x,axis=1)
    nonempty=norm>0
    z=x[nonempty]/norm[nonempty,None]
    if not len(z):
        return np.zeros((x.shape[1],x.shape[1]))
    groups,ix,n=np.unique(ids[nonempty],return_inverse=True,return_counts=True)
    return z.T@(z/n[ix,None])/len(groups)


def smooth(cov,means,visible):
    h=visible.shape[1]
    values,axes=np.linalg.eigh(cov)
    noise=max(np.mean(values[:-24]),1.e-10)
    ratio=np.maximum(values[-24:]/noise-1.,0.)
    basis=axes[:,-24:]*np.sqrt(ratio)
    # Posterior conditional mean given independent noise on the observed coordinates.
    def complete(x,encoding):
        effect=np.linalg.solve(np.eye(24)+encoding.T@encoding,basis[h:].T)
        return x@encoding@effect
    return complete(means,basis),complete(visible,basis[:h])


def predict(x,keys,drugs,qkeys,qdrugs,visible,aux,groups):
    h=visible.shape[1]
    clean=np.nan_to_num(x)
    mean=np.stack([clean[keys==k].mean(0) for k in qkeys])
    raw=mean[:,h:]
    forecasts={'zero':np.zeros_like(raw),'pooled':np.broadcast_to(clean[:,h:].mean(0),raw.shape),
               'mean':raw,'half':.5*raw,'quarter':.25*raw,
               'median':np.stack([np.median(clean[keys==k,h:],axis=0) for k in qkeys]),
               'dose_pool':np.stack([clean[drugs==k,h:].mean(0) for k in qdrugs])}
    # Leave out each training line within each shared compound and dose.
    _,index,counts=np.unique(keys,return_inverse=True,return_counts=True)
    total=np.zeros((len(counts),h))
    np.add.at(total,index,clean[:,h:])
    rows=counts[index]>1
    other=(total[index[rows]]-clean[rows,h:])/(counts[index[rows],None]-1)
    slope=np.sum(other*clean[rows,h:])/max(1.e-12,np.sum(other**2))
    forecasts['calibrated']=raw*np.clip(slope,0,1)
    visible=np.nan_to_num(visible)
    near=np.argpartition(cdist(visible,clean[:,:h]),4,axis=1)[:,:5]
    imputed={'zero':forecasts['zero'],'mean':raw,'nearest5':clean[near,h:].mean(1)}
    gram=clean[:,:h].T@clean[:,:h]
    ridge=.5*np.trace(gram)/h
    imputed['ridge']=visible@np.linalg.solve(gram+max(ridge,1.e-8)*np.eye(h),
                                            clean[:,:h].T@clean[:,h:])
    # Fixed training subsets are selected without the receiving line or its outcomes.
    subset=np.random.default_rng(1079).permutation(len(clean))[:len(clean)//4]
    take=np.isin(groups,np.unique(groups)[::4])
    prior=moment(aux.astype(float),groups)
    sparse=moment(aux[take].astype(float),groups[take])
    main=moment(clean,np.arange(len(clean)))
    small=moment(clean[subset],np.arange(len(subset)))
    for name,cov in [('quarter_tahoe',small),('tahoe',main),('creeds',prior),
                     ('quarter_creeds',.8*main+.2*sparse),('joint',.8*main+.2*prior)]:
        forecasts[name],imputed[name]=smooth(cov,mean,visible)
    return forecasts,imputed


def run(root):
    cache=root/'tahoe'
    files=sorted(cache.glob('train-*.npz'))
    if len(files)!=40:
        raise ValueError('The fixed sample requires all 40 shards')
    labels=np.concatenate([np.load(x)['labels'] for x in files])
    if len(np.unique(labels[:,:4],axis=0))!=len(labels):
        raise ValueError('Repeated dose within cell line')
    lines,drugs=labels[:,0],labels[:,1]
    keys=np.array(['|'.join(t[1:4]) for t in labels])
    folder=root/'acquisition'
    symbols=pq.read_table(folder/'gene_metadata.parquet',columns=['gene_symbol']).column(0).to_pylist()
    hashes=np.array([int(hashlib.sha256(g.encode()).hexdigest()[:14],16) for g in symbols])
    aux,groups=signatures(json.loads((folder/'single_drug_perturbations-v1.0.json').read_text()),symbols)
    matrix=np.empty((len(labels),len(symbols)),dtype=np.float32)
    offset=0
    for path in files:
        with np.load(path) as f:
            y=f['response']
            matrix[offset:offset+len(y)]=y
            offset+=len(y)
    assert offset==len(labels)
    observed=np.isfinite(matrix).sum(0)
    output=root/'responses'
    output.mkdir(exist_ok=True)
    results={}
    for held in np.unique(lines):
        train,test=fold(lines,keys,held)
        if not len(test):
            continue
        selected=choose(observed-np.isfinite(matrix[lines==held]).sum(0),hashes)
        x=matrix[np.ix_(train,selected)].astype(float)
        visible=matrix[np.ix_(test,selected[:512])].astype(float)
        forecasts,imputed=predict(x,keys[train],drugs[train],keys[test],drugs[test],
                                   visible,aux[:,selected],groups)
        np.savez_compressed(output/(held+'.npz'),test=test,genes=selected,
                            **{'forecast_'+k:v for k,v in forecasts.items()},
                            **{'impute_'+k:v for k,v in imputed.items()})
        answers=matrix[np.ix_(test,selected[512:])].astype(float)
        scores=dict(n=len(test),n_training=len(train),coverage=float(np.isfinite(answers).mean()),
                    training_coverage=float(np.isfinite(x).mean()),
                    represented_creeds=len(set(groups[np.any(aux[:,selected],axis=1)])))
        for task,bank in [('forecast',forecasts),('impute',imputed)]:
            scores[task]={k:dict(mse=float(masked_loss(answers,p).mean()),top1=credit(answers,p)) for k,p in bank.items()}
        results[held]=scores
        print(held,len(test),file=sys.stderr,flush=True)
    meta=dict(shards=len(files),lines=len(np.unique(lines)),drugs=len(np.unique(drugs)),complete=len(lines),
              doses=len(np.unique(keys)),tested=sum(r['n'] for r in results.values()),
              tested_lines=len(results),observed=int(observed.sum()))
    summary={}
    for task in ('forecast','impute'):
        summary[task]={}
        for name in next(iter(results.values()))[task]:
            values=[a[task][name] for a in results.values()]
            summary[task][name]={k:np.mean([s[k] for s in values if s[k] is not None]) for k in ('mse','top1')}
    print(json.dumps(dict(metadata=meta,macro=summary,per_line=results),indent=2,allow_nan=False))


if __name__=='__main__':
    run(Path(sys.argv[1]))
