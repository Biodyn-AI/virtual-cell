"""Audit transfer when the test plate and all its cell lines are absent from training."""
from pathlib import Path
import sys
import hashlib
import json
import numpy as np
from scipy.spatial.distance import cdist
import pyarrow.parquet as pq
from scripts.response1079 import choose, credit, signatures, moment, smooth, masked_loss


def split(labels,plate):
    test=np.flatnonzero(labels[:,4]==plate)
    train=np.flatnonzero(~np.isin(labels[:,0],labels[test,0]))
    drugs=labels[train,1]
    test=test[[np.sum(drugs==key)>=2 for key in labels[test,1]]]
    exact=np.array([np.sum(np.all(labels[train,1:4]==row[1:4],axis=1))>=2 for row in labels[test]])
    return train,test,exact


def reliability(x,drugs,plates):
    """Estimate a shared fraction of variance from different-plate pairs."""
    i,j=np.where(np.triu((drugs[:,None]==drugs)&(plates[:,None]!=plates),1))
    if not len(i):
        return 0.
    product=np.sum(x[i]*x[j])
    energy=np.sum(x[i]**2)+np.sum(x[j]**2)
    return float(np.clip(2*product/max(1.e-12,energy),0,1))


def forecast(x,train,query):
    dose=train[:,2].astype(float)
    drug=train[:,1]
    global_average=x.mean(0)
    centers={k:(x[dose==k].mean(0) if np.any(dose==k) else global_average)
             for k in set(dose)|set(query[:,2].astype(float))}
    centered=x-np.stack([centers[k] for k in dose])
    rho=reliability(centered,drug,train[:,4])
    bank=[]
    for row in query:
        d=float(row[2])
        idx=drug==row[1]
        w=1/(1+abs(np.log10(dose[idx]/d)))
        w/=w.sum()
        v=w@centered[idx]
        shrink=rho/max(1.e-10,rho+(1-rho)*(w@w))
        matched=idx&(dose==d)
        mean=x[matched if matched.sum()>=2 else idx].mean(0)
        bank.append(dict(zero=np.zeros_like(mean),global_mean=global_average,dose_mean=centers[d],
                         drug_mean=x[idx].mean(0),mean=mean,quarter=.25*mean,
                         nearest=x[np.flatnonzero(idx)[w.argmax()]],fixed=centers[d]+.25*v,
                         empirical=global_average+rho*(mean-global_average),
                         rotated=centers[d]+shrink*np.roll(v,1),reliable=centers[d]+shrink*v))
    return {k:np.stack([b[k] for b in bank]) for k in bank[0]},rho


def impute(x,visible,aux,groups):
    keep=np.isfinite(visible).all(0)
    h=int(keep.sum())
    if not h:
        raise ValueError('No common visible panel')
    mask=np.r_[keep,np.ones(512,dtype=bool)]
    x=x[:,mask]
    v=visible[:,keep]
    a,b=x[:,:h],x[:,h:]
    gram=a.T@a
    ridge=v@np.linalg.solve(gram+.5*np.trace(gram)/h*np.eye(h),a.T@b)
    near=np.argpartition(cdist(v,a),4,axis=1)[:,:5]
    neighbors=b[near].mean(1)
    main=moment(x,np.arange(len(x)))
    prior=moment(aux[:,mask].astype(float),groups)
    out={'ridge':ridge,'nearest':neighbors,'zero':np.zeros_like(ridge)}
    for name,cov in [('tahoe',main),('joint',.8*main+.2*prior)]:
        _,out[name]=smooth(cov,np.zeros((1,x.shape[1])),v)
        out['average_'+name]=.5*out[name]+.25*(neighbors+ridge)
    return out,h


def aggregate(records):
    result={}
    for key in ['mse','top1']:
        values=[x[key] for x in records if x[key] is not None]
        result[key]=np.mean(values) if values else None
    return result


def score(y,p,lines):
    top=[credit(y[lines==k],p[lines==k]) for k in np.unique(lines)]
    top=[n for n in top if n is not None]
    return dict(mse=masked_loss(y,p).mean(),top1=np.mean(top) if top else None)


def run(root):
    cache=root/'tahoe'
    out=root/'blocked'
    out.mkdir(exist_ok=True)
    files=sorted(cache.glob('train-*.npz'))
    labels=np.concatenate([np.load(x)['labels'] for x in files])
    if len(files)!=40 or len(np.unique(labels[:,:4],axis=0))!=len(labels):
        raise ValueError('Unexpected conditions')
    folder=root/'acquisition'
    symbols=pq.read_table(folder/'gene_metadata.parquet',columns=['gene_symbol']).column(0).to_pylist()
    hashes=np.array([int(hashlib.sha256(g.encode()).hexdigest()[:14],16) for g in symbols])
    aux,groups=signatures(json.loads((folder/'single_drug_perturbations-v1.0.json').read_text()),symbols)
    matrix=np.concatenate([np.load(f)['response'] for f in files])
    counts=np.isfinite(matrix).sum(0)
    scores={}
    for plate in sorted(np.unique(labels[:,4]),key=int):
        tr,q,exact=split(labels,plate)
        excluded=np.ones(len(labels),bool)
        excluded[tr]=False
        selected=choose(counts-np.isfinite(matrix[excluded]).sum(0),hashes)
        x=matrix[np.ix_(tr,selected)].astype(float)
        assert np.isfinite(x).all()
        f,rho=forecast(x[:,512:],labels[tr],labels[q])
        i,h=impute(x,matrix[np.ix_(q,selected[:512])].astype(float),aux[:,selected],groups)
        np.savez_compressed(out/(plate+'.npz'),train=tr,test=q,exact=exact,genes=selected,
                            **{'f_'+k:v for k,v in f.items()},**{'i_'+k:v for k,v in i.items()})
        y=matrix[np.ix_(q,selected[512:])].astype(float)
        row=dict(n=len(q),matched=int(exact.sum()),visible=h,rho=rho)
        for task,bank,idx in [('forecast',f,slice(None)),('exact',f,exact),('impute',i,slice(None))]:
            row[task]={k:score(y[idx],v[idx],labels[q,0][idx]) for k,v in bank.items()}
        scores[plate]=row
        print(plate,len(q),h,file=sys.stderr,flush=True)
    total={key:sum(r[key] for r in scores.values()) for key in ['n','matched']}
    for task in ('forecast','exact','impute'):
        total[task]={k:aggregate([r[task][k] for r in scores.values()]) for k in row[task]}
    print(json.dumps(dict(macro=total,per_plate=scores),indent=2,allow_nan=False))


if __name__=='__main__':
    run(Path(sys.argv[1]))
