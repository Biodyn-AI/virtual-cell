"""Train a donor-separated, variability-stratified predictor of unmeasured knockout effects."""
import argparse
import csv
from datetime import datetime,timezone
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from pancrispr_landmark_data import STUDY,gene_ids
from organoid_trplet import digest
from organoid_trplet_score import axis_map


def group_folds(tissues):
    groups,counts=np.unique(tissues,return_counts=True);load=np.zeros(5,int);assignment={}
    for i in sorted(range(len(groups)),key=lambda k:(-counts[k],groups[k])):
        k=int(np.argmin(load));assignment[groups[i]]=k;load[k]+=counts[i]
    return np.array([assignment[g] for g in tissues])


def sparse_ridge(x,y,q,indices,penalty):
    """Solve short per-gene regressions with their own, ordered landmark sets."""
    out=np.empty((len(q),y.shape[1]),dtype='f4')
    if np.any(indices<0):
        lengths=(indices>=0).sum(axis=1)
        if (lengths==0).any():raise ValueError('Missing all landmark features for a gene')
        for width in np.unique(lengths):
            keep=lengths==width
            out[:,keep]=sparse_ridge(x,y[:,keep],q,indices[keep,:width],penalty)
        return out
    cov=x.T@x;cross=x.T@y
    for start in range(0,y.shape[1],256):
        rows=np.arange(start,min(start+256,y.shape[1]));index=indices[rows]
        gram=cov[index[:,:,None],index[:,None,:]].copy()
        gram[:,np.arange(index.shape[1]),np.arange(index.shape[1])]+=penalty
        beta=np.linalg.solve(gram,cross[index,rows[:,None]][:,:,None])[:,:,0]
        out[:,rows]=np.einsum('ngi,gi->ng',q[:,index],beta,optimize=True)
    return out


def standardize(x,q):
    median=np.nanmedian(x,axis=0);x=np.where(np.isfinite(x),x,median);q=np.where(np.isfinite(q),q,median)
    mean=x.mean(0);sd=np.maximum(x.std(0),.035)
    return np.clip((x-mean)/sd,-6,6),np.clip((q-mean)/sd,-6,6)


def severity(x, reference, gene_reference):
    xc=reference-reference.mean();scale=(x-x.mean(1,keepdims=True))@xc/max(float(xc@xc),1e-10)
    scale=np.clip(scale,0,2.5)
    return x.mean(1,keepdims=True)+scale[:,None]*(gene_reference-reference.mean())


def component_forecasts(x,y,q,authored):
    median=np.nanmedian(y,axis=0).astype('f4');y=np.where(np.isfinite(y),y,median);mean=y.mean(0)
    pilot=np.median(x,axis=0);base=severity(x,pilot,median);query_base=severity(q,pilot,median)
    train,query=standardize(x,q);yc=y-mean;gram=train.T@train; cross=train.T@yc
    eig,vec=np.linalg.eigh(gram);order=np.argsort(eig)[::-1];eig,vec=eig[order],vec[:,order]
    bank={'median':np.broadcast_to(median,(len(q),len(median))),'mean':np.broadcast_to(mean,(len(q),len(median))),'severity':query_base}
    for name,k,penalty in [('ridge_1',len(eig),1.),('ridge_20',len(eig),20.),('ridge_100',len(eig),100.),('ridge_400',len(eig),400.),('pc8',8,20.),('pc32',32,20.)]:
        bank[name]=mean+((query@vec[:,:k])/(eig[:k]+penalty))@(vec[:,:k].T@cross)
    sx,sq=standardize(x-severity(x,pilot,pilot),q-severity(q,pilot,pilot));sy=y-base;sy_mean=sy.mean(0)
    bank['severity_ridge']=query_base+sy_mean+sq@np.linalg.solve(sx.T@sx+100*np.eye(sx.shape[1]),sx.T@(sy-sy_mean))
    distance=np.maximum((query*query).sum(1)[:,None]+(train*train).sum(1)-2*query@train.T,0)
    neighbors=np.argsort(distance,axis=1)
    for k in (3,15,50):
        # Chunk the held samples to avoid a donor-by-neighbor-by-genome temporary.
        bank['neighbor_'+str(k)]=np.stack([y[idx[:k]].mean(0) for idx in neighbors])
    top=np.argsort(abs(cross),axis=0)[-10:][::-1].T
    for k in (1,5,10):bank['top_'+str(k)]=mean+sparse_ridge(train,yc,query,top[:,:k],max(1.,.04*len(x)))
    bank['published_features_ridge']=mean+sparse_ridge(train,yc,query,authored,max(1.,.04*len(x)))
    return {n:np.asarray(p,dtype='f4') for n,p in bank.items()}


def convex_weights(predictions,observed,max_iterations=160):
    pred=predictions.astype(float);target=observed.astype(float);k=pred.shape[1];start=np.full(k,1/k)
    def loss(weights):
        residual=pred@weights-target;mag=np.sqrt(residual**2+1e-9)
        return mag.mean(),pred.T@(residual/mag)/len(mag)
    out=minimize(loss,start,jac=True,method='SLSQP',bounds=[(0,1)]*k,constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones_like(w))],options={'maxiter':max_iterations,'ftol':1e-9})
    if not out.success:raise ValueError('Historical mixture failed: '+out.message)
    weights=np.clip(out.x,0,1);return weights/weights.sum()


def authors_axis(src,targets,symbols,pilot,all_supported):
    # The authors' feature tables are contiguous in the public archive. They are
    # available and ZIP-CRC-checked before the larger trained model download finishes.
    raw=src/'ceres-infer.zip';raw=raw if raw.exists() else src/'directory-only.partial'
    demo=pd.read_csv(src/'PC9SKMELCOLO_L200_CERES_Features.csv').feature.tolist();pos=dict(zip(pilot,range(len(pilot))))
    stable=[];indices=[]
    with zipfile.ZipFile(raw) as z:
        members=set(z.namelist())
        for i,symbol in enumerate(symbols):
            name='ceres-infer/L200_models/feats_'+symbol+'.csv'
            if name not in members:continue
            feats={r['feature'] for r in list(csv.DictReader(io.StringIO(z.read(name).decode())))[:10]}
            ids=[re.search(r'\((\d+)\)',s)[1] for s in demo if s in feats]
            if (len(ids)==10 or (all_supported and len(ids)>0)) and len(ids)==len(feats) and all(k in pos for k in ids):
                stable.append(i);indices.append([pos[k] for k in ids]+[-1]*(10-len(ids)))
    if len(stable)<5000:raise ValueError('Inadequate common ten-landmark target coverage')
    return np.array(stable),np.array(indices)


def train(root,all_supported=False):
    study=root/'analyses'/STUDY;src=root/'source-archives'/STUDY
    stem='project_all' if all_supported else 'project'
    if (study/(stem+'_seal.json')).exists():raise FileExistsError('Project predictions already frozen')
    p=study/'inputs.npz';hist=study/'history.npz'
    if digest(p)!=json.loads((study/'pilot_seal.json').read_text())['input_sha256'] or digest(hist)!=json.loads((study/'roster_seal.json').read_text())['history_sha256']:raise ValueError('Inputs differ from registration')
    with np.load(hist) as h,np.load(p) as q:
        pilot=h['pilot']; mask,features=authors_axis(src,h['targets'],h['symbols'],pilot,all_supported);genes=h['targets'][mask];symbols=h['symbols'][mask]
        x=q['train_pilot'];y=h['train_y'][:,mask];query=q['test_pilot'];folds=group_folds(h['tissues']);patients=q['patients'];ids=q['ids'];tissue=q['tissues']
    # Preserve the held-tissue training loss while bounding memory from simultaneous method banks.
    rng=np.random.default_rng(193188);total=y.size;flat=rng.choice(total,min(1400000,total),replace=False);rr,cc=np.unravel_index(flat,y.shape)
    keep=np.isfinite(y[rr,cc]);rr=rr[keep];cc=cc[keep];observed=y[rr,cc];oof=None
    for k in np.unique(folds):
        valid=np.flatnonzero(folds==k);training=np.flatnonzero(folds!=k)
        bank=component_forecasts(x[training],y[training],x[valid],features);names=[n for n in bank if n!='published_features_ridge']
        if oof is None:oof=np.empty((len(rr),len(names)),dtype='f4')
        use=np.flatnonzero(folds[rr]==k);rows=np.searchsorted(valid,rr[use]);cols=cc[use]
        for j,name in enumerate(names):oof[use,j]=bank[name][rows,cols]
        print('Completed tissue block',int(k),len(valid),flush=True)
    spread=np.nanstd(y,axis=0);bins=np.searchsorted(np.quantile(spread,[.25,.5,.75]),spread);global_w=convex_weights(oof,observed);weights=[]
    for k in range(4):
        use=bins[cc]==k;weights.append(.75*convex_weights(oof[use],observed[use])+.25*global_w)
    weights=np.array(weights);bank=component_forecasts(x,y,query,features);allp=np.stack([bank[n] for n in names]);bank['project']=np.einsum('gm,mig->ig',weights[bins],allp).astype('f4');bank['global']=np.einsum('m,mig->ig',global_w,allp).astype('f4');bank['equal']=allp.mean(0)
    dest=study/(stem+'.npz');np.savez_compressed(dest,genes=genes,symbols=symbols,ids=ids,patients=patients,tissue=tissue,names=list(bank),forecasts=np.stack(list(bank.values())).astype('f4'),bins=bins,weights=weights,global_weights=global_w,components=names,features=features)
    report=dict(utc=datetime.now(timezone.utc).isoformat(),source_pilot_sha256=digest(p),forecast_sha256=digest(dest),genes=len(genes),patients=len(ids),historical_patients=len(x),groups=np.bincount(folds).tolist(),fitted_entries=len(observed),components=names,weights=weights.tolist(),global_weights=global_w.tolist())
    (study/(stem+'_seal.json')).write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--all-supported',action='store_true');a=p.parse_args()
    with threadpool_limits(3):train(a.root,a.all_supported)
