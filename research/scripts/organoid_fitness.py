"""Patient-level basal-RNA and limited-pilot prediction of organoid fitness screens."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from scipy.linalg import qr
from scipy.optimize import minimize

from fitness_transfer_v2 import make_features, sparse_regression


def patient_test(patient,tissue):
    strata={p:sorted(set(tissue[patient==p]))[0] for p in set(patient)}
    key=lambda s:hashlib.sha256(("organoid-fitness-1:"+s).encode()).hexdigest()
    testing=set()
    for t in set(strata.values()):
        group=sorted((p for p,v in strata.items() if v==t),key=key)
        testing.update(group[::3])
    return np.isin(patient,list(testing))


def select_pilot(y,k=64):
    # Select broadly informative directions instead of picking the 64 most variable genes.
    center=y-np.median(y,axis=0)
    clipped=np.clip(center,*np.quantile(center,[.01,.99],axis=0))
    norm=np.sqrt(np.mean(clipped**2,axis=0))
    adjusted=clipped/np.maximum(norm,np.median(norm))
    eig,vec=np.linalg.eigh(adjusted@adjusted.T)
    basis=vec[:,np.argsort(eig)[-min(k,len(y)-1):]].T @ adjusted
    return qr(basis,mode='economic',pivoting=True)[2][:k]


def lowrank_pilot(y,new_pilot,panel,k,penalty):
    avg=y.mean(0)
    centered=y-avg
    eig,u=np.linalg.eigh(centered@centered.T)
    kept=np.flatnonzero(eig>1e-6)[-k:]
    basis=(u[:,kept].T@centered)/np.sqrt(eig[kept,None])
    design=basis[:,panel]
    gram=design@design.T
    scale=max(np.trace(gram)/len(gram),1e-6)
    coeff=np.linalg.solve(gram+penalty*scale*np.eye(len(gram)),design@(new_pilot-avg[panel]).T)
    return avg+coeff.T@basis


def mix_absolute(x,y):
    """Convex absolute-error stacking; a small smoothing constant makes the gradient stable."""
    n,k=x.shape
    def objective(w):
        r=x@w-y
        d=np.sqrt(r*r+1e-8)
        return d.mean(),x.T@(r/d)/n
    opt=minimize(objective,np.full(k,1/k),jac=True,method='SLSQP',bounds=[(0,1)]*k,
                 constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones(k))],
                 options=dict(maxiter=500,ftol=1e-9))
    if not opt.success:raise ValueError(opt.message)
    return opt.x


def header(path):
    with zipfile.ZipFile(path) as z,z.open(z.namelist()[0]) as s:
        return [next(r) for r in [csv.reader(io.TextIOWrapper(s),delimiter='\t')]*5]


def prepare(source,folder):
    folder.mkdir(exist_ok=True,parents=True)
    _,ids,origin,qc,gfields=header(source/'organoids.zip')
    assert gfields[:3]==['gene_id','symbol','ensembl_gene_id']
    ids=np.array(ids[3:])
    if len(set(ids))!=len(ids) or set(qc[3:])!={'TRUE'} or set(origin[3:])!={'Sanger'}:
        raise ValueError("Unexpected organoid cohort")
    meta=pd.read_csv(source/'models.csv',keep_default_na=False).set_index('model_id').loc[ids]
    if set(meta.model_type)!={'Organoid'} or '' in meta.patient_id.values:raise ValueError("Incomplete patient map")
    patients=meta.patient_id.to_numpy(dtype=str);tissues=meta.tissue.to_numpy(dtype=str)
    held=patient_test(patients,tissues)
    with gzip.open(source/'expression.csv.gz','rt') as f:axis=next(csv.reader(f))
    cols=[axis.index(i) for i in ids]
    rna=pd.read_csv(source/'expression.csv.gz',skiprows=4,header=None,usecols=[0,*cols]).set_index(0)[cols]
    rna=rna.loc[rna.index.notna() & ~rna.index.duplicated(keep=False)].dropna()
    # Read only development patients' score columns; held columns remain outside this phase.
    di=(np.flatnonzero(~held)+3).tolist()
    with zipfile.ZipFile(source/'organoids.zip') as z,z.open(z.namelist()[0]) as raw:
        training=pd.read_csv(raw,sep='\t',header=None,skiprows=5,usecols=[1,*di]).set_index(1)[di]
    training=training.loc[training.index.notna()&~training.index.duplicated(keep=False)].dropna()
    genes=sorted(set(training.index)&set(rna.index))
    y=training.loc[genes].to_numpy(dtype='f4').T
    expr=rna.loc[genes].to_numpy(dtype='f4').T
    panel=select_pilot(y)
    np.savez_compressed(folder/'org_inputs.npz',ids=ids,patient=patients,tissue=tissues,held=held,genes=np.array(genes),
                        panel=panel,expr=expr,y=y)
    receipt=dict(patients=len(set(patients)),models=len(ids),test_models=int(held.sum()),
                 held_patients=sorted(set(patients[held])),pilot=np.array(genes)[panel].tolist(),
                 genes=len(genes),source_sha256=hashlib.sha256((source/'organoids.zip').read_bytes()).hexdigest(),
                 input_sha256=hashlib.sha256((folder/'org_inputs.npz').read_bytes()).hexdigest())
    (folder/'org_panel.json').write_text(json.dumps(receipt,indent=2)+'\n')


def read_held(source,folder,pilot):
    with np.load(folder/'org_inputs.npz') as z:
        gs=z['genes']; panel=np.zeros(len(gs),bool);panel[z['panel']]=True
        gs=gs[panel] if pilot else gs[~panel]
        chosen=set(gs); cols=(np.flatnonzero(z['held'])+3).tolist()
        order=z['genes'][z['panel']] if pilot else gs
    found={}
    with zipfile.ZipFile(source/'organoids.zip') as z,z.open(z.namelist()[0]) as raw:
        lines=io.TextIOWrapper(raw)
        for _ in range(5):next(lines)
        for line in lines:
            symbol=line.split('\t',2)[1]
            if symbol in chosen:
                row=line.rstrip('\n').split('\t')
                found[symbol]=[np.nan if row[i] in ('','NA','NaN') else float(row[i]) for i in cols]
    matrix=np.array([found[g] for g in order],dtype='f4').T
    if pilot and not np.isfinite(matrix).all():raise ValueError('Pilot has missing values')
    np.save(folder/('org_pilot.npy' if pilot else 'org_truth.npy'),matrix)


def pilot_experts(y,q,panel):
    observed=y[:,panel]
    center=observed.mean(0)
    scale=np.maximum(observed.std(0),.05)
    a=(observed-center)/scale
    b=(q-center)/scale
    gram=(a@a.T)/a.shape[1]
    cross=(b@a.T)/a.shape[1]
    eig,u=np.linalg.eigh(gram)
    mu=y.mean(0); perf={}
    for alpha in (.15,1.,4.):
        perf['pilot_ridge_'+str(alpha)]=mu+((cross@u)/(np.maximum(eig,0)+alpha))@(u.T@(y-mu))
    near=np.argsort(np.sum((b[:,None,:]-a[None,:,:])**2,axis=2),axis=1)
    for k in (3,10):perf['pilot_neighbors_'+str(k)]=np.median(y[near[:,:k]],axis=1)
    for rank in (4,12,32):
        perf['pilot_pca_'+str(rank)]=lowrank_pilot(y,q,panel,rank,.25)
    median=np.median(y,axis=0)
    reference=median[panel]-np.mean(median[panel])
    slope=((q-q.mean(1,keepdims=True))@reference)/(reference@reference+1e-10)
    perf['pilot_severity']=np.median(q-slope[:,None]*median[panel],axis=1)[:,None]+slope[:,None]*median
    return perf


def base(expr,y,query,tissue,qt,panel,qp):
    zeros=np.zeros_like(expr); qzeros=np.zeros_like(query)
    out=make_features(expr,y,query,zeros,qzeros)
    del out['enzyme_local']  # No biochemical feature enters the organoid model.
    out['elastic_net']=sparse_regression(expr,y,query)
    ref=np.median(y,axis=0)
    tm={t:np.median(y[tissue==t],axis=0) for t in set(tissue)}
    out['tissue_median']=np.stack([tm.get(t,ref) for t in qt])
    out['partial_tissue_median']=.5*(out['tissue_median']+ref)
    if qp is not None:out.update(pilot_experts(y,qp,panel))
    return out


def finish(oof,pred,y,score_axis):
    names=list(oof)
    # A fixed uniform sample from each variability bin bounds optimisation cost.
    delta=np.median(np.abs(y-np.median(y,axis=0)),axis=0)
    groups=np.searchsorted(np.quantile(delta[score_axis],[.25,.5,.75]),delta)
    rng=np.random.default_rng(7113)
    def sample(use):
        cell=rng.integers(0,len(y),80000)
        gene=rng.choice(np.flatnonzero(use),len(cell))
        return np.stack([oof[n][cell,gene] for n in names],axis=1).astype(float),y[cell,gene].astype(float)
    x,b=sample(score_axis)
    shared=mix_absolute(x,b)
    # Also offer a tuned best conventional two-way blend and a pooled least-squares stack.
    metrics=[]
    for i in range(len(names)):
        for j in range(i,len(names)):
            for w in (.25,.5,.75,1.):
                metrics.append((np.abs(w*x[:,i]+(1-w)*x[:,j]-b).mean(),i,j,w))
    _,i,j,w=min(metrics)
    out={n:np.array(a[:,score_axis],dtype='f4') for n,a in pred.items()}
    out['selected_blend']=w*out[names[i]]+(1-w)*out[names[j]]
    ref=names.index("median")
    d=x-x[:,[ref]]
    ls=np.linalg.solve(d.T@d+len(d)*.0001*np.eye(d.shape[1]),d.T@(b-x[:,ref]))
    out['pooled_ridge_stack']=out['median']+sum(z*(out[n]-out['median']) for n,z in zip(names,ls))
    out['pooled_absolute_stack']=sum(z*out[n] for n,z in zip(names,shared))
    candidate=out['pooled_absolute_stack'].copy()
    mixtures=[]
    for level in range(4):
        mask=score_axis&(groups==level)
        x,b=sample(mask);local=.75*mix_absolute(x,b)+.25*shared
        active=groups[score_axis]==level
        candidate[:,active]=sum(z*out[n][:,active] for n,z in zip(names,local))
        mixtures.append(local.tolist())
    out['variance_adaptive_stack']=candidate
    return out,dict(base=names,pooled=shared.tolist(),group_weights=mixtures,
                    selected=[names[i],names[j],w])


def forecast(folder):
    with np.load(folder/'org_inputs.npz') as a:
        expr,t,p,h,genes,panel,y=[a[n] for n in ['expr','tissue','patient','held','genes','panel','y']]
    ids=p[~h];key=lambda patient:hashlib.sha256(('organoid-folds:'+patient).encode()).hexdigest()
    fold_for={pt:i%5 for i,pt in enumerate(sorted(set(ids),key=key))}
    fold=np.array([fold_for[pt] for pt in ids]);xx=expr[~h];tt=t[~h]
    qpilot=np.load(folder/'org_pilot.npy')
    bank={}
    for i in range(5):
        v=fold==i
        r=base(xx[~v],y[~v],xx[v],tt[~v],tt[v],panel,y[v][:,panel])
        for n,u in r.items():
            if n not in bank:bank[n]=np.empty_like(y)
            bank[n][v]=u
    pred=base(xx,y,expr[h],tt,t[h],panel,qpilot)
    ax=np.ones(len(genes),bool);ax[panel]=False
    for arm in ('rna','pilot'):
        include=[n for n in bank if arm=='pilot' or not n.startswith('pilot_')]
        estimates,fit=finish({n:bank[n] for n in include},{n:pred[n] for n in include},y,ax)
        np.savez_compressed(folder/('org_'+arm+'.npz'),predictions=np.stack(list(estimates.values())).astype('f4'),
                            methods=np.array(list(estimates)),genes=genes[ax],patients=p[h],tissues=t[h])
        (folder/('org_'+arm+'_fit.json')).write_text(json.dumps(fit,indent=2)+'\n')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('mode',choices=['prepare','pilot','predict','truth'])
    a.add_argument('folder',type=Path);a.add_argument('--source',type=Path)
    args=a.parse_args()
    if args.mode=='prepare':prepare(args.source,args.folder)
    elif args.mode=='predict':forecast(args.folder)
    else:read_held(args.source,args.folder,args.mode=='pilot')
