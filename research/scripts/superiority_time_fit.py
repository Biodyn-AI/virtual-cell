"""Fit lineage-held history mixtures for prospective reporter prediction."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from vhcell.landmark_transfer import LandmarkTransfer


def read(folder, split, outputs=False):
    with np.load(folder/f'{split}_pilots.npz') as f:
        ids, g, x = f['names'], f['families'], f['x']
    if not outputs:
        return ids,g,x
    with np.load(folder/f'{split}_outcomes.npz') as f:
        if not np.array_equal(f['names'],ids) or not np.array_equal(f['families'],g):
            raise ValueError('Pilot/outcome identities disagree')
        y=f['y']
    good=np.isfinite(y).all(1)
    return ids[good],g[good],x[good],y[good]


def family_weights(groups):
    _,index,counts=np.unique(groups,return_counts=True,return_inverse=True)
    return 1/counts[index]


def phase_features(x, only_cdk=False):
    c=x[:,:3]
    fast=c[:,2]-c[:,1]
    slow=(c[:,2]-c[:,0])/2
    age=x[:,7]
    h=x[:,6]
    features=[c[:,2],fast,slow,fast-slow,np.tanh(fast/.035), np.maximum(h,0)/24, (h>=0).astype(float)]
    if not only_cdk:
        p=x[:,3:6]
        features.extend([p[:,2],p[:,2]-p[:,1],(p[:,2]-p[:,0])/2,
                         np.log1p(age),x[:,8], np.minimum(age/12,1), (p[:,2]-p[:,0])*fast])
    return np.column_stack(features)


def scaler(a,b):
    med=np.median(a,axis=0)
    scale=np.maximum(a.std(axis=0),1e-8)
    return (a-med)/scale,(b-med)/scale


def ensemble_matrix(bank, names):
    return np.stack([bank[name] for name in names],axis=2)


def simplex_weights(bank, truth, groups):
    """Minimize root-balanced, smoothed absolute loss on held historical roots."""
    names=sorted(bank)
    stack=ensemble_matrix(bank,names)
    weights=family_weights(groups)
    weight=(weights/weights.sum())[:,None]/truth.shape[1]
    def objective(mix):
        residual=stack@mix-truth
        scale=np.sqrt(residual**2+1e-10)
        penalty=2e-6 * np.sum(mix**2)
        return float(np.sum(scale*weight)+penalty), np.einsum('ij,ijk->k',weight*residual/scale,stack)+4e-6*mix
    answer=minimize(objective,np.full(len(names),1/len(names)),jac=True,method='SLSQP',
                    bounds=[(0.,1.)]*len(names),constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones_like(w)}],
                    options={'maxiter':250,'ftol':1e-10})
    if not answer.success:
        raise ValueError(f'Cannot fit historical mixture: {answer.message}')
    return dict(zip(names,np.maximum(answer.x,0)/np.maximum(answer.x,0).sum()))


def mix(bank,weights):
    return sum(bank[k]*v for k,v in weights.items() if v>0)


def base_forecasts(x,y,groups,new,min_model):
    weight=family_weights(groups)
    weight=weight/weight.mean()
    cur=x[:,2:3]
    qcur=new[:,2:3]
    current=np.tile(qcur,(1,3))
    bank={'persistence':current,'damped_velocity':np.clip(current+(new[:,2:3]-new[:,0:1])/4*np.array([2.,3.,4.]),0,1)}
    # Transform these raw C/(C+N) observations to the C/N units of the original source-only model.
    converted=new[:,:3]/np.maximum(1e-8,1-new[:,:3])
    source=min_model.predict(converted)
    source=np.maximum(source,0)
    bank['min_source']=source/(1+source)
    bank['historical_median']=np.tile(np.median(y,axis=0),(len(new),1))
    for positive in (False,True):
        hist=(x[:,6]>=0)==positive
        test=(new[:,6]>=0)==positive
        if not hist.any():hist=np.ones(len(x),bool)
        for key in ('clock_drift','min_12_calibrated'):
            bank.setdefault(key,np.empty_like(current))
        bank['clock_drift'][test]=current[test]+np.median(y[hist]-cur[hist],axis=0)
        # One reproducible reference per family, selected without looking at its outcome magnitude.
        pool=np.flatnonzero(hist)
        chosen={}
        for i in pool:
            ident=hashlib.sha256((str(int(groups[i]))+'/'+','.join(map(str,x[i]))).encode()).digest()
            if groups[i] not in chosen or ident<chosen[groups[i]][0]:
                chosen[groups[i]]=(ident,i)
        selection=[i for _,i in sorted(chosen.values())[:12]]
        ref=x[selection,:3]
        src=np.maximum(min_model.predict(ref/np.maximum(1e-8,1-ref)),0)
        src=src/(1+src)
        bank['min_12_calibrated'][test]=.5*(bank['min_source'][test]+np.median(y[selection]-src,axis=0)
                                   +current[test]+np.median(y[selection]-cur[selection],axis=0))
    for spec in ('current','raw','phase','cdk_phase'):
        if spec=='current': a,b=cur,qcur
        elif spec=='raw': a,b=x,new
        else: a,b=phase_features(x,spec=='cdk_phase'),phase_features(new,spec=='cdk_phase')
        a,b=scaler(a,b)
        distance=cdist(b,a,'sqeuclidean')
        nearest=np.argsort(distance,axis=1,kind='stable')
        for change in ((False,True) if spec!='current' else (False,)):
            anchor=qcur if change else 0
            target=y-cur if change else y
            tag=spec+('_change' if change else '_level')
            for alpha in (1,32):
                fit=Ridge(alpha=alpha).fit(a,target,sample_weight=weight)
                bank[f'{tag}_ridge{alpha}']=anchor+fit.predict(b)
            if spec=='current': continue
            for k in (16,64):
                near=target[nearest[:,:min(k,len(a))]]
                bank[f'{tag}_neighbors{k}']=anchor+np.mean(near,axis=1)
                bank[f'{tag}_median{k}']=anchor+np.median(near,axis=1)
            for leaf in (8,32):
                fit=ExtraTreesRegressor(n_estimators=64,min_samples_leaf=leaf,max_features=1.0,
                                      random_state=8352,n_jobs=1).fit(a,target,sample_weight=weight)
                bank[f'{tag}_trees{leaf}']=anchor+fit.predict(b)
            for loss in ('absolute_error','squared_error'):
                forecast=[]
                for j in range(3):
                    est=HistGradientBoostingRegressor(loss=loss,max_iter=80,max_leaf_nodes=9,
                         min_samples_leaf=30,l2_regularization=1.,learning_rate=.07,early_stopping=False,random_state=5142)
                    est.fit(a,target[:,j],sample_weight=weight)
                    forecast.append(est.predict(b))
                bank[f'{tag}_boost_{loss}']=anchor+np.column_stack(forecast)
    return {k:np.clip(v,0,1) for k,v in bank.items()}


def model_members(bank, kind):
    if kind=='standard_stack':
        return [k for k in bank if 'phase_' not in k and '_change_' not in k]
    if kind=='cdk_only_stack':
        return [k for k in bank if k.startswith(('current_', 'cdk_phase_')) or k in ('persistence','clock_drift','damped_velocity','min_source','min_12_calibrated','historical_median')]
    return [k for k in bank if not k.startswith('cdk_phase_')]


def fit_weights(x,y,g,min_model):
    families=sorted(set(g),key=lambda s:hashlib.sha256(f'calibration/{s}'.encode()).digest())
    assignment={family:i%4 for i,family in enumerate(families)}
    folds=np.asarray([assignment[i] for i in g])
    bank={}
    for fold in range(4):
        test=folds==fold
        entries=base_forecasts(x[~test],y[~test],g[~test],x[test],min_model)
        for k,v in entries.items():
            bank.setdefault(k,np.empty_like(y))[test]=v
    settings={}
    for kind in ('standard_stack','cdk_only_stack','state_stack'):
        members=model_members(bank,kind)
        for positive in (False,True):
            subset=(x[:,6]>=0)==positive
            settings[f'{kind}/{int(positive)}']=simplex_weights({k:bank[k][subset] for k in members},y[subset],g[subset])
    return settings


def forecast(x,y,g,query,min_model,weights):
    bank=base_forecasts(x,y,g,query,min_model)
    for kind in ('standard_stack','cdk_only_stack','state_stack'):
        pred=np.empty((len(query),3))
        for positive in (False,True):
            subset=(query[:,6]>=0)==positive
            pred[subset]=mix({k:v[subset] for k,v in bank.items()},weights[f'{kind}/{int(positive)}'])
        bank[kind]=pred
    return bank


def freeze(folder,part):
    _,groups,x,y=read(folder,'history',True)
    names,receiving,q=read(folder,part)
    if set(groups)&set(receiving):raise ValueError('Related trajectories entered both splits')
    min_model=LandmarkTransfer.load(folder/'cdk2_levels.npz')
    weights_path=folder/'weights.json'
    if not weights_path.exists():
        weights_path.write_text(json.dumps(fit_weights(x,y,groups,min_model),indent=2)+'\n')
    bank=forecast(x,y,groups,q,min_model,json.loads(weights_path.read_text()))
    method_names=sorted(bank)
    file=folder/f'{part}_forecasts.npz'
    np.savez_compressed(file,names=names,families=receiving,methods=method_names,p=np.stack([bank[k] for k in method_names]))
    receipt={'forecast_sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'weights_sha256':hashlib.sha256(weights_path.read_bytes()).hexdigest(),
             'methods':len(bank),'history_complete_rows':len(groups),'history_families':len(set(groups)),
             'query_rows':len(q),'query_roots':len(set(receiving))}
    (folder/f'{part}_seal.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('partition',choices=['primary','reserve'])
    args=p.parse_args()
    freeze(args.folder,args.partition)
