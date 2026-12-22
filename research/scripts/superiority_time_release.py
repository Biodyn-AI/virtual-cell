"""Model CDK2 re-entry across conditions by calibrating historical shapes to a local pilot."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from superiority_time_fit import simplex_weights, mix
from vhcell.landmark_transfer import LandmarkTransfer


def readings(x):
    return np.column_stack((x, x[:,2]-x[:,0], x[:,2]-x[:,1], x[:,2]+x[:,0]-2*x[:,1]))


def center_scale(x):
    center=np.median(x,axis=0)
    return center,np.maximum(np.subtract(*np.quantile(x,[.75,.25],axis=0)),1e-5)


def regression(x,y,q):
    mid,scale=center_scale(x)
    a,b=(x-mid)/scale,(q-mid)/scale
    out={}
    distances=cdist(b,a,'sqeuclidean')
    near=np.argsort(distances,axis=1)
    for k in (8,32):
        out[f'neighbors{k}']=np.mean(y[near[:,:k]],axis=1)
        out[f'median{k}']=np.median(y[near[:,:k]],axis=1)
    for alpha in (1,32):
        out[f'ridge{alpha}']=Ridge(alpha=alpha).fit(a,y).predict(b)
    out['trees']=ExtraTreesRegressor(n_estimators=64,min_samples_leaf=8,n_jobs=1,random_state=11384).fit(a,y).predict(b)
    pred=[]
    for j in range(y.shape[1]):
        model=HistGradientBoostingRegressor(loss='absolute_error',max_iter=65,max_leaf_nodes=7,min_samples_leaf=15,
                    early_stopping=False,random_state=3391).fit(a,y[:,j])
        pred.append(model.predict(b))
    out['quantile_boost']=np.column_stack(pred)
    return out


def expected_curves(x,y,groups,query,min_model):
    valid=np.isfinite(y).all(1)
    x,y,groups=x[valid],y[valid],groups[valid]
    qcur=query[:,2:3]
    prediction={
        'persistence':np.repeat(qcur,y.shape[1],axis=1),
        'damped_trend':qcur+((query[:,2:3]-query[:,:1])/4)*np.array([2.,3.,4.])[:y.shape[1]],
        'historical_drift':qcur+np.median(y-x[:,2:3],axis=0)}
    if min_model is not None:
        prediction['min_source']=min_model.predict(query)[:,:y.shape[1]]
    for anchor in (False,True):
        target=y-x[:,2:3] if anchor else y
        prefix='change_' if anchor else 'level_'
        for name,value in regression(readings(x),target,readings(query)).items():
            prediction[prefix+name]=value+(qcur if anchor else 0)
    # Learn relationships between *within-condition* relative levels and future changes.
    # This permits measurement scale and activation amplitude to differ by experiment.
    a=readings(x);b=readings(query)
    qm,qs=center_scale(b);new=(b-qm)/qs
    z=np.empty_like(a);delta=np.empty_like(y);level=np.empty_like(y)
    for g in np.unique(groups):
        k=groups==g
        xm,xs=center_scale(a[k]);z[k]=(a[k]-xm)/xs
        d=y[k]-x[k,2:3];dm,ds=center_scale(d);delta[k]=(d-dm)/ds
        ym,ys=center_scale(y[k]);level[k]=(y[k]-ym)/ys
    shape={}
    for target,label in [(delta,'conditional_change'),(level,'conditional_level')]:
        for name,value in regression(z,target,new).items():
            shape[label+'_'+name]=value
    for g in np.unique(groups):
        k=groups==g
        # A local shape learned in a specific historical response regime.
        xm,xs=center_scale(a[k]);za=(a[k]-xm)/xs
        d=y[k]-x[k,2:3];dm,ds=center_scale(d)
        fit=Ridge(alpha=8).fit(za,(d-dm)/ds)
        shape['regime_'+g]=fit.predict(new)
    return prediction,shape


def adapt(q,cal,obs,base,shapes):
    refx=q[cal];cur=q[:,2:3]
    result=dict(base)
    # Initial query states, but no future query outcomes, enter assay centering.
    for name,p in base.items():
        result['corr_'+name]=p+np.nanmedian(obs-p[cal],axis=0)
    if 'corr_min_source' in result:
        result['old_calibrated_blend']=.5*(result['corr_min_source']+result['corr_persistence'])
    local={}
    for j in range(obs.shape[1]):
        valid=np.isfinite(obs[:,j])
        if valid.sum()<2:raise ValueError('Too few reference outcomes for a prediction horizon')
        for change in (False,True):
            target=obs[valid,j]-(refx[valid,2] if change else 0)
            anchor=cur[:,0] if change else np.zeros(len(q))
            for type_,a,b in [('current',refx[valid,2:],q[:,2:]),('all',readings(refx[valid]),readings(q))]:
                center,scale=center_scale(a)
                a,b=(a-center)/scale,(b-center)/scale
                near=np.argsort(cdist(b,a,'sqeuclidean'),axis=1)[:,:4]
                estimates={'neighbors':np.median(target[near],axis=1),
                           'ridge':Ridge(alpha=4).fit(a,target).predict(b)}
                for model,v in estimates.items():
                    key=f'local_{type_}_{model}_'+('change' if change else 'level')
                    local.setdefault(key,[]).append(v+anchor)
        local.setdefault('local_median',[]).append(np.full(len(q),np.median(obs[valid,j])))
    result.update({k:np.column_stack(v) for k,v in local.items()})
    normalized={}
    for name,v in shapes.items():
        change='conditional_level' not in name
        target=obs-refx[:,2:3] if change else obs
        pred=[]
        for j in range(obs.shape[1]):
            valid=np.isfinite(target[:,j])
            yc,ys=center_scale(target[valid,j])
            clipped=target[valid,j]-yc
            centered=v[:,j]-np.median(v[cal,j][valid])
            a=centered[cal][valid]
            # Conjugate shrinkage in the recipient's own units prevents an unstable
            # 12-cell slope from cancelling dependence on an informative pilot.
            slope=(a@clipped+4*ys)/(a@a+4)
            slope=np.clip(slope,0,3*ys)
            pred.append(centered*slope+np.median(target[valid,j]-a*slope))
        normalized[name]=np.column_stack(pred)+(cur if change else 0)
    regimes=[k for k in normalized if k.startswith('regime_')]
    error=np.array([np.nanmean(abs(normalized[k][cal]-obs)) for k in regimes])
    result['matched_regime']=normalized[regimes[np.argmin(error)]]
    result['pooled_regimes']=np.mean([normalized[k] for k in regimes],axis=0)
    result.update({k:v for k,v in normalized.items() if not k.startswith('regime_')})
    return result


def estimate_weights(history,min_model):
    ids,groups,x,y=(history[k] for k in ('ids','groups','x','y'))
    rows=[];truth=[];labels=[]
    for group in np.unique(groups):
        test=groups==group
        q, obs=x[test],y[test]
        expected,shapes=expected_curves(x[~test],y[~test],groups[~test],q,min_model)
        for replicate in range(8):
            order=sorted(range(len(q)),key=lambda i:hashlib.sha256(f'{replicate}/{ids[test][i]}'.encode()).digest())
            cal=np.asarray(order[:12])
            ok=np.isfinite(obs).all(1)
            ok[cal]=False
            bank=adapt(q,cal,obs[cal],expected,shapes)
            rows.append({k:v[ok] for k,v in bank.items()})
            truth.append(obs[ok]);labels.extend([group]*ok.sum())
    full={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    label=np.array(labels);truth=np.concatenate(truth)
    control={k:v for k,v in full.items() if not k.startswith(('conditional_','matched_regime','pooled_regimes'))}
    return {'historical_stack':simplex_weights(control,truth,label),'conditional_stack':simplex_weights(full,truth,label)}


def run(folder,assays):
    h=np.load(folder/'release_history.npz')
    min_model=LandmarkTransfer.load(folder/'cdk2_levels.npz')
    weights_path=folder/'release_weights.json'
    if not weights_path.exists():
        weights_path.write_text(json.dumps(estimate_weights(h,min_model),indent=2)+'\n')
    weights=json.loads(weights_path.read_text())
    for assay in assays:
        inputs=np.load(folder/f'{assay}_pilots.npz');refs=np.load(folder/f'{assay}_reference.npz')
        ids,groups,q,cal=(inputs[k] for k in ('ids','groups','x','cal'))
        np.testing.assert_array_equal(ids[cal],refs['ids'])
        predictions={}
        for arm in np.unique(groups):
            group=groups==arm
            future=refs['y'][refs['groups']==arm]
            curves,shapes=expected_curves(h['x'],h['y'],h['groups'],q[group],min_model)
            bank=adapt(q[group],cal[group],future,curves,shapes)
            for k,setting in weights.items():bank[k]=mix(bank,setting)
            for k,v in bank.items():predictions.setdefault(k,np.empty((len(q),3)))[group]=v
        names=sorted(predictions)
        dest=folder/f'{assay}_predictions.npz'
        np.savez_compressed(dest,ids=ids[~cal],groups=groups[~cal],methods=names,p=np.stack([predictions[k][~cal] for k in names]))
        receipt={'predictions':hashlib.sha256(dest.read_bytes()).hexdigest(),'n':int((~cal).sum()),'methods':len(names)}
        (folder/f'{assay}_seal.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path);p.add_argument('assays',nargs='+',choices=['ed1d','ed1e','ed1f'])
    a=p.parse_args();run(a.folder,a.assays)
