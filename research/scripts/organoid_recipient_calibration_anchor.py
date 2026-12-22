"""Fit two static anchors plus donor-specific deviations with fully nested calibration."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from organoid_recipient_calibration import experts,fit_ensemble,raw_forecasts,registered_experts
from organoid_trplet import digest
from organoid_trplet_score import axis_map


def absolute_weight(y,anchor,deviation):
    ok=np.isfinite(y) & (abs(deviation)>1e-12)
    if not ok.any():return 0.
    # Absolute loss is proportional to |weight - (y-anchor)/deviation|.
    # Weight each observed gene by the inverse of that donor's gene count.
    donor_weight=1/np.maximum(np.isfinite(y).sum(1,keepdims=True),1)
    importance=(abs(deviation)*donor_weight)[ok]
    ratio=((y-anchor)[ok]/deviation[ok]);order=np.argsort(ratio)
    threshold=np.searchsorted(np.cumsum(importance[order]),importance.sum()/2)
    return float(np.clip(ratio[order][threshold],0,1))


def folds(units,loo=False):
    indices=np.arange(len(units))
    order=sorted(indices,key=lambda i:hashlib.sha256(('recipient-calibration-v1:'+units[i]).encode()).hexdigest())
    fold=np.empty(len(units),int);fold[order]=indices%(len(units) if loo else 5)
    return fold


def nested_prediction(x,tissues,y,raw,units,strata,train,query,loo=False):
    inner=folds(units[train],loo)
    predictions={}
    for k in np.unique(inner):
        test=inner==k
        local=experts(x,tissues,y,raw,train[~test],train[test])
        for name in registered_experts(local):
            if name not in predictions:predictions[name]=np.empty((len(train),y.shape[1]),dtype='f4')
            predictions[name][test]=local[name]
    q=experts(x,tissues,y,raw,train,query)
    prediction,weights=fit_ensemble(predictions,q,y[train],strata,list(predictions),coefficient_floor=0)
    # The mean inner-validation forecast defines a fixed source reference for every
    # receiving organoid. It is independent of query batch membership and outcomes.
    center=np.zeros(y.shape[1])
    for level in np.unique(strata):
        take=strata==level
        center[take]=sum(w*predictions[name][:,take].mean(0,dtype=float)
                         for name,w in weights[str(level)].items())
    local_variation=np.nanstd(y[train],axis=0)
    local_strata=np.searchsorted(np.quantile(local_variation,[.25,.5,.75]),local_variation)
    control=raw['control_433'][0]
    predictions['control']=np.repeat(control[None],len(train),axis=0)
    q['control']=np.repeat(control[None],len(query),axis=0)
    anchors={}
    for kind in ('local','433'):
        models=['calibration_mean','calibration_median']+(['control'] if kind=='433' else [])
        anchors[kind],_=fit_ensemble(predictions,q,y[train],local_strata,models)
    return prediction,center,anchors


def fit(studies,index,folder,panel):
    p=folder/panel
    with np.load(folder/'training.npz') as b:
        x,y,units,tissues,genes,ids,groups=(b[k] for k in ('expression','train_y','units','tissue','genes','ids','groups'))
    original=json.loads((p/'seal.json').read_text())
    if digest(p/'forecast.npz')!=original['sha256']:raise ValueError('Original forecast differs')
    with np.load(p/'forecast.npz') as b:
        target=b['genes'];locked=b['forecasts'][list(b['methods']).index('registered_ensemble')]
    y=y[:,axis_map(genes,target)]
    raw=raw_forecasts(studies,index,target,ids,groups,units,panel=='published')
    variation=raw['centered_patient_mix'].std(0)
    strata=np.searchsorted(np.quantile(variation,[.25,.5,.75]),variation)
    settings=json.loads((folder/'training.json').read_text())
    loo=settings.get('fold_policy')=='leave_one_donor_out'
    cal=np.arange(len(y));held=np.arange(len(y),len(x));outer=folds(units[cal],loo)
    oof_deviation=np.empty_like(y);oof_anchor={k:np.empty_like(y) for k in ['433','local']}
    for k in np.unique(outer):
        validate=cal[outer==k]
        pred,mean,anchors=nested_prediction(x,tissues,y,raw,units,strata,cal[outer!=k],validate,loo)
        oof_deviation[validate]=pred-mean
        for kind in anchors:oof_anchor[kind][validate]=anchors[kind]
        print(f'{panel}: completed outer fold {k+1}',flush=True)
    pred,mean,anchors=nested_prediction(x,tissues,y,raw,units,strata,cal,held,loo)
    # The transferred component must independently reproduce the already sealed
    # original forecast before reanchoring can be interpreted as a controlled change.
    np.testing.assert_allclose(pred,locked,atol=2e-6,rtol=0)
    weights={k:absolute_weight(y,oof_anchor[k],oof_deviation) for k in anchors}
    forecasts={}
    for kind,v in anchors.items():
        for name,weight in [('fitted',weights[kind]),('0',0.),('025',.25),('05',.5),('075',.75),('1',1.)]:
            forecasts[f'anchor_{kind}_{name}']=v+weight*(locked-mean)
    dest=p/'anchor_forecast.npz'
    np.savez_compressed(dest,genes=target,units=units[held],tissue=tissues[held],methods=list(forecasts),
                        forecasts=np.stack(list(forecasts.values())).astype('f4'),center=mean,
                        anchor_433=anchors['433'][0],anchor_local=anchors['local'][0],
                        weight_433=weights['433'],weight_local=weights['local'],
                        training_deviations=oof_deviation,training_anchor_433=oof_anchor['433'],
                        training_anchor_local=oof_anchor['local'])
    receipt=dict(file=dest.name,sha256=digest(dest),weights=weights,original_sha256=original['sha256'],
                 max_original_replay_error=float(abs(pred-locked).max()),development_units=len(y),genes=len(target),
                 original_44_already_scored=True)
    (p/'anchor_seal.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ('studies','index','folder'):parser.add_argument(n,type=Path)
    parser.add_argument('panel',choices=['published','all'])
    a=parser.parse_args();fit(a.studies,a.index,a.folder,a.panel)
