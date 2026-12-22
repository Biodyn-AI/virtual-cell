"""Open the registered 44 organoid assays only after both numerical forecast panels are sealed."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from organoid_fitness_score import patient_means
from organoid_recipient_calibration import read_outcome_rows
from organoid_trplet import digest
from organoid_trplet_score import axis_map,targetwise_gain


def weighted_correlation(y,p,tissues,weights):
    """Recenter every gene within each resampled tissue and retain its paired observed rows."""
    moments=np.zeros((3,len(weights)))
    for tissue in np.unique(tissues):
        group=np.flatnonzero(tissues==tissue)
        if len(group)<2:continue
        masks=np.isfinite(y[group])
        packed=np.packbits(masks.T,axis=1)
        _,idx=np.unique(packed,axis=0,return_inverse=True)
        for pattern in np.unique(idx):
            col=np.flatnonzero(idx==pattern)
            rows=group[masks[:,col[0]]]
            if len(rows)<2:continue
            w=weights[:,rows];n=w.sum(1)
            a=y[np.ix_(rows,col)];b=p[np.ix_(rows,col)]
            a=a-a.mean(0);b=b-b.mean(0)
            for h,left,right in [(0,a,b),(1,a,a),(2,b,b)]:
                # The Gram matrix evaluates the weighted mean correction for
                # thousands of gene columns without a bootstrap-by-gene tensor.
                squares=w@(left*right).sum(1)
                correction=np.einsum('bi,ij,bj->b',w,left@right.T,w,optimize=True)
                moments[h]+=squares-np.divide(correction,n,out=np.zeros_like(n,dtype=float),where=n>0)
    scale=np.sqrt(np.maximum(0,moments[1])*np.maximum(0,moments[2]))
    return np.divide(moments[0],scale,out=np.zeros(len(weights)),where=scale>1e-8)


def summarize(y,methods,values,labels,baseline,candidate='registered_ensemble'):
    n=len(y);random=np.random.default_rng(133705)
    w=np.vstack([np.ones(n),random.multinomial(n,[1/n]*n,4000)])
    tissue_single=np.zeros(n);cost={};summaries={}
    for method,p in zip(methods,values):
        p=p.astype(float)
        mae=np.nanmean(abs(p-y),axis=1)
        centered=weighted_correlation(y,p,tissue_single,w)
        within=weighted_correlation(y,p,labels,w)
        cost[method]=np.stack([w@mae/n,centered,within])
        summaries[method]=dict(mae=float(mae.mean()),specificity=float(centered[0]),within_tissue=float(within[0]),
                               per_group_mae=mae.tolist())
    names=['mae','specificity','within_tissue']
    rivals=[k for k in methods if k not in [candidate,'raw_control_433']]
    best=np.stack([cost[k] for k in rivals])
    strongest=np.stack([best[:,0].min(0),best[:,1].max(0),best[:,2].max(0)])
    def gains(a,b):
        delta=(a-b)*np.array([-1,1,1])[:,None]
        return {name:dict(gain=float(d[0]),ci95=np.quantile(d[1:],[.025,.975]).tolist()) for name,d in zip(names,delta)}
    by_method={k:gains(cost[candidate],v) for k,v in cost.items() if k!=candidate}
    static=values[list(methods).index('calibration_median')]
    performance=targetwise_gain(y,values[list(methods).index(candidate)],static)
    return dict(held_units=n,genes=y.shape[1],outcomes=int(np.isfinite(y).sum()),methods=summaries,
                gain_over_strongest=gains(cost[candidate],strongest),paired_gains=by_method,source_selected_single=baseline,
                genes_beating_calibration_median=performance,
                tissue_counts={str(t):int(sum(labels==t)) for t in np.unique(labels)})


def score(index,out,exclude=(),anchors=False):
    release=index/'organoid_94_gene_effect.npz'
    spec=json.loads((out/'training.json').read_text())
    if digest(release)!=spec['release_sha256']:raise ValueError('Public assay release differs from training split')
    seals={}
    for panel in ('published','all'):
        s=json.loads((out/panel/'seal.json').read_text());seals[panel]=s
        if digest(out/panel/s['file'])!=s['sha256'] or s['training_sha256']!=spec['train_sha256']:
            raise ValueError('Both unchanged forecast panels must exist before scoring')
    with np.load(out/'training.npz') as b:
        held=b['held_models'];groups=b['groups'][axis_map(b['ids'],held)];cal=b['cal_models']
    if set(held)&set(cal) or set(groups)&set(spec['calibration_units']):
        raise ValueError('Overlap in evaluation and calibration')
    if not set(exclude)<=set(held):
        raise ValueError('Unrecognized held-model exclusion')
    mask=~np.isin(held,exclude)
    held,groups=held[mask],groups[mask]
    with np.load(release) as raw:
        genes=raw['symbol'];unique=~pd.Index(genes).duplicated(keep=False)
    y=read_outcome_rows(release,held)[:,unique];genes=genes[unique]
    for panel,s in seals.items():
        with np.load(out/panel/s['file']) as b:
            target=b['genes'];units=b['units'];names=b['methods'];values=b['forecasts'];labels=b['tissue']
        if list(units)!=spec['held_units']:raise ValueError('Held groups differ from freeze')
        candidate='registered_ensemble'
        if anchors:
            p=out/panel
            ar=json.loads((p/'anchor_seal.json').read_text())
            if digest(p/ar['file'])!=ar['sha256']:raise ValueError('Changed anchored forecast')
            extra=[]
            for f in [p/ar['file'],p/'robustness_forecast.npz']:
                with np.load(f) as q:
                    if not np.array_equal(q['genes'],target) or not np.array_equal(q['units'],units):
                        raise ValueError('Different anchored forecast axes')
                    names=np.r_[names,q['methods']]
                    extra.append(q['forecasts'].astype('f4'))
            values=np.concatenate([values,*extra],axis=0)
            candidate='anchor_433_fitted'
        keep=np.isin(units,np.unique(groups))
        units,values,labels=units[keep],values[:,keep],labels[keep]
        actual=patient_means(y[:,axis_map(genes,target)],groups,units)
        ok=np.isfinite(actual).sum(0)>=5
        metrics=summarize(actual[:,ok],names,values[:,:,ok],labels,s['selected_single'],candidate=candidate)
        metrics['forecast_sha256']=s['sha256'];metrics['outcome_sha256']=spec['release_sha256']
        suffix=''
        if exclude:
            key=','.join(sorted(exclude))
            import hashlib
            suffix='_exclude_'+(key if len(exclude)==1 else str(len(exclude))+'_'+hashlib.sha256(key.encode()).hexdigest()[:10])
            metrics['excluded_model_ids']=sorted(exclude)
        if anchors:
            metrics['anchor_forecast_sha256']=ar['sha256'];metrics['retrospective_44']=True
            suffix='_anchor'+suffix
        (out/panel/('scores'+suffix+'.json')).write_text(json.dumps(metrics,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index',type=Path);parser.add_argument('folder',type=Path)
    parser.add_argument('--exclude',action='append',default=[])
    parser.add_argument('--anchors',action='store_true')
    args=parser.parse_args()
    score(args.index,args.folder,args.exclude,args.anchors)
