"""Study 847. Secondary fixed error allocation, only after the group passes 844.

Use the same nine positional arguments as scripts.systems_polysome_crosscheck.
Print JSON to standard output. No fit, score selection, file write or acquisition.
"""
import json
from pathlib import Path
import sys

import numpy as np

from scripts import systems_polysome_crosscheck as audit


PLAN = '7fe46a892a11f3e1c4658253ea4e8e89d440802f4c4a0d696763a88b7d04f095'
CHECKER = '77f9000fa10955c5830a6ffd6ba961b67540d7ffc5e2fed2918f458fb29589ae'
MODELS = (audit.NOMINEE,'zero','coupled_count')
METRICS = ('polysome_mae','input_mae','redistribution_mae','allocated_input',
           'allocated_redistribution','cancellation','input_minus_redistribution')
DRAWS = 65536


def terms(u,v):
    """Average each error's marginal absolute loss over the two possible entry orders."""
    audit.require(u.shape==v.shape and np.isfinite(u).all() and np.isfinite(v).all(),'error components')
    a,b,c = abs(u),abs(v),abs(u+v)
    first,second = (a+c-b)/2,(b+c-a)/2
    audit.require(min(first.min(),second.min())>=-2e-11,'negative allocation')
    audit.close(first+second,c,'allocated total')
    audit.close(first-second,a-b,'difference identity')
    return np.stack((c,a,b,first,second,a+b-c,first-second),axis=-1)


def summary(values):
    point = float(values[0]) if np.isfinite(values[0]) else None
    low,high = None,None
    if point is not None and np.isfinite(values[1:]).all():
        low,high = map(float,np.percentile(values[1:],[.625,99.375]))
    return dict(estimate=point,lower=low,upper=high)


def describe(matrix,shares=False):
    out = {k:summary(v) for k,v in zip(METRICS,matrix.T,strict=True)}
    if shares:
        for i,k in enumerate(('input_share','redistribution_share'),3):
            ratio = np.full(len(matrix),np.nan)
            np.divide(matrix[:,i],matrix[:,0],out=ratio,where=matrix[:,0]>0)
            out[k] = summary(ratio)
    return out


def panel(raw,p,labels,saved,chrom,q,draws=DRAWS):
    groups = audit.folds(chrom)
    total,poly = [audit.complement(audit.change(raw[:,:,i],groups,q)) for i in (0,1)]
    order,counts = np.unique(chrom,return_counts=True)
    audit.require(list(order)==saved['chromosomes'] and not p[:,:,labels.index('zero')].any(),'panel axes')
    anchor = p[:,:,labels.index('coupling_off')]
    registered = np.asarray(saved['rotation_sums'])
    rng = np.random.default_rng(847)
    sample = rng.multinomial(len(order),np.full(len(order),1./len(order)),size=draws)
    weights = np.vstack((np.ones(len(order)),sample))
    denominator = (weights@counts)[:,None]
    trials = {}
    for model in MODELS:
        i = labels.index(model)
        prediction = p[:,:,i]
        # The same transported proxy is assigned to both fitted models by convention.
        base = np.zeros_like(anchor) if model=='zero' else anchor
        values = terms(base-total,(prediction-base)-(poly-total))
        audit.close(values[:,:,0],abs(prediction-poly),'pointwise loss')
        by_chrom = np.stack([values[chrom==c].sum(0) for c in order])
        audit.close(by_chrom[:,:,0].T,registered[:,:,i],model+' rotation sums')
        trials[model] = (weights@by_chrom.mean(1))/denominator
        audit.close(trials[model][0,0],saved['mae'][model],model+' polysome MAE')
    return dict(genes=len(raw),indices=raw.shape[-1],chromosomes=len(order),q=q,
                models={k:describe(v,True) for k,v in trials.items()},
                rival_minus_nominee={k:describe(trials[k]-trials[audit.NOMINEE]) for k in MODELS[1:]})


def run(group,rawroot,forecastroot,output,lockpath,lockpin,acquisition,forecast,scores):
    audit.require(group in audit.SITES and audit.sha(Path(audit.__file__))==CHECKER
                  and audit.sha(audit.REPO/'docs/repeat_systems_polysome_allocation_plan.md')==PLAN,'protocol')
    root,predictions,destination = [Path(path)/group for path in (rawroot,forecastroot,output)]
    specs = audit.registration(group,Path(lockpath),lockpin)
    released = audit.document(root/'issued.json',acquisition)
    issued = audit.document(predictions/'issued.json',forecast)
    report = audit.document(destination/'scores.json',scores)
    audit.require(all(x['group']==group and x['lock']==lockpin and x['study']==study
                      for x,study in ((released,838),(issued,840),(report,841)))
                  and released['synthetic'] is issued['synthetic'] is False
                  and issued['acquisition']==acquisition==report['acquisition']
                  and issued['labels']==report['labels'] and report['forecasts']==forecast
                  and issued['nominee']==audit.NOMINEE==report['nominee']
                  and set(report['panels'])==audit.panel_keys(group),'authenticated receipts')
    labels = issued['labels']
    names,_,_ = audit.roster(labels)
    audit.require(names==report['names'],'ordered score columns')
    audit.sources(group,lockpin,specs,released['sources'])
    raw,p,chrom = audit.load_members(group,root,predictions,released,issued)
    panels = {}
    for (site,q),x in p.items():
        key = f'{site}_polysome_{q}'
        panels[key] = panel(raw[site],x,labels,report['panels'][key],chrom,q)
        audit.require(audit.sha(predictions/(key+'.npy'))==issued['files'][key+'.npy'],'changed forecasts')
    return dict(study=847,group=group,lock=lockpin,acquisition=acquisition,forecasts=forecast,scores=scores,
                plan=PLAN,checker=CHECKER,anchor='coupling_off',nominee=audit.NOMINEE,draws=DRAWS,seed=847,
                conditional_coverage=.9875,panels=panels)


if __name__=='__main__':
    print(json.dumps(run(*sys.argv[1:]),sort_keys=True,indent=2,allow_nan=False))
