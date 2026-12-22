"""Stress-test the unmodified paired estimator at 95% and 90% landmark coverage."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from pancrispr_paired_library_census import STUDY
from pancrispr_paired_model import adapted_forecasts


def order_source(x,y):
    def standardize(m):
        x=np.where(np.isfinite(m),m,np.nanmean(m,axis=0)).astype('f4')
        return (x-x.mean(0))/np.maximum(x.std(0),.0001)
    cor=standardize(x).T@standardize(y)/len(x)
    return np.argsort(-np.abs(cor).mean(1),kind='stable')


def masks(common,informative):
    if len(common)<182:raise ValueError('Insufficient universally observed pilots')
    rng=np.random.default_rng(411760);all_masks={'common185':common}
    for i in range(8):
        order=rng.permutation(common)
        for k in (182,173):all_masks[f'random_{k}_{i}']=order[:k]
    top=informative[np.isin(informative,common)]
    for k in (182,173):all_masks[f'informative_deleted_{k}']=top[-k:]
    return all_masks


def evaluate(root):
    d=root/'analyses'/STUDY;pack=d/'portable';log=json.loads((d/'scores.json').read_text());lock=json.loads((pack/'paired_parameters.json').read_text());patients=log['patients']
    if digest(d/'held.npz')!=log['held_sha256'] or any(digest(pack/f)!=h for f,h in lock['sources'].items()):raise ValueError('Study or deployed weights changed')
    with np.load(pack/'admitted_train.npz') as z,np.load(pack/'route_parameters.npz') as r,np.load(pack/'query_mix.npz') as m:
        u={k:z[k] for k in z.files};rule={k:r[k] for k in r.files};mix={k:m[k] for k in m.files}
    with np.load(d/'inputs.npz') as z,np.load(d/'held.npz') as h:
        ids=z['ids'];labels=z['library'];source=z['fitness'];obs=h['observed'];pilots=z['pilot'];np.testing.assert_array_equal(ids,h['ids']);use=axis_map(rule['genes'],h['genes'])
    roster=pd.read_csv(d/'roster.csv').set_index('ScreenID').loc[ids]
    ix=np.array([[np.flatnonzero((roster.PatientID==p)&(roster.Library==l)).item() for p in patients] for l in ('Avana','Humagne-CD')]);common_obs=np.isfinite(obs[ix]).all(0)
    admitted=u['noncontrol'];important=order_source(u['x'][admitted],u['y'][admitted][:,use]);common=np.flatnonzero(np.isfinite(source).all(0));panels=masks(common,important)
    losses={}
    for name,panel in panels.items():
        q=np.full_like(source,np.nan);q[:,panel]=source[:,panel]
        if not (np.isfinite(q).sum(1)==len(panel)).all():raise ValueError('Unmatched panel size')
        comp=adapted_forecasts(u,q,labels,True,mix)[0];basis=np.stack([comp[k] for k in rule['components']]);w=rule['weights'][rule['bins']]
        learned=np.einsum('gm,mig->ig',w,basis).astype('f4');fixed=comp['source_project_both_shifts']
        loss=np.stack([np.nanmean(np.where(common_obs[None,:,:],np.abs(v[:,use][ix]-obs[ix]),np.nan),axis=2) for v in (learned,fixed)])
        losses[name]=loss;print(name,flush=True)
    methods=log['methods'];previous=np.asarray(log['per_patient_mae']);original=previous[[methods.index(k) for k in ('control_fitted','project__both_shifts')]]
    aggregate={'native':original,'common185':losses['common185']}
    for k in (182,173):
        aggregate[f'random_{k}']=np.mean([losses[f'random_{k}_{j}'] for j in range(8)],axis=0)
        aggregate[f'informative_deleted_{k}']=losses[f'informative_deleted_{k}']
    draws=np.random.default_rng(411761).integers(0,len(patients),(10000,len(patients)));summary={};native=(original[0,1]+original[1,0])/2
    def estimate(v):return dict(mean=float(v.mean()),ci95=np.quantile(v[draws].mean(1),[.025,.975]).tolist())
    for label,metric in aggregate.items():
        a,b=metric;route=(a[1]+b[0])/2;diff=(a[0]-b[0])-(a[1]-b[1]);alt=metric.mean(1);bs=alt[:,draws].mean(2).min(0)-route[draws].mean(1)
        summary[label]=dict(learned=float(a.mean()),fixed=float(b.mean()),routed=estimate(route),change_from_native=estimate(route-native),
                            interaction=estimate(diff),positive=int((diff>0).sum()),gain_over_best_uniform=float(alt.mean(1).min()-route.mean()),gain_reselected_ci95=np.quantile(bs,[.025,.975]).tolist())
    out=dict(registered_plan_sha256=digest(Path(__file__).resolve().parents[1]/'docs/pancrispr_paired_coverage_plan.md'),patients=patients,stages=summary,
             retained_pilots={k:pilots[ix].tolist() for k,ix in panels.items()},per_patient_losses={k:v.tolist() for k,v in losses.items()},source_only_donors=int(admitted.sum()),
             source_information_order=pilots[important].tolist(),held_sha256=log['held_sha256'])
    (d/'coverage_sensitivity.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    with threadpool_limits(3):evaluate(p.parse_args().root)
