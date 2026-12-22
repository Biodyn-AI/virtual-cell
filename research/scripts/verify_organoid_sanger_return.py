"""Recompute the Sanger return metrics independently from its historical measured scores."""
import argparse
import json
from pathlib import Path

import numpy as np

from organoid_specificity_resampling import correlations
from organoid_trplet import digest


def verify(studies,dest):
    fit=studies/'2026-12-05-organoid-recipient-current36'
    src=studies/'2026-11-30-organoid-fitness'
    bank=fit/'sanger_return_components_forecast.npz'
    if digest(bank)!=json.loads((fit/'sanger_return_components_seal.json').read_text())['forecast_sha256']:
        raise ValueError('Return forecast changed')
    score=json.loads((fit/'sanger_return_components_scores.json').read_text())
    with np.load(bank) as b:
        m,genes,names,yp=b['ids'],b['genes'],b['methods'],b['values']
    with np.load(src/'org_inputs.npz') as b:
        held=np.flatnonzero(b['held'])
        rows=[list(b['ids'][held]).index(key) for key in m]
        patients=b['patient'][held[rows]];tissue=b['tissue'][held[rows]]
        all_genes=np.delete(b['genes'],b['panel'])
    columns={name:i for i,name in enumerate(all_genes)}
    truth=np.load(src/'org_truth.npy')[np.ix_(rows,[columns[n] for n in genes])]
    parents=np.unique(patients)
    # This is an independent indexed average over all wells for each Sanger donor.
    groups=np.array([(patients==p)/(patients==p).sum() for p in parents])
    expected=groups@truth
    labels=np.array([tissue[np.flatnonzero(patients==p)[0]] for p in parents])
    if not np.isfinite(expected).all():raise ValueError('Missing phenotype on matched panel')
    n=len(expected);rng=np.random.default_rng(952167);draws=2000
    indices=rng.integers(0,n,size=(draws,n))
    weights=np.vstack([np.ones(n),*[np.bincount(v,minlength=n) for v in indices]])
    point_error=0.;metrics={}
    for name,p in zip(names,yp):
        name='calibration_median' if name=='median' else name
        pred=groups@p
        absolute=abs(expected-pred).mean(1)
        vals=np.stack([weights@absolute/n,correlations(expected,pred,np.zeros(n),weights),
                       correlations(expected,pred,labels,weights)])
        incumbent=[score['methods'][name][k] for k in ('mae','specificity','within_tissue')]
        point_error=max(point_error,float(abs(vals[:,0]-incumbent).max()))
        metrics[name]=vals
    candidate=metrics.pop('equal_weight_return')
    competitors=np.stack(list(metrics.values()))
    strongest=np.stack([competitors[:,0].min(0),competitors[:,1].max(0),competitors[:,2].max(0)])
    gain=(candidate-strongest)*np.array([-1,1,1])[:,None]
    for i,k in enumerate(['mae','specificity','within_tissue']):
        np.testing.assert_allclose(gain[i,0],score['gain_over_strongest'][k]['gain'],atol=1e-8,rtol=0)
    if point_error>1e-7:raise ValueError('Individual method results differ '+str(point_error))
    proof=dict(forecast_sha256=digest(bank),truth_sha256=digest(src/'org_truth.npy'),genes=len(genes),
               donors=n,methods=len(names),point_estimates=len(names)*3,max_abs_error=point_error,
               independent_bootstrap_draws=draws,independent_bootstrap_seed=952167,
               strongest_gains={k:dict(value=float(v[0]),ci95=np.quantile(v[1:],[.025,.975]).tolist())
                                for k,v in zip(['mae','specificity','within_tissue'],gain)})
    dest.write_text(json.dumps(proof,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('studies',type=Path);a.add_argument('output',type=Path)
    args=a.parse_args();verify(args.studies,args.output)
