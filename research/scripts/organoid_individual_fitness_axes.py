"""Measure donor-specific predicted variation after removing shared assay-level components."""
import argparse
import json
from pathlib import Path

import numpy as np

from organoid_fitness_score import patient_means
from organoid_recipient_calibration import read_outcome_rows
from organoid_recipient_calibration_return import eligible
from organoid_specificity_resampling import correlations
from organoid_trplet import digest
from organoid_trplet_score import axis_map


def within_tissue(x,tissue):
    v=x.astype(float,copy=True)
    for t in np.unique(tissue):
        rows=tissue==t;v[rows]-=v[rows].mean(0)
    return v


def fit_axes(development,tissue):
    a=within_tissue(development,tissue)
    a-=a.mean(1,keepdims=True)
    # A thin donor Gram eigendecomposition yields unit-length gene-space directions.
    eig,v=np.linalg.eigh(a@a.T)
    positive=np.flatnonzero(eig>max(eig.max()*1e-10,1e-12))[::-1][:3]
    return (v[:,positive].T@a)/np.sqrt(eig[positive,None])


def axis_residual(values,basis):
    a=values-values.mean(1,keepdims=True)
    return a-(a@basis.T)@basis


def evaluate(y,forecasts,labels,development,dev_tissues,lead):
    if not np.isfinite(y).all() or not np.isfinite(development).all():
        raise ValueError('This covariance diagnostic requires a common complete gene panel')
    n=len(labels);basis=fit_axes(development,dev_tissues)
    a=within_tissue(y,labels)
    bank={name:within_tissue(p,labels) for name,p in forecasts.items()}
    w=np.vstack([np.ones(n),np.random.default_rng(64183).multinomial(n,[1/n]*n,4000)])
    out={}
    for title,k in [('original',None),('remove_donor_mean',0),('remove_donor_mean_and_pc1',1),('remove_donor_mean_and_pc123',3)]:
        actual=a if k is None else axis_residual(a,basis[:k])
        metrics={};work={}
        for name,p in bank.items():
            fitted=p if k is None else axis_residual(p,basis[:k])
            cor=correlations(actual,fitted,labels,w)
            work[name]=cor
            metrics[name]=dict(correlation=float(cor[0]),ci95=np.quantile(cor[1:],[.025,.975]).tolist(),
                               retained_prediction_variation=float((fitted*fitted).sum()/(p*p).sum()))
        for name,c in work.items():
            diff=work[lead]-c
            metrics[name]['lead_minus_method']=[float(diff[0]),*np.quantile(diff[1:],[.025,.975]).tolist()]
        out[title]=dict(methods=metrics,retained_observed_variation=float((actual*actual).sum()/(a*a).sum()))
    return dict(donors=n,genes=y.shape[1],development_donors=len(development),lead=lead,diagnostics=out)


def broad(root,fit,panel):
    with np.load(fit/'training.npz') as b:
        h=b['held_models'];groups=b['groups'][axis_map(b['ids'],h)]
        gy=b['genes'];development=b['train_y'];dev_t=b['tissue'][:len(development)]
    release=root/'source-archives/2026-12-05-broad-nextgen-index/organoid_94_gene_effect.npz'
    with np.load(release) as b:all_genes=b['symbol']
    with np.load(fit/panel/'forecast.npz') as b:
        target=b['genes'];units=b['units'];labels=b['tissue'];vs=b['forecasts'];names=list(b['methods'])
        choices=['offset_centered_patient_mix','without_new_rna']+(['offset_trplet'] if panel=='published' else [])
        methods={k:vs[names.index(k)] for k in choices}
    with np.load(fit/panel/'anchor_forecast.npz') as b:
        if not np.array_equal(b['genes'],target) or not np.array_equal(b['units'],units):raise ValueError('Misaligned anchor')
        methods['anchor_433_fitted']=b['forecasts'][list(b['methods']).index('anchor_433_fitted')]
    ids=h[axis_map(groups,units)];keep=ids!='ACH-003330'
    y=read_outcome_rows(release,ids[keep])[:,axis_map(all_genes,target)]
    return evaluate(y,{k:p[keep] for k,p in methods.items()},labels[keep],development[:,axis_map(gy,target)],dev_t,'anchor_433_fitted')


def sanger(root,fit):
    native=root/'analyses/2026-11-30-organoid-fitness'
    with np.load(fit/'sanger_return_components_forecast.npz') as b:
        ids,donors,t,genes,names,values=(b[k] for k in ('ids','patients','tissue','genes','methods','values'))
    with np.load(native/'org_inputs.npz') as b:
        sid,patient,held,st,g,bpanel,y=(b[k] for k in ('ids','patient','held','tissue','genes','panel','y'))
    keep,_=eligible(root,sid,patient,held,fit)
    dev=~held & keep;d=np.unique(patient[dev]);u=np.unique(donors)
    truth=np.load(native/'org_truth.npy')[np.ix_(axis_map(sid[held],ids),axis_map(np.delete(g,bpanel),genes))]
    ydev=patient_means(y[keep[~held]][:,axis_map(g,genes)],patient[dev],d)
    td=np.array([st[patient==i][0] for i in d]);tu=np.array([t[donors==i][0] for i in u])
    methods={k:patient_means(values[list(names).index(k)],donors,u) for k in
             ['equal_weight_return','equal_raw_centered_patient_mix','variance_adaptive_stack','equal_without_new_rna']}
    return evaluate(patient_means(truth,donors,u),methods,tu,ydev,td,'equal_weight_return')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('root',type=Path);a.add_argument('out',type=Path)
    args=a.parse_args();fit=args.root/'analyses/2026-12-05-organoid-recipient-current36'
    hashes={}
    for panel in ['published','all']:
        for name in ['seal.json','anchor_seal.json']:
            rec=json.loads((fit/panel/name).read_text());source=fit/panel/rec['file']
            actual=digest(source)
            if actual!=rec['sha256']:raise ValueError('Changed Broad forecast')
            hashes[panel+'/'+rec['file']]=actual
    sq=fit/'sanger_return_components_forecast.npz';hashes[sq.name]=digest(sq)
    if hashes[sq.name]!=json.loads((fit/'sanger_return_components_seal.json').read_text())['forecast_sha256']:
        raise ValueError('Changed Sanger forecast')
    report={'broad_'+p:broad(args.root,fit,p) for p in ['published','all']}
    report['sanger']=sanger(args.root,fit)
    report['frozen_forecast_sha256']=hashes
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
