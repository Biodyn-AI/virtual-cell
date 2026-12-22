"""Evaluate fixed fitness predictions with paired uncertainty across whole tissues."""
import argparse
import json
from pathlib import Path

import numpy as np

from fitness_transfer_v2 import centered_corr


def scores_and_resamples(y,p,tissues,weights):
    """Sufficient statistics permit exact re-centering for every tissue bootstrap."""
    groups=sorted(set(tissues))
    counts=np.array([sum(tissues==g) for g in groups])
    n=weights@counts
    reductions=[[],[],[],[],[],[]]
    for g in groups:
        m=tissues==g
        a,b=y[m],p[m]
        for container,value in zip(reductions,(np.abs(a-b).sum(),(a*b).sum(),(a*a).sum(),(b*b).sum(),a.sum(0),b.sum(0))):
            container.append(value)
    err,dot,sqy,sqp,sy,sp=map(np.asarray,reductions)
    def centered(values,first,second):
        return weights@values - np.einsum('bi,ij,bj->b',weights,first@second.T,weights)/n
    numerator=centered(dot,sy,sp)
    denom=np.sqrt(np.maximum(centered(sqy,sy,sy),0)*np.maximum(centered(sqp,sp,sp),0))
    # Static predictions have exactly zero between-line variance.
    correlation=np.zeros(len(weights))
    if np.any(p!=p[0]):
        np.divide(numerator,denom,out=correlation,where=denom>1e-6)
    return weights@err/(n*y.shape[1]),correlation


def report_bank(path,inputs,y,seed=231130):
    with np.load(path) as bank:
        names=bank['methods'].tolist()
        genes=bank['genes'];cells=bank['cells']
        if not np.array_equal(genes,inputs['genes']) or not np.array_equal(cells,inputs['cells'][~inputs['development']]):
            raise ValueError('Gene or cell labels differ from frozen order')
        predictions=bank['predictions']
    if not np.isfinite(predictions).all() or predictions.shape[1:]!=y.shape:
        raise ValueError("Incomplete held forecast")
    tissues=inputs['tissues'][~inputs['development']]
    groups=sorted(set(tissues)); ng=len(groups)
    weights=np.random.default_rng(seed).multinomial(ng,[1/ng]*ng,4000)
    weights=np.vstack([np.ones(ng),weights])
    report={}
    for panel,mask in (('all',np.ones(len(genes),bool)),('metabolic',inputs['metabolic']),('enzyme_rules',inputs['enzyme_mask'])):
        truth=np.ascontiguousarray(y[:,mask],dtype=float)
        errors=[];corrs=[];per_method={}
        for name,a in zip(names,predictions):
            p=np.ascontiguousarray(a[:,mask],dtype=float)
            errs,cs=scores_and_resamples(truth,p,tissues,weights)
            actual=centered_corr(truth,p) if np.any(p!=p[0]) else 0.
            if not np.isclose(cs[0],actual,atol=1e-7):
                raise ValueError("Bootstrap specificity differs from direct computation")
            errors.append(errs);corrs.append(cs)
            per_method[name]=dict(mae=float(errs[0]),cell_specific_correlation=float(cs[0]),
                tissue_mae={t:float(np.abs(p[tissues==t]-truth[tissues==t]).mean()) for t in groups})
        i=names.index('structured_stack')
        others=np.arange(len(names))!=i
        errors=np.array(errors);corrs=np.array(corrs)
        e=errors[others].min(0)-errors[i]
        c=corrs[i]-corrs[others].max(0)
        a=names.index('empirical_stack')
        ablation=errors[a]-errors[i]
        def interval(values):
            return dict(point=float(values[0]),tissue_bootstrap_95=np.quantile(values[1:],[.025,.975]).tolist())
        report[panel]=dict(genes=int(mask.sum()),cells=len(cells),methods=per_method,
            strongest_alternative_mae=np.array(names)[others][np.argmin(errors[others,0])],
            strongest_alternative_specificity=np.array(names)[others][np.argmax(corrs[others,0])],
            mae_advantage_over_best=interval(e),specificity_advantage_over_best=interval(c),
            enzyme_feature_mae_gain=interval(ablation))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path)
    folder=p.parse_args().folder
    y=np.load(folder/'held.npy')
    with np.load(folder/'inputs.npz') as inputs:
        report={regime:report_bank(folder/(regime+'.npz'),inputs,y) for regime in ('rna','paired')}
    (folder/'scores.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
