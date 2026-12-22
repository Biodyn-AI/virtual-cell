"""Evaluate the sealed organoid forecasts against deposited measurements on a shared target panel."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from organoid_fitness_published import BROAD, member
from organoid_fitness_score import patient_means, statistics


def rank_corr(x, y, axis):
    a=rankdata(x,axis=axis)
    b=rankdata(y,axis=axis)
    a-=a.mean(axis=axis,keepdims=True)
    b-=b.mean(axis=axis,keepdims=True)
    denom=np.sqrt((a*a).sum(axis=axis)*(b*b).sum(axis=axis))
    return np.divide((a*b).sum(axis=axis),denom,out=np.zeros_like(denom),where=denom>0)


def evaluate(truth, forecasts, groups, resamples=4000):
    units=sorted(set(groups))
    y=patient_means(truth,groups,units)
    if not np.isfinite(y).all(): raise ValueError('Incomplete common panel')
    n=len(units)
    weights=np.vstack([np.ones(n),np.random.default_rng(9131).multinomial(n,[1/n]*n,resamples)])
    scores,errors,specificity={},{},{}
    for name,raw in forecasts.items():
        p=patient_means(raw,groups,units)
        err,c=statistics(y,p,weights,[np.arange(y.shape[1])])
        within=rank_corr(y,p,axis=1)
        per_gene=rank_corr(y,p,axis=0)
        scores[name]=dict(mae=float(err[0]),specificity=float(c[0]),target_spearman_median=float(np.median(per_gene)),
                          within_patient_spearman_median=float(np.median(within)),target_spearman=per_gene.tolist())
        errors[name]=err;specificity[name]=c
    report=dict(models=len(truth),groups=n,genes=y.shape[1],methods=scores)
    for name in ['registered_organoid','organoid_plus_published']:
        if name not in forecasts:continue
        rival=[key for key in forecasts if key!=name]
        diff_e=np.min([errors[key] for key in rival],axis=0)-errors[name]
        diff_c=specificity[name]-np.max([specificity[key] for key in rival],axis=0)
        report[name+'_gain_vs_strongest']=dict(mae=[float(diff_e[0]),*np.quantile(diff_e[1:],[.025,.975])],
                                             specificity=[float(diff_c[0]),*np.quantile(diff_c[1:],[.025,.975])])
    return report


def score(folder, data_dir, source, seal):
    for name,digest in json.loads(seal.read_text()).items():
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=digest:raise ValueError('Changed freeze '+name)
    with np.load(folder/'locked.npz') as b, np.load(data_dir/'org_inputs.npz') as inputs:
        genes=b['genes'];split=len(b['sg_ids']);br=b['br_ids'];known=b['br_known']
        panel=np.ones(len(inputs['genes']),bool);panel[inputs['panel']]=False
        cols=[inputs['genes'][panel].tolist().index(g) for g in genes]
        rows=[inputs['ids'][inputs['held']].tolist().index(s) for s in b['sg_ids']]
        sy=np.load(data_dir/'org_truth.npy')[rows][:,cols]
        with zipfile.ZipFile(source/'validation.zip') as z:
            tab=pd.read_csv(z.open(member(z,BROAD+'analysis_results/predictions_outcomes_long.csv')))
        by=tab.pivot(index='ModelID',columns='gene_symbol',values='observed_gene_effect').loc[br,genes].to_numpy()
        methods=dict(zip(b['methods'],b['predictions']))
        official=tab.pivot(index='ModelID',columns='gene_symbol',values='prediction').loc[br,genes].to_numpy()
        np.testing.assert_allclose(official, methods['published_2d'][split:],atol=1e-6)
        scopes=[('sanger_shared',sy,b['sg_group'],slice(0,split),np.ones(split,bool)),
                ('broad_new',by,b['br_group'],slice(split,None),np.ones(len(by),bool)),
                ('broad_known_donor',by,b['br_group'],slice(split,None),known)]
        report={'genes':genes.tolist()}
        for label,truth,groups,sl,mask in scopes:
            report[label]=evaluate(truth[mask],{k:v[sl][mask] for k,v in methods.items()},groups[mask])
    (folder/'published_scores.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for field in ['folder','org_folder','source','seal']:ap.add_argument(field,type=Path)
    a=ap.parse_args()
    score(a.folder,a.org_folder,a.source,a.seal)
