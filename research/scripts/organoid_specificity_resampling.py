"""Measure uncertainty in between-patient and within-tissue fitness correlations."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from organoid_genome_by_patient import axis, gene_set
from organoid_tissue_response import FIGURE_GENES


def correlations(y,p,tissue,weights):
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('This resampling calculation requires matching complete observations')
    totals=np.zeros((3,len(weights)))
    for group in np.unique(tissue):
        sel=tissue==group
        a=y[sel];b=p[sel];w=weights[:,sel];count=w.sum(1)
        for k,(left,right) in enumerate(((a,b),(a,a),(b,b))):
            products=left@right.T
            correction=np.sum((w@products)*w,axis=1)
            totals[k]+=w@np.diag(products)-np.divide(correction,count,out=np.zeros_like(correction),where=count>0)
    denom=np.sqrt(np.maximum(0,totals[1])*np.maximum(0,totals[2]))
    return np.divide(totals[0],denom,out=np.zeros_like(denom),where=denom>1e-8)


def compare(analyses,source,release,output,summary_file=None,exclude_models=()):
    organ=analyses/'2026-12-05-organoid-genome-by-patient'
    pub=analyses/'2026-12-05-organoid-trplet'
    summary_path=summary_file or organ/'genome_by_patient_scores.json'
    summary=json.loads(summary_path.read_text())['panels']['published_unexposed_44']
    with np.load(analyses/'2026-11-30-organoid-published/bridge.npz') as z:cohort=z['br_ids']
    exposed=set(json.loads((pub/'coverage.json').read_text())['identified_source_exposure'])
    ids=[n for n in cohort if n not in exposed and n not in exclude_models]
    with np.load(organ/'axes.npz') as z:
        current_ids=z['ids'];tissue=z['tissues'][axis(current_ids,ids)];genes=z['genes']
        possible=set(genes[z['eligible']])-set(FIGURE_GENES)
    possible-=set(pd.read_csv(source/'minipool_candidate_classes.csv',usecols=['gene']).gene)
    with np.load(release) as z:
        possible&=gene_set(z['symbol'])
        raw_names=z['symbol'];raw=z['gene_effect'][axis(z['model'],ids)]
    for f in ('all_predictions.npz','scrubbed/all_predictions.npz','equal_training_predictions.npz','historical_same_model.npz'):
        with np.load(pub/f) as z:possible&=set(z['genes'])
    manuscript=pd.read_csv(source/'organoids_vs_2d_gene_dependency_tests_full.csv')
    manuscript.index=[re.sub(r' \([0-9]+\)$','',v) for v in manuscript.Dependency]
    manuscript=manuscript.loc[~manuscript.index.duplicated(keep=False)]
    with np.load(release.parent/'control_433_gene_mean.npz') as ctl:
        possible&=set(ctl['symbol'][np.isfinite(ctl['mean'])])
    possible&=set(manuscript.index[np.isfinite(manuscript.AdherentMean)])
    candidate=[n for n in genes if n in possible]
    actual=raw[:,axis(raw_names,candidate)]
    good=np.isfinite(actual).sum(0)>=5
    chosen=np.asarray(candidate)[good].tolist()
    actual=actual[:,good]
    if not np.isfinite(actual).all() or len(chosen)!=summary['genes']:
        raise ValueError('Reproduce the exact complete primary panel before running the uncertainty analysis')
    methods={}
    for n in ['centered_patient_mix','november_transport','half_centered','broad_ridge_4.0','broad_ridge_1.0']:
        with np.load(organ/(n+'.npz')) as z:
            methods[n]=z['fitness'][np.ix_(axis(current_ids,ids),axis(genes,chosen))]
    for n,f in [('trplet','all_predictions.npz'),('trplet_source_clean_refit','scrubbed/all_predictions.npz')]:
        with np.load(pub/f) as z:
            methods[n]=z['p'][np.ix_(axis(z['ids'],ids),axis(z['genes'],chosen))]
    rng=np.random.default_rng(413)
    counts=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),4000)
    strata=np.zeros_like(counts)
    for t in np.unique(tissue):
        cols=np.flatnonzero(tissue==t)
        strata[:,cols]=rng.multinomial(len(cols),np.full(len(cols),1/len(cols)),len(strata))
    summary2={}
    for mode,groups,weights in [('specificity',np.zeros(len(ids)),counts),('within_tissue',tissue,strata)]:
        w=np.vstack([np.ones(len(ids)),weights])
        performance={n:correlations(actual,v.astype(float),groups,w) for n,v in methods.items()}
        for n,s in performance.items():
            if abs(s[0]-summary['methods'][n][mode])>1e-8:raise ValueError('Point estimate changed')
        centered=performance['centered_patient_mix']
        entry={}
        for n,s in performance.items():
            d=centered-s
            entry[n]={'model_minus_comparator':float(d[0]),'paired_95':np.quantile(d[1:],[.025,.975]).tolist(),
                      'comparator_estimate':float(s[0]),'estimate_95':np.quantile(s[1:],[.025,.975]).tolist()}
        summary2[mode]=entry
    output.write_text(json.dumps(summary2,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('analyses','source','release','output'):parser.add_argument(key,type=Path)
    parser.add_argument('--summary',type=Path)
    parser.add_argument('--exclude-models',nargs='*',default=[])
    args=parser.parse_args()
    compare(args.analyses,args.source,args.release,args.output,args.summary,args.exclude_models)
