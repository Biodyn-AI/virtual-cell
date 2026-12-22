"""Score RNA-independent L200 patient identity after matching tissue, library and assay severity."""
import argparse
import itertools
import json
from math import factorial,prod
from pathlib import Path
import numpy as np
import pandas as pd
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from pancrispr_second import STUDY, PRIMARY


def error_matrices(y,p,affine_reference=None):
    if y.shape!=p.shape:raise ValueError('Forecast and outcome axes differ')
    n=len(y);raw=np.empty((n,n));norm=np.empty_like(raw)
    for i,observed in enumerate(y):
        keep=np.isfinite(observed);v=observed[keep];candidate=p[:,keep]
        if keep.sum()<2 or not np.isfinite(candidate).all():raise ValueError('Too few shared measurements')
        sy=v.std();sp=candidate.std(1,keepdims=True)
        if sy==0 or (sp==0).any():raise ValueError('Cannot scale a constant across-gene profile')
        raw[i]=np.abs(v-candidate).mean(1)
        scaled=(candidate-candidate.mean(1,keepdims=True))/sp
        if affine_reference is not None:
            reference=affine_reference[keep].astype(float)
            reference=(reference-reference.mean())/reference.std()
            # Every positive affine transform has the same standardized profile.
            # Verify that identity before avoiding differences caused by float32 storage.
            np.testing.assert_allclose(scaled,np.broadcast_to(reference,scaled.shape),rtol=0,atol=3e-6)
            scaled=reference[None,:]
        norm[i]=np.abs((v-v.mean())/sy-scaled).mean(1)
    return raw,norm


def evaluate_assignment(errors,labels):
    labels=np.array(labels);strata=[np.flatnonzero(labels==t) for t in np.unique(labels)];groups=[s for s in strata if len(s)>1]; n=sum(map(len,groups))
    if n==0:return dict(patients=0,singletons=len(labels),p_one_sided=None)
    e=errors.astype(float);matched=sum(e[g,g].sum() for g in groups);wrong=sum((e[np.ix_(g,g)].sum()-e[g,g].sum())/(len(g)-1) for g in groups)
    possibilities=prod(factorial(len(g)) for g in groups);tol=1e-12*n
    if possibilities<=50000:
        marginal=[[e[g,perm].sum() for perm in itertools.permutations(g)] for g in groups]
        null=np.fromiter((sum(v) for v in itertools.product(*marginal)),dtype=float,count=possibilities);pv=(null<=matched+tol).mean();draws=len(null);exact=True
    else:
        rng=np.random.default_rng(51511927);null=np.zeros(9999)
        for g in groups:
            order=np.argsort(rng.random((len(null),len(g))),axis=1);null+=e[g,g[order]].sum(1)
        pv=(1+np.sum(null<=matched+tol))/(len(null)+1);draws=len(null);exact=False
    return dict(patients=n,singletons=len(labels)-n,groups={str(labels[g[0]]):len(g) for g in groups},matched_error=float(matched/n),
                expected_wrong_error=float(wrong/n),gain=float((wrong-matched)/n),p_one_sided=float(pv),assignments=draws,exact=exact)


def score(study,actual_file,allowed_genes,outcome_key,ids_key,genes_key):
    with np.load(study/'project_all.npz') as b,np.load(actual_file) as a:
        genes=b['genes'][np.isin(b['genes'],allowed_genes)];compare=b['forecasts'];names=b['names'];ids=b['ids'];y=a[outcome_key][np.ix_(axis_map(a[ids_key],ids),axis_map(a[genes_key],genes))];col=axis_map(b['genes'],genes)
    roster=pd.read_csv(study/'roster.csv').set_index('ScreenID').loc[ids].fillna('Unknown')
    label={}
    for keys in [('OncotreeLineage','Library'),('OncotreeLineage','Library','CellFormat')]:
        label['+'.join(keys)]=roster[list(keys)].astype(str).agg(' / '.join,axis=1).to_numpy()
    results={}
    for method in ('project','median','severity','ridge_100','top_10'):
        reference=compare[list(names).index('median')][0,col] if method=='severity' else None
        raw,normalized=error_matrices(y.astype(float),compare[list(names).index(method)][:,col].astype(float),reference)
        results[method]={k:{metric:evaluate_assignment(values,groups) for metric,values in [('raw',raw),('standardized',normalized)]} for k,groups in label.items()}
    report=dict(project_sha256=digest(study/'project_all.npz'),outcome_sha256=digest(actual_file),genes=len(genes),all_patients=len(ids),methods=results)
    (study/'patient_attribution.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('outcomes',type=Path);p.add_argument('common_gene_npz',type=Path)
    p.add_argument('--outcome-key',default='observed');p.add_argument('--ids-key',default='ids');p.add_argument('--genes-key',default='genes');args=p.parse_args()
    with np.load(args.common_gene_npz) as panel:common=panel['genes']
    score(args.study,args.outcomes,common,args.outcome_key,args.ids_key,args.genes_key)
