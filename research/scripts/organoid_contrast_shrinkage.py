"""Retrospective test of whether a single source-fitted shrinkage explains tissue-transfer gains."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from organoid_fitness_assay import ridge_rna
from organoid_fitness_deviations import patient_means
from organoid_tissue_response_score import checked, contrast_stats


def scale(x,y):
    mask=np.abs(x)>1e-12
    if not mask.any():return 0.
    weights=np.abs(x[mask]);ratios=y[mask]/x[mask]
    order=np.argsort(ratios)
    return float(np.clip(ratios[order[np.searchsorted(np.cumsum(weights[order]),weights.sum()/2)]],0,1))


def evaluate(folder,predictions,source,seal):
    with np.load(folder/'priors.npz',allow_pickle=False) as d:
        y,t,pts=(d[k] for k in ('oy','ot','org_patients'))
        r=ridge_rna(d['lx'],d['ly'],d['ox'],[4.])[4.]
        eligible=d['eligible']; genes=d['genes'][eligible]
    grouped={}
    for s in np.unique(t):
        k=t==s
        if len(np.unique(pts[k]))>=3:
            grouped[s]=(patient_means(r[k][:,eligible],pts[k]).mean(0),patient_means(y[k][:,eligible],pts[k]).mean(0))
    pairs=list(combinations(grouped.values(),2))
    dev_x=np.concatenate([a[0]-b[0] for a,b in pairs])
    dev_y=np.concatenate([a[1]-b[1] for a,b in pairs])
    fitted_scale=scale(dev_x,dev_y)
    with checked(predictions,'tissue',seal) as b:
        names=b['methods'].tolist()
        mean=b['mean'][:,:,eligible]; pred=mean[:,1]-mean[:,0]
        assert np.array_equal(genes,b['genes'][eligible])
        ridge=pred[names.index('broad_ridge_4.0')]
        values={n:p for n,p in zip(names,pred)}
    for w in [.25,.5,.75]:values[f'fixed_ridge_x{w}']=ridge*w
    values['source_mae_scaled_ridge']=ridge*fitted_scale
    tab=pd.read_csv(source/'next_gen_dependency_lineage_tests.csv')
    tab['gene']=tab.Dependency.str.replace(r' \([0-9]+\)$','',regex=True)
    by=tab.pivot(index='gene',columns='OncotreeLineage',values='Ingroup Mean').reindex(genes)
    y=(by.Pancreas-by.Breast).to_numpy();ok=np.isfinite(y)
    stats={k:contrast_stats(y[ok],v[ok]) for k,v in values.items()}
    return dict(source_scale=fitted_scale,tissues=list(grouped),source_pairs=len(pairs),eligible=int(ok.sum()),methods=stats)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ['folder','predictions','source','seal']:ap.add_argument(name,type=Path)
    a=ap.parse_args()
    (a.predictions/'tissue_shrinkage.json').write_text(json.dumps(evaluate(a.folder,a.predictions,a.source,a.seal),indent=2)+'\n')
