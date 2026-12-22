"""Score frozen post-unblinding calibrations on both cohorts and under stratified resampling."""
import argparse
import json
from pathlib import Path

import numpy as np

from pancrispr_independent import official_matrix
from pancrispr_independent_refit import hash_file
from pancrispr_independent_score import best_gap
from pancrispr_symmetric import P,S,A
from organoid_trplet_score import axis_map


def comparison(loss,draws):
    means={n:float(v.mean()) for n,v in loss.items()}
    ordered=sorted(means,key=means.get);anchor='control_fitted'
    new=[n for n in loss if n.startswith('symmetric_')];best=min(new,key=means.get)
    fixed=['control_fitted','symmetric_modern_RF_fitted','symmetric_modern_RF_pooled','symmetric_authored_affine40_fitted',
           'symmetric_authored_native_units_affine40_fitted','symmetric_local_only_fitted','symmetric_shared_no_project_fitted','symmetric_unrestricted_fitted','symmetric_unrestricted_pooled']
    return dict(patients=len(next(iter(loss.values()))),mean_mae=means,ranking=ordered,best_new=best,
                original_vs_best_symmetric=best_gap(loss,anchor,new,draws),original_vs_all=best_gap(loss,anchor,[k for k in loss if k!=anchor],draws),
                against_original={n:best_gap(loss,n,[anchor],draws) for n in new},
                against_other_methods={n:best_gap(loss,n,[k for k in loss if k!=n],draws) for n in fixed})


def score(root):
    a=root/'analyses'/A;seal=json.loads((a/'forecast_seal.json').read_text());f=a/'symmetric_forecasts.npz'
    if hash_file(f)!=seal['forecast_sha256']:raise ValueError('Frozen sensitivity forecasts changed')
    studies={};parts=[];cohort_draws=[];start=0;rng=np.random.default_rng(81572)
    with np.load(f) as z:
        names=z['names'];archive=z['forecasts'];all_ids=z['ids'];all_genes=z['genes']
    for cohort in (P,S):
        path=root/'analyses'/cohort
        with np.load(path/'global_forecasts.npz') as b:
            ids=b['ids'];genes=b['genes'];truth,finite=official_matrix(root/'source-archives'/cohort/'nonlandmark-official-responses',ids,genes)
            if hash_file(path/'global_forecasts.npz')!=json.loads((path/'global_seal.json').read_text())['forecast_sha256']:raise ValueError('Prior forecast bank differs')
            losses={n:np.nanmean(np.abs(pred.astype(float)-truth),axis=1) for n,pred in zip(b['methods'],b['forecasts'])}
        rows=axis_map(all_ids,ids);cols=axis_map(all_genes,genes)
        for i,name in enumerate(names):
            if name.startswith('replayed_project'):continue  # Numerical checks of two existing entries.
            losses['symmetric_'+name]=np.nanmean(np.abs(archive[i][np.ix_(rows,cols)].astype(float)-truth),axis=1)
        draws=np.random.default_rng(81572).integers(0,len(ids),(10000,len(ids)))
        studies[cohort]=comparison(losses,draws);parts.append(losses)
        cohort_draws.append(start+rng.integers(0,len(ids),(10000,len(ids))));start+=len(ids)
    combined={n:np.r_[parts[0][n],parts[1][n]] for n in parts[0]}
    studies['pooled_stratified']=comparison(combined,np.column_stack(cohort_draws))
    (a/'scores.json').write_text(json.dumps(dict(post_unblinding=True,forecast_seal_sha256=hash_file(a/'forecast_seal.json'),comparisons=studies),indent=2,allow_nan=False)+'\n')
    for k,j in studies.items():print(k,j['ranking'][:5],j['original_vs_best_symmetric'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args();score(args.root)
