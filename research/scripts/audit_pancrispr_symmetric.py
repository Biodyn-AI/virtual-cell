"""Reproduce symmetric-calibration gains by independently reweighting donor loss columns."""
import argparse
import json
from pathlib import Path
import numpy as np


def bootstrap(losses,order):
    weights=np.stack([np.bincount(row,minlength=len(order[0])) for row in order],axis=1)
    names=list(losses);matrix=np.stack(list(losses.values()));means=matrix.mean(1);resampled=matrix@weights/weights.sum(0)
    return {key:(means[i],resampled[i]) for i,key in enumerate(names)}


def verify(table,expected):
    errors=[]
    for n,p in expected['mean_mae'].items():errors.append(abs(table[n][0]-p))
    for obj in [expected['original_vs_best_symmetric'],expected['original_vs_all'],*expected['against_original'].values(),*expected['against_other_methods'].values()]:
        candidate=obj['candidate']
        # The exact comparison set differs between paired contrasts and the two
        # whole-bank checks. Identify each element by structural membership.
        if obj is expected['original_vs_best_symmetric']:keys=[k for k in table if k.startswith('symmetric_')]
        elif obj is expected['original_vs_all']:keys=[k for k in table if k!=candidate]
        elif any(obj is x for x in expected['against_original'].values()):keys=['control_fitted']
        else:keys=[k for k in table if k!=candidate]
        difference=min(table[k][0] for k in keys)-table[candidate][0]
        gains=np.min([table[k][1] for k in keys],axis=0)-table[candidate][1]
        errors.extend([abs(difference-obj['point']),max(abs(np.percentile(gains,[2.5,97.5])-obj['interval'])),abs(np.mean(gains>0)-obj['fraction_positive'])])
    return max(errors)


def run(root):
    a=root/'analyses'/'2026-12-05-pancrispr-symmetric';expected=json.loads((a/'scores.json').read_text())['comparisons'];summary={};lossbanks=[];draws_joint=[];start=0;rng=np.random.default_rng(81572)
    with np.load(a/'symmetric_forecasts.npz') as z:names=z['names'];scores=z['forecasts'];gene_order=z['genes'].tolist();sample_order=z['ids'].tolist()
    for cohort in ('2026-12-05-pancrispr-landmark','2026-12-05-pancrispr-second'):
        s=root/'analyses'/cohort
        # Original donor losses have already been independently reproduced from
        # every official raw JSON block. Reassess the sensitivity using held.npz.
        saved=json.loads((s/'scores.json').read_text());loss={n:np.asarray(m['by_donor']) for n,m in saved['methods'].items()}
        with np.load(s/'held.npz') as seen:
            y=seen['observed'];ids=[sample_order.index(k) for k in seen['ids']];lookup={g:i for i,g in enumerate(gene_order)};cols=[lookup[k] for k in seen['genes']]
        for i,k in enumerate(names):
            if k.startswith('replayed_project'):continue
            loss['symmetric_'+k]=np.array([np.sum(np.abs(scores[i,idx,cols][np.isfinite(row)]-row[np.isfinite(row)]))/np.isfinite(row).sum() for idx,row in zip(ids,y)])
        n=len(ids);draws=np.random.default_rng(81572).integers(n,size=(10000,n));summary[cohort]=verify(bootstrap(loss,draws),expected[cohort]);lossbanks.append(loss)
        draws_joint.append(start+rng.integers(n,size=(10000,n)));start+=n
    loss={k:np.r_[lossbanks[0][k],lossbanks[1][k]] for k in lossbanks[0]};summary['pooled_stratified']=verify(bootstrap(loss,np.column_stack(draws_joint)),expected['pooled_stratified'])
    if max(summary.values())>1e-10:raise ValueError(summary)
    (a/'independent_scores.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args();run(args.root)
