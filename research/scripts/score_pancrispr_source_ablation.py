"""Measure the effect of removing one source family after recalibrating the others."""
import argparse
import json
from pathlib import Path
import numpy as np
from pancrispr_independent import official_matrix
from pancrispr_independent_refit import hash_file
from pancrispr_independent_score import best_gap
from pancrispr_symmetric import P,S,A
from organoid_trplet_score import axis_map


def run(root):
    a=root/'analyses'/A;seal=a/'source_ablation_seal.json'
    if hash_file(a/'source_ablation.npz')!=json.loads(seal.read_text())['forecast_sha256']:raise ValueError('Ablations changed')
    with np.load(a/'source_ablation.npz') as z:names=z['names'];pred=z['forecasts'];genes=z['genes'];ids=z['ids']
    with np.load(a/'symmetric_forecasts.npz') as b:
        for name in ('unrestricted_fitted','unrestricted_pooled'):
            np.testing.assert_equal(b['forecasts'][b['names'].tolist().index(name)],pred[names.tolist().index(name)])
    result={};lossbanks=[];joint=[];start=0;rng=np.random.default_rng(81572)
    def compare(loss,draws):
        names=[n for n in loss if n.startswith('without_')]
        return {n:best_gap(loss,'unrestricted_'+n.split('_')[-1],[n],draws) for n in names}
    for cohort in (P,S):
        path=root/'analyses'/cohort
        with np.load(path/'global_forecasts.npz') as b:ci=b['ids'];cg=b['genes']
        y,_=official_matrix(root/'source-archives'/cohort/'nonlandmark-official-responses',ci,cg);indices=np.ix_(axis_map(ids,ci),axis_map(genes,cg));n=len(ci)
        loss={k:np.nanmean(np.abs(v[indices]-y),axis=1) for k,v in zip(names,pred)}
        draws=np.random.default_rng(81572).integers(n,size=(10000,n));result[cohort]=compare(loss,draws);lossbanks.append(loss)
        joint.append(start+rng.integers(n,size=(10000,n)));start+=n
    result['pooled_stratified']=compare({k:np.r_[lossbanks[0][k],lossbanks[1][k]] for k in lossbanks[0]},np.column_stack(joint))
    (a/'source_ablation_scores.json').write_text(json.dumps(dict(post_unblinding=True,forecast_seal_sha256=hash_file(seal),comparisons=result),indent=2)+'\n')
    for s,table in result.items():print(s,[(n,round(q['point'],8),[round(v,8) for v in q['interval']]) for n,q in table.items() if n.endswith('_fitted')])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args();run(args.root)
