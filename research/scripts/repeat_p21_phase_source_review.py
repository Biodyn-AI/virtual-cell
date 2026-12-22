"""Reopen source-only folds, estimate paired rank changes, and verify training identities."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import spearmanr
from repeat_p21_cross_sectional_score import setup_ranks,bootstrap_correlations
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def review(f):
    r=json.loads((f/'source_cv.json').read_text());source=f.parent/'p21_external_transfer_88/harvard_packet.npz';src=f/'source_cv.npz'
    if r['source']!=digest(source) or r['bank']!=digest(src) or r['receiving_p21_read']!=0:raise ValueError('Different source-only comparison')
    with np.load(source) as s,np.load(src) as b:
        y=s['y'];np.testing.assert_equal(s['train_ids'],b['ids']);np.testing.assert_equal(np.arange(len(y))%5,b['folds'])
        all_names=b['names'].tolist();pred=b['values']
    focus=['legacy_intact','uniform_intact','rpe_intact','u2os_intact','rpe_clearance_disabled','rpe_p53_disabled',
           'blend_legacy_intact','blend_rpe_intact','blend_u2os_intact','blend_rpe_clearance_disabled','blend_rpe_p53_disabled','direct_extra','direct_blend']
    value=pred[:,[all_names.index(k) for k in focus]]
    for j,k in enumerate(all_names):
        if not np.isclose(spearmanr(y,pred[:,j]).statistic,r['methods'][k]['spearman'],atol=1e-12):
            raise ValueError(k)
    refs=setup_ranks(y);features=[setup_ranks(v) for v in value.T];rng=np.random.default_rng(8827);rows=[]
    for _ in range(128):
        counts=rng.multinomial(len(y),np.full(len(y),1/len(y)),size=32)
        rows.append(bootstrap_correlations(counts,refs,features))
    b=np.vstack(rows)
    pairs=[('rpe_intact','legacy_intact'),('rpe_intact','uniform_intact'),('rpe_intact','rpe_clearance_disabled'),
           ('rpe_intact','rpe_p53_disabled'),('blend_rpe_intact','blend_legacy_intact'),('blend_rpe_intact','direct_extra'),('blend_rpe_intact','direct_blend')]
    changes={}
    for on,off in pairs:
        i,j=focus.index(on),focus.index(off);changes[on+' vs '+off]=dict(spearman_gain=r['methods'][on]['spearman']-r['methods'][off]['spearman'],
            same_cell_95=np.percentile(b[:,i]-b[:,j],[2.5,97.5]).tolist())
    save_json(f/'source_cv_review.json',dict(scope=r['scope'],n=len(y),source_folds=5,bootstrap_draws=len(b),verified_methods=len(all_names),
        conditional_on_issued_source_predictions=True,source_predictions=digest(src),phase_issue=digest(f/'issue_restore.json'),
        results={k:dict(**r['methods'][k],same_cell_95=np.percentile(b[:,i],[2.5,97.5]).tolist()) for i,k in enumerate(focus)},contrasts=changes))
    print(changes)


if __name__=='__main__':review(Path(sys.argv[1]))
