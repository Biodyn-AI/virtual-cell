"""Measure gene-specific evidence and inspect the external-rate weight on closed experiments."""
import io
import json
from pathlib import Path
import sys
import warnings

import numpy as np


def best_weight(baseline,source,target):
    movement=source-baseline;informative=np.abs(movement)>1e-12
    if not informative.any():return 0.
    # Absolute loss along one convex direction is minimized by a weighted median.
    slope=(target[informative]-baseline[informative])/movement[informative]
    weights=np.abs(movement[informative]);ix=np.argsort(slope)
    position=np.searchsorted(np.cumsum(weights[ix]),weights.sum()/2)
    return float(np.clip(slope[ix[position]],0.,1.))


def run(packet):
    with np.load(packet) as b:
        y=b['target'];local=b['local'];source=b['source'];base=b['base'];candidate=b['candidate']
        native=b['weight'].item();early=b['early'];observed=b['observed'];physical=b['physical'].tolist()
        fit_y,fit_a,fit_s=b['fit_y'],b['fit_a'],b['fit_s']
    np.testing.assert_allclose(candidate,(1-native)*base+native*source,rtol=0.,atol=5e-14)
    bounds=best_weight(base,source,y)
    reference=float(np.abs(candidate-y).mean())
    # Shuffle only among proteins matched in broad bins for both their early
    # measured fraction and the prediction from the ten remaining components.
    def quartile(x):return np.searchsorted(np.quantile(x,[.25,.5,.75]),x)
    strata=quartile(early)*4+quartile(base)
    groups=[np.flatnonzero(strata==s) for s in np.unique(strata)]
    rng=np.random.default_rng(411027);draws=np.empty(8192)
    for i in range(len(draws)):
        shuffled=source.copy()
        for rows in groups:shuffled[rows]=rng.permutation(shuffled[rows])
        draws[i]=np.abs((1-native)*base+native*shuffled-y).mean()
    sensitivity={}
    for j,p in enumerate(physical):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning);target=np.nanmedian(np.delete(observed,j,axis=1),axis=1)
        keep=np.isfinite(target)
        sensitivity[p]=dict(rows=int(keep.sum()),best_weight=best_weight(base[keep],source[keep],target[keep]))
    return dict(observed=len(y),calibration=len(fit_y),calibrated_weight=native,calibration_axis_optimum=best_weight(fit_a,fit_s,fit_y),
         held_axis_optimum=bounds,actual_mae=reference,without_new_component_fixed_other_ratios=float(np.abs(base-y).mean()),
         held_axis_best_mae=float(np.abs((1-bounds)*base+bounds*source-y).mean()),matched_refit_mae=float(np.abs(local-y).mean()),
         within_bin_shuffle=dict(draws=len(draws),bin_sizes=list(map(len,groups)),mean_mae=float(draws.mean()),
                 conditional_mae_limits=np.quantile(draws,[.025,.975]).tolist(),one_sided_p=(1+int(np.sum(draws<=reference)))/(len(draws)+1)),
         leave_one_acquisition_out=sensitivity)


def review(root,post,adapter):
    from repeat_p21_barr_issue import remote
    from repeat_turnover_arrested_rate import retained_fraction
    from repeat_turnover_external_data import digest
    from repeat_turnover_multichemistry_score import physical_target
    from repeat_turnover_sparse_source import save_json

    frozen=post/'protein_arrested_rate_development';stage=post/'protein_rate_identity';stage.mkdir(exist_ok=True)
    earlier=post/'protein_conditional_development';scores=json.loads((root/'scores.json').read_text())
    source_code=Path(__file__).read_text();all_sites={}
    for site in ('colorado','padova','colorado_diff'):
        p=frozen/(site+'_packet.npz');forecast=frozen/(site+'_forecast.npz');truth=root/(site+'_truth.npz')
        side=json.loads(forecast.with_suffix('.json').read_text())
        if side['packet']!=digest(p) or side['output']!=digest(forecast) or scores['sites'][site]['truth_sha256']!=digest(truth):
            raise ValueError('Inputs or historical measurement changed')
        with np.load(p) as x,np.load(forecast) as f,np.load(truth) as t,np.load(earlier/(site+'_packet.npz')) as e:
            ids=x['ids'];np.testing.assert_equal(ids,f['ids']);np.testing.assert_equal(ids,e['ids'])
            ix=dict(zip(t['ids'],range(len(t['ids'])),strict=True));obs=t['late'][[ix[g] for g in ids]]
            target=physical_target(obs,np.arange(obs.shape[1]));keep=np.isfinite(target)&np.isfinite(x['query_rates'])
            tr=np.flatnonzero(np.isfinite(x['train_rates']));y=x['target'];fold=x['folds']
            training_rates=x['train_rates'];cal=np.full(len(y),np.nan)
            for k in range(3):
                selected=tr[fold[tr]==k]
                projected,_=retained_fraction(training_rates,y,tr[fold[tr]!=k]);cal[selected]=projected[selected]
            weight=f['weights'][-1];others=f['weights'][:-1]/(1-weight);names=f['names'].tolist()
            candidate=f['values'][:,names.index('arrested_rate_stack')];local=f['values'][:,names.index('arrested_rate_matched_ablation')]
            measured=f['values'][:,names.index('arrested_rate_calibrated')]
            payload=io.BytesIO()
            np.savez_compressed(payload,target=target[keep],local=local[keep],source=measured[keep],base=x['query'][keep]@others,
                candidate=candidate[keep],weight=weight,early=np.nanmedian(e['early_query'][keep],axis=1),observed=obs[keep],
                physical=t['physical'],fit_y=y[tr],fit_a=x['oof'][tr]@others,fit_s=cal[tr])
        out=stage/(site+'.json')
        if not out.exists():
            returned=json.loads(remote(adapter,source_code,payload.getvalue()))
            save_json(out,dict(analysis=digest(Path(__file__)),forecast=digest(forecast),truth=digest(truth),summary=returned))
        record=json.loads(out.read_text())
        if record['analysis']!=digest(Path(__file__)) or record['forecast']!=digest(forecast):raise ValueError('Stale sensitivity')
        all_sites[site]=record['summary']
    save_json(stage/'comparison.json',dict(sites=all_sites,descriptive_use_of_disclosed_outcomes=True))


if __name__=='__main__':
    if len(sys.argv)==1:print(json.dumps(run(io.BytesIO(sys.stdin.buffer.read())),allow_nan=False))
    else:review(*(Path(p) for p in sys.argv[1:4]))
