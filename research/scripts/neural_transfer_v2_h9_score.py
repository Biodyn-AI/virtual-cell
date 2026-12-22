"""Evaluate a locked matched-signature model in a separate, acquisition-matched H9 assay."""
import argparse
import json
from pathlib import Path

import numpy as np
from neural_transfer_v2 import paired_forecasts
from neural_transfer_v2_h9 import pilot_law, column_index
from neural_transfer_v2_score import comparison, metrics
from ucla_npc_score import digest


def pooled(means, sizes, lanes):
    """Match each treated cell to the non-targeting average in its own acquisition."""
    m,c=means[lanes],sizes[lanes]
    n=np.where(c[:,[-1]]>=10,c[:,:-1],0)
    totals=n.sum(0)
    effect=((m[:,:-1]-m[:,[-1]])*n[:,:,None]).sum(0)
    return np.divide(effect,totals[:,None],out=np.zeros_like(effect),where=totals[:,None]>0), totals,(n>0).sum(0)


def select_targets(cells, acquisitions, minimum):
    return (cells>=minimum)&(acquisitions>=3)


def analyze(bank, obs):
    targets,genes=obs['targets'].tolist(),obs['genes'].tolist()
    lanes=obs['lanes'];sizes=obs['counts'];means=obs['means']
    if np.any(sizes<0) or not np.isfinite(means).all() or len(set(lanes.tolist()))!=len(lanes):
        raise ValueError('Malformed acquisition profiles')
    all_lanes=np.arange(len(lanes));y,n,coverage=pooled(means,sizes,all_lanes)
    ix=column_index(bank['targets'],targets);gi=column_index(bank['genes'],genes)
    x=bank['predictions'][:,ix][:,:,gi];methods=bank['methods'].tolist()
    root=dict(genes=len(genes),counts_by_target=dict(zip(targets,n.tolist())),
              acquisitions_by_target=dict(zip(targets,coverage.tolist())),
              non_targeting_by_acquisition={str(k):int(v) for k,v in zip(lanes,sizes[:,-1])},
              measured_by_acquisition=sizes[:,:-1].tolist(),target_axis=targets,acquisition_axis=lanes.tolist())
    for key,sel in [('primary',select_targets(n,coverage,20)),('sensitivity_10',select_targets(n,coverage,10))]:
        eligible=np.flatnonzero(sel)
        if len(eligible)<2:
            root[key]=dict(eligible=[targets[i] for i in eligible],evaluated=False)
            continue
        root[key]=comparison(y[None,eligible],x[:,eligible],methods,'historical_multistudy',[targets[i] for i in eligible])
    matched=np.array([(t in bank['prior_targets']) for t in targets])&select_targets(n,coverage,20)
    idx=np.flatnonzero(matched)
    if len(idx)>1:
        names=[targets[i] for i in idx]
        ri=column_index(bank['prior_targets'],names)
        existing=bank['prior_predictions'][:,ri][:,:,gi]
        label=bank['prior_methods'].tolist()
        # Prefix labels to keep independent reference implementations identifiable.
        root['hon_matched']=comparison(y[None,idx],np.concatenate([x[:,idx],existing]),methods+['hon_'+s for s in label],
                                        'historical_multistudy',names)
    halves=[pooled(means,sizes,np.flatnonzero((lanes-1)%2==i)) for i in range(2)]
    ok=(halves[0][1]>=10)&(halves[1][1]>=10)
    if ok.sum()>=3:
        q,r=halves[0][0][ok],halves[1][0][ok]
        rms=[metrics(q[None],r),metrics(r[None],q)]
        root['interleaved_agreement']={'targets':np.asarray(targets)[ok].tolist(),
                                      'mae':float(np.mean([v[0].mean() for v in rms])),
                                      'identity':float(np.mean([v[1].mean() for v in rms]))}
    splits=[pooled(means,sizes,np.flatnonzero((lanes-1)%4==i)) for i in range(4)]
    cover=np.stack([s[1] for s in splits]); ids=np.flatnonzero((cover>=10).all(0))
    root['four_group_coverage']={t:cover[:,j].tolist() for j,t in enumerate(targets)}
    root['pilot_targets']=np.asarray(targets)[ids].tolist()
    if len(ids)>=5:
        p=np.stack([s[0][ids] for s in splits])
        vari=bank['variability'][gi]
        rivals=paired_forecasts(p[:2],vari)
        rivals['historical_pilot']=pilot_law(p[:2],vari,bank['pilot_parameters'])
        root['two_group_pilot']=comparison(p[2:],np.concatenate([x[:,ids],np.stack(list(rivals.values()))]),
                                            methods+list(rivals),'historical_pilot',[targets[i] for i in ids])
    return root


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('bank','observed','seal','output'):p.add_argument(k,type=Path)
    args=p.parse_args()
    seal=json.loads(args.seal.read_text())['sha256']
    if digest(args.bank)!=seal['h9-forecasts.npz'] or digest(Path(__file__))!=seal[Path(__file__).name]:
        raise ValueError('H9 forecast/scorer is not the registered version')
    with np.load(args.bank) as bank,np.load(args.observed) as obs:
        scored=analyze(bank,obs)
    scored['forecast_sha256']=digest(args.bank)
    scored['observation_sha256']=digest(args.observed)
    args.output.write_text(json.dumps(scored,indent=2,allow_nan=False)+'\n')
