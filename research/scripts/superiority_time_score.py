"""Score frozen reporter trajectories with family-grouped uncertainty and input controls."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def score(folder, split):
    predfile=folder/f'{split}_forecasts.npz'
    receipt=json.loads((folder/f'{split}_seal.json').read_text())
    if receipt['forecast_sha256'] != hashlib.sha256(predfile.read_bytes()).hexdigest():
        raise ValueError('Forecasts differ from seal')
    inputs=np.load(folder/f'{split}_pilots.npz')
    out=np.load(folder/f'{split}_outcomes.npz')
    forecasts=np.load(predfile)
    for k in ('names','families'):
        np.testing.assert_array_equal(out[k],forecasts[k])
        np.testing.assert_array_equal(inputs[k],out[k])
    methods=forecasts['methods'].tolist()
    report={}
    for positive,tag in [(False,'normoxia'),(True,'cobalt')]:
        condition=(inputs['x'][:,6]>=0)==positive
        kept=condition & np.isfinite(out['y']).all(1)
        p=forecasts['p'][:,kept]
        groups=out['families'][kept]
        unique=np.unique(groups)
        errors=np.abs(p-out['y'][kept])
        group_loss=np.stack([errors[:,groups==g].mean(axis=(1,2)) for g in unique],axis=1)
        names={k:i for i,k in enumerate(methods)}
        rng=np.random.default_rng(41391)
        draws=rng.integers(len(unique),size=(5000,len(unique)))
        boot=group_loss[:,draws].mean(axis=2)
        primary=names['state_stack']
        controls=[i for i,k in enumerate(methods) if i!=primary]
        differences={}
        for label,idx in [('strongest_reselected',controls),('conventional_ensemble',[names['standard_stack']]),
                          ('cdk_only_ensemble',[names['cdk_only_stack']]),('min_source',[names['min_source']]),
                          ('persistence',[names['persistence']]),('min_calibrated12',[names['min_12_calibrated']])]:
            delta=boot[idx].min(axis=0)-boot[primary]
            differences[label]={'gain':float(group_loss[idx].mean(axis=1).min()-group_loss[primary].mean()),
                                'ci95':np.quantile(delta,[.025,.975]).tolist()}
        report[tag]={'eligible':int(condition.sum()),'complete':int(kept.sum()),'families':len(unique),
                     'available_per_horizon':np.isfinite(out['y'][condition]).sum(axis=0).tolist(),
                     'mae':dict(zip(methods,group_loss.mean(axis=1).tolist())),'contrasts':differences}
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('partition',choices=['primary','reserve'])
    args=p.parse_args()
    stats=score(args.folder,args.partition)
    (args.folder/(args.partition+'_scores.json')).write_text(json.dumps(stats,indent=2)+'\n')
    for tag,a in stats.items():
        print(tag,a['families'],a['complete'],a['mae']['state_stack'],sorted(a['mae'].items(),key=lambda z:z[1])[:3],a['contrasts']['strongest_reselected'])
