"""Recompute arm-balanced quiescence performance from sealed predictions and held values."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def score(folder,assay,candidate='conditional_stack'):
    path=folder/f'{assay}_predictions.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=json.loads((folder/f'{assay}_seal.json').read_text())['predictions']:
        raise ValueError('Forecast digest changed')
    rng=np.random.default_rng(349680)
    p=np.load(path);o=np.load(folder/f'{assay}_outcomes.npz')
    np.testing.assert_array_equal(p['ids'],o['ids']);np.testing.assert_array_equal(p['groups'],o['groups'])
    methods=p['methods'].tolist();idx=methods.index(candidate)
    rivals=np.arange(len(methods))!=idx
    arm_boot=[];arm_mae=[];items={}
    for arm in np.unique(o['groups']):
        take=(o['groups']==arm)&np.isfinite(o['y']).all(1)
        if not take.any(): continue
        error=abs(p['p'][:,take]-o['y'][take]).mean(axis=2)
        boot=error[:,rng.integers(error.shape[1],size=(2000,error.shape[1]))].mean(axis=2)
        mean=error.mean(axis=1)
        arm_boot.append(boot);arm_mae.append(mean)
        delta=boot[rivals].min(axis=0)-boot[idx]
        items[str(arm)]=dict(records=int(np.sum(o['groups']==arm)),complete=int(take.sum()),
            mae=dict(zip(methods,mean.tolist())),best_gain=float(mean[rivals].min()-mean[idx]),
            ci95=np.quantile(delta,[.025,.975]).tolist())
    aggregate=np.mean(arm_mae,axis=0);draws=np.mean(arm_boot,axis=0)
    delta=draws[rivals].min(axis=0)-draws[idx]
    return dict(arms=items,assay_mean=dict(zip(methods,aggregate.tolist())),strongest_gain=float(aggregate[rivals].min()-aggregate[idx]),
                ci95=np.quantile(delta,[.025,.975]).tolist())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path)
    p.add_argument('assays',nargs='+',choices=['ed1d','ed1e','ed1f']);a=p.parse_args()
    for assay in a.assays:
        v=score(a.folder,assay)
        print(assay,v['assay_mean']['conditional_stack'],sorted(v['assay_mean'].items(),key=lambda z:z[1])[:3],v['ci95'])
        (a.folder/f'{assay}_scores.json').write_text(json.dumps(v,indent=2)+'\n')
