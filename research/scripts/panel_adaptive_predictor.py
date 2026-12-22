"""One-person adaptive panel forecast from a 128-cell reference and two cached public forecasts."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor
import torch

from scripts import repeat_adaptive_panel as adaptive
from scripts.repeat_adaptive_issue import read_fit
from scripts.repeat_panel_holdout import digest
from scripts.repeat_sparse_issue import checked, load_state, personalized, read
from scripts.repeat_sparse_keys import INPUTS, TARGETS
from scripts.repeat_surface_baselines import GRID, leaf_cdf, normalized

REPO = Path(__file__).resolve().parents[1]


def specification():
    registration = json.loads((REPO/'results/repeat_adaptive_registration.json').read_bytes())
    name = 'results/repeat_adaptive_fit.json'
    return read_fit(REPO/name,registration['outputs_sha256'][name])


def forest(x,y,query):
    # Reproduce just the shared leaf-size-eight forecast without fitting the other 32 controls.
    z = normalized(np.log1p(np.vstack((x,query)).astype(float)))
    training,future = z[:len(x)],z[len(x):]
    estimator = RandomForestRegressor(n_estimators=128,min_samples_leaf=8,max_features=.7,
                                      random_state=1420,n_jobs=1).fit(training,np.log1p(y.astype(float)))
    labels = (y[:,:,None]<=GRID[:-1]).astype(float).reshape(len(y),-1)
    return leaf_cdf(estimator,training,future,labels).reshape(len(query),len(TARGETS),-1).astype(np.float32)


def forecast(source,public,state,fit):
    sample = read(source)
    ids,checksum = sample['ids'],digest(source)
    x,y,query = sample['x'],sample['y'],sample['query']
    if not x.any(1).all() or not query.any(1).all():
        raise ValueError('Every cell must have a positive visible count')
    bank = {}
    for key in ('kumo','tabdpt'):
        bank.update(checked(public/key/source.name,checksum,ids,[key]))
    bank.update(personalized(state,sample))
    bank['forest_shared_8'] = forest(x,y,query)
    cdf = adaptive.predict(x,y,query,bank,fit)['adaptive']
    return dict(model='adaptive',ids=ids,source=checksum,inputs=INPUTS,markers=TARGETS,grid=GRID,cdf=cdf)


def initialize(weights):
    if digest(weights/'fit.json')!=digest(REPO/'results/repeat_sparse_fit.json'):
        raise ValueError('Expected the original sparse fit')
    torch.set_num_threads(1)
    return load_state(weights,benchmarks=False)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('weights','public','source','output'):
        cli.add_argument(name,type=Path)
    args = cli.parse_args()
    if args.output.exists() or args.output.suffix!='.npz':
        cli.error('Choose an unused .npz output')
    packet = forecast(args.source,args.public,initialize(args.weights),specification())
    with args.output.open('xb') as stream:
        np.savez_compressed(stream,**packet)
