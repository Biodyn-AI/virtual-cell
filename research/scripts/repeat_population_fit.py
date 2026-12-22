"""Train the cross-donor residual regression on the two opened family 210 panels."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.repeat_panel_scores import load_forecast, SITES
from scripts.repeat_population import additional, columns, corrected, models
from scripts.repeat_surface_confirmation import roster
from scripts.repeat_surface_fusion import moments, fit_residual
from scripts.repeat_surface_score import loss_table, intervals


def calibrate(names,grams,penalty):
    if (set(grams)!=set(SITES) or any(np.shape(grams[key])!=(n,len(names)+1,len(names)+1)
                                      for key,n in SITES.items())):
        raise ValueError('Require both historical sites and all donors')
    pooled = {k:np.mean(v,0) for k,v in grams.items()}
    fits = {'deploy':fit_residual(names,np.mean(list(pooled.values()),0),penalty)}
    for site in SITES:
        other = next(s for s in SITES if s!=site)
        fits['omit_'+site] = fit_residual(names,pooled[other],penalty)
    return fits


def hashes(root):
    paths = [root/'context_none.pt']
    for version in (5,7):
        for mode in ('stable','spectrum'):
            path = root/'training'/f'{mode}_{version}.pt'
            if path.with_suffix('.sha256').read_text().split()[0]!=hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError('Unverified population checkpoint')
            paths.append(path)
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def records(old,net,site):
    report = json.loads((old/(site+'_bank.json')).read_bytes())
    for path in roster(old,site)[0]:
        ids, forecasts = load_forecast(old,path,report)
        keep = ('consensus','depth_corrected','kumo')
        field = {k:forecasts[report['methods'].index(k)].copy() for k in keep}
        del forecasts
        with np.load(path) as panel, np.load(old/'outcomes'/path.name) as measured:
            sample = {k:panel[k] for k in ('x','y','query')}
            np.testing.assert_array_equal(measured['ids'],ids)
            y = measured['y']
        new, errors = additional(net,sample)
        field.update(new)
        base,terms = columns(field,sample,errors)
        yield path.stem,field,base,terms,y


def report(scores):
    """Fixed development contrasts against the previous issued consensus."""
    field = np.array([list(r.values()) for r in scores])
    gains = field[:,0,None]-field
    n = len(scores)
    draws = np.random.default_rng(211).multinomial(n,np.full(n,1/n),16384)/n
    summary = {}
    for j,key in enumerate(scores[0]):
        summary[key] = dict(loss=float(field[:,j].mean()),gain=float(gains[:,j].mean()),
                            percent=100*float(gains[:,j].mean()/field[:,0].mean()),
                            improved=int(np.sum(gains[:,j]>0)),losses=field[:,j].tolist(),
                            **intervals(draws@gains[:,j],two_sites=True))
    return summary


def learn(old,root):
    raw = Path('results/repeat_panel_scores.json.gz').read_bytes()
    source = json.loads(gzip.decompress(raw))
    if (source['protocol']!=210 or source['nominee']!='consensus'
            or hashlib.sha256(raw).hexdigest()!=json.loads((old/'replay.json').read_bytes())['score_sha256']):
        raise ValueError('Require verified family 210 scores')
    digests = hashes(root)
    net = models(root,5,digests)
    grams = {}
    for site in SITES:
        study = source['sites'][site]
        grams[site] = []
        for j,(token,field,base,terms,y) in enumerate(records(old,net,site)):
            assert study['donors'][j]==token
            np.testing.assert_allclose(loss_table(field['consensus'][None],y)[0],
                                       study['scores'][j][-1],atol=1.e-11,rtol=0.)
            names,gram = moments(base,terms,y)
            grams[site].append(gram)
        print(site,len(grams[site]),'historical errors verified',flush=True)
    penalty = .00025
    weights = calibrate(names,grams,penalty)
    diagnostics = {}
    for site in SITES:
        scores = []
        for token,field,base,terms,y in records(old,net,site):
            field['starting_mean'] = base
            field['opposite_site'] = corrected(base,terms,weights['omit_'+site])
            field['in_sample'] = corrected(base,terms,weights['deploy'])
            losses = loss_table(np.stack(list(field.values())),y)[:len(field)]
            scores.append(dict(zip(field,losses.tolist(),strict=True)))
        diagnostics[site] = report(scores)
        print(site,'corrections measured',flush=True)
    return dict(training_sha256=hashlib.sha256(raw).hexdigest(),hashes=digests,penalty=penalty,
                weights=weights,diagnostics=diagnostics)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('history',type=Path)
    cli.add_argument('root',type=Path)
    cli.add_argument('spec',type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    spec = learn(args.history,args.root)
    if args.spec.exists():
        assert json.loads(args.spec.read_text())==spec
    else:
        args.spec.write_text(json.dumps(spec,indent=2,allow_nan=False)+'\n')
