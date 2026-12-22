"""Fit and cross-check a seven-input conditional estimator on released family 211 packets."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from scripts.repeat_sparse_calibration import columns, correct, fit, forecasts, grams, networks
from scripts.repeat_sparse_evaluate import records
from scripts.repeat_sparse_score import extend
from scripts.repeat_surface_confirmation import ordered_loss
from scripts.repeat_surface_score import envelope


def estimate(names,groups):
    if set(groups)!={'Newcastle','MGB'}:
        raise ValueError('Require both historical acquisitions')
    omitted = {site:fit(names,{k:v for k,v in groups.items() if k!=site}) for site in groups}
    return dict(names=names,deploy=fit(names,groups),omitted=omitted)


def summary(names,losses,draws=16384):
    methods,expanded = extend(names,losses)
    def comparison(scores,labels,detailed=False):
        return envelope(scores,labels,len(labels)-1,draws=draws,seed=311,
                        detailed=detailed,two_sites=True,alpha=.05/(213*214))
    ablation = {}
    for key in ('observed','distilled','student','small_mean','starting'):
        ablation[key] = comparison(losses[:,[names.index(key),-1]],[key,'sparse'])
    pair = ['observed','distilled']
    ablation['distillation'] = comparison(losses[:,[names.index(k) for k in pair]],pair)
    return dict(methods=methods,scores=expanded.tolist(),primary=comparison(expanded,methods,True),
                ablation=ablation)


def train(folder,history,archive):
    models,hashes = networks(folder)
    groups,donors = {},{}
    names = methods = None
    for site,key,sample,y in records(history):
        field,ref,errors = forecasts(models,sample)
        base,terms = columns(field,sample,ref,errors)
        if names is None:
            names,methods = list(terms),[*field,'sparse']
        if list(terms)!=names or [*field,'sparse']!=methods:
            raise ValueError('Inconsistent forecast design')
        groups.setdefault(site,[]).append(grams(base,terms,y))
        donors.setdefault(site,[]).append(key)
        print(site,len(groups[site]),'moments',flush=True)
    spec = estimate(names,groups)
    if not archive.exists():
        np.savez_compressed(archive,**groups)
    with np.load(archive) as check:
        for site in groups:
            np.testing.assert_array_equal(check[site],groups[site])
    # Repeat the inference after cross-fitting so the only stored intermediates
    # are compact sufficient statistics and the per-method errors.
    scores = {k:[] for k in groups}
    for site,key,sample,y in records(history):
        i = len(scores[site])
        if donors[site][i]!=key:
            raise ValueError('Changed calibration order')
        field,ref,errors = forecasts(models,sample)
        base,terms = columns(field,sample,ref,errors)
        np.testing.assert_array_equal(grams(base,terms,y),groups[site][i])
        field['sparse'] = correct(base,terms,spec['omitted'][site])
        scores[site].append(ordered_loss(np.stack([field[k] for k in methods]),y))
        print(site,i+1,'projected',flush=True)
    diagnostics = {k:dict(donors=donors[k],**summary(methods,np.array(v))) for k,v in scores.items()}
    spec.update(hashes=hashes,methods=methods,moments=sha256(archive.read_bytes()).hexdigest())
    return spec,diagnostics


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('history',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('diagnostics',type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    spec,report = train(args.folder,args.history,args.folder/'moments.npz')
    to_save = [(args.output,(json.dumps(spec,indent=2,allow_nan=False)+'\n').encode()),
               (args.diagnostics,gzip.compress(json.dumps(report,allow_nan=False).encode(),mtime=0))]
    for path,raw in to_save:
        if path.exists() and path.read_bytes()!=raw:
            raise ValueError('Different stored fit')
        if not path.exists():
            path.write_bytes(raw)
