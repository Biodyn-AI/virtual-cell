"""Measure the information cost of a small paired reference on released samples."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from scripts import repeat_pooled_fit as pooled
from scripts.repeat_limited_learning import Limited
from scripts.repeat_sparse_calibration import columns, correct, forecasts
from scripts.repeat_sparse_distill import new_model, sparse
from scripts.repeat_sparse_evaluate import MODES, arrays
from scripts.repeat_sparse_score import extend
from scripts.repeat_surface_confirmation import ordered_loss
from scripts.repeat_surface_score import GRID, envelope, loss_table


def splits(sample):
    ref,q = arrays(sample)
    for part in ref.split(16,dim=1):
        yield part,q


def load(folder,prior,*,spec=None):
    models,hashes = pooled.load(prior,benchmarks=False)
    if spec is None:
        spec = json.loads(Path('results/repeat_pooled_fit.json').read_bytes())
    if not hashes.items()<=spec['hashes'].items():
        raise ValueError('Historical controls changed')
    limited = {}
    for mode in MODES:
        path = folder/(mode+'_limited.pt')
        digest = sha256(path.read_bytes()).hexdigest()
        if path.with_suffix('.sha256').read_text().split()!=[digest,path.name]:
            raise ValueError('Historical checkpoint changed')
        hashes[path.stem] = digest
        states = torch.load(path,weights_only=True,map_location='cpu')
        for k in ('relative','anchored'):
            net = Limited(new_model(),anchored=k=='anchored')
            net.load_state_dict(states[k])
            limited[mode+'_'+k] = net.eval()
    return models,limited,hashes


@torch.inference_mode()
def predict(students,limited,ref,q):
    # No other reference slice, participant data or full-set statistics enter here.
    if ref.shape!=(1,16,13):
        raise ValueError('Require exactly sixteen calibration cells')
    marginal = np.mean(ref[0,:,7:].numpy()[...,None]<=GRID[:-1],axis=0,dtype=np.float32)
    field = dict(marginal=np.broadcast_to(marginal,(q.shape[1],6,64)))
    for k,net in students.items():
        field[k] = sparse(net,ref,q)[0].numpy()
    for k,net in limited.items():
        field[k] = net(ref,q)[0].numpy()
    for k in ('observed','distilled','continued','contextual','relative','anchored'):
        field[k] = (field['stable_'+k]+field['spectrum_'+k])/2
    for mode in MODES:
        field[mode+'_limited'] = (field[mode+'_anchored']+field[mode+'_relative'])/2
    field['limited'] = (field['anchored']+field['relative'])/2
    return field


def aggregate(names,blocks,y):
    """Use the mean of losses, never a forecast pooling the eight references."""
    cumulative = np.zeros((len(names),*y.shape,64),dtype=float)
    losses = []
    for cdf in blocks:
        if cdf.shape!=cumulative.shape or not np.isfinite(cdf).all():
            raise ValueError('Inconsistent forecast block')
        cumulative += cdf
        losses.append(ordered_loss(cdf,y))
    if len(losses)!=8:
        raise ValueError('All eight reference draws are required')
    methods,expanded = extend(names,np.mean(losses,axis=0))
    methods[-1] = names[-1]
    direct = expanded[[*range(len(names)-1),-1]]
    # For squared error this difference equals the mean squared deviation from
    # the across-reference forecast. It is a diagnostic only.
    variation = direct-loss_table(cumulative/8,y)[:len(names)]
    if variation.min() < -1e-10:
        raise ValueError('Impossible negative variance')
    return methods,expanded,variation.clip(0.)


def summarize(names,scores,larger,draws=16384):
    def compare(matrix,labels,detailed=False):
        return envelope(matrix,labels,len(labels)-1,draws=draws,seed=16128,detailed=detailed,
                        two_sites=True)
    contrasts = {}
    for a,b in [('limited','observed'),('anchored','relative'),('limited','relative')]:
        contrasts[a+'_vs_'+b] = compare(scores[:,[names.index(b),names.index(a)]],[b,a])
    richer = {k:compare(np.c_[larger[:,j],scores[:,-1]],[k,'limited'])
              for j,k in enumerate(('observed128','sparse128'))}
    return dict(primary=compare(scores,names,True),contrasts=contrasts,more_data=richer)


def run(folder,prior,archive):
    models,limited,hashes = load(folder,prior)
    original,extra = models
    students = dict(**original[1],**extra)
    historical = json.loads(Path('results/repeat_sparse_fit.json').read_bytes())
    records = {k:dict(donors=[],scores=[],larger=[],variation=[]) for k in pooled.SITES}
    names = methods = None
    for site,key,sample,y in pooled.history(archive):
        full,ref,errors = forecasts(original,sample)
        base,terms = columns(full,sample,ref,errors)
        upper = correct(base,terms,pooled.previous(historical,site))
        larger = loss_table(np.stack([full['observed'],upper]),y)[:2]
        draws = (predict(students,limited,part,q) for part,q in splits(sample))
        first = next(draws)
        if names is None:
            names = list(first)
        def blocks():
            yield np.stack([first[k] for k in names])
            for output in draws:
                if list(output)!=names:
                    raise ValueError('Method order changed')
                yield np.stack(list(output.values()))
        order,scores,variation = aggregate(names,blocks(),y)
        if methods is None:
            methods = order
        if methods!=order:
            raise ValueError('Inconsistent pair field')
        site_rows = records[site]
        site_rows['donors'].append(key)
        for name,value in [('scores',scores),('larger',larger),('variation',variation)]:
            site_rows[name].append(value.tolist())
        print(site,len(site_rows['donors']),flush=True)
    for rows in records.values():
        rows.update(summarize(methods,np.array(rows['scores']),np.array(rows['larger'])))
    return dict(sites=records,methods=methods,individuals=names,larger=['observed128','sparse128'],hashes=hashes)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('prior',type=Path)
    cli.add_argument('archive',type=Path)
    cli.add_argument('output',type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    report = run(args.folder,args.prior,args.archive)
    raw = gzip.compress(json.dumps(report,allow_nan=False).encode(),mtime=0)
    if args.output.exists() and args.output.read_bytes()!=raw:
        raise ValueError('Different saved results')
    if not args.output.exists():
        args.output.write_bytes(raw)
