"""Predict seven missing antibody distributions from one sample, without study metadata."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from scripts import panel_consensus_predictor as packet
from scripts import panel_population_predictor as prior
from scripts import repeat_antibody as layer
from scripts import repeat_population as population
from scripts import surface_panel_predictor as original
from scripts.repeat_antigen_evaluate import models


SPEC = prior.SPEC.parent/'repeat_antibody_fit.json'


def checked(folder,spec):
    nets,hashes = models(folder)
    if hashes!=spec['hashes']:
        raise ValueError('Incorrect antibody network weights')
    return nets


def extend(existing,sample,weights,*,old_nets=None,nets=None):
    """Only the current networks enter the nominee. Five-source networks are rivals."""
    output = dict(existing)
    for group,suffix in [(old_nets,'_5'),(nets,'')]:
        if suffix and group is None:
            continue
        more,ref,errors = layer.additional(group,sample)
        for key in ('continued','marker'):
            more[key+'_consensus'] = (more[key]+output['consensus'])/2
        for key,value in more.items():
            name = key+suffix
            if name in output:
                raise ValueError('Duplicate antibody prediction')
            output[name] = value
    base,terms = layer.columns(output,sample['x'],sample['query'],ref,errors)
    output['marker_start'] = base.astype('float32')
    output['antibody'] = layer.correct(base,terms,weights)
    return output


def predict(root,source,cached_kumo=None,spec_path=SPEC):
    sample = packet.read_packet(source)
    digest = sha256(source.read_bytes()).hexdigest()
    ids,query = sample['ids'],sample['query']
    spec = json.loads(spec_path.read_bytes())
    cached = original.checked_public(cached_kumo,digest,ids) if cached_kumo is not None else None
    old = original.SurfacePanelPredictor(root/'weights',cached=cached is not None,depth_weights=root/'depth')
    if cached is None:
        cached = old.engine.predict(sample['x'],sample['y'],query)
    field = original.neural(old.models,sample)
    field.update(original.local_controls(sample['x'],sample['y'],query),kumo=cached)
    estimator,coefficients = old.depth
    field['adapted'] = original.forecast(estimator,*original.inputs(sample))
    field['depth_corrected'] = prior.calibrated(field,query,coefficients)
    shared = json.loads(packet.SPEC.read_bytes())
    networks = prior.consensus.models(root/'training','none',shared['hashes'])
    field.update(prior.consensus.predict(networks,sample))
    field['consensus'] = prior.consensus.combine(field,query,shared['weights'])
    earlier = json.loads(prior.SPEC.read_bytes())
    forecasts,_ = population.additional(population.models(root,7,earlier['hashes']),sample)
    field.update(forecasts)
    cdf = extend(field,sample,spec['deploy'],nets=checked(root,spec))['antibody']
    if not np.isfinite(cdf).all():
        raise ValueError('Nonfinite antibody prediction')
    grid = original.GRID
    return dict(model='antibody',source=digest,ids=ids,markers=original.TARGETS,
                grid=grid,cdf=cdf,median=grid[(cdf<.5).sum(-1)])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('source',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--cached-kumo',type=Path)
    args = cli.parse_args()
    if args.output.exists() or args.output.suffix!='.npz':
        cli.error('Choose an unused .npz output')
    torch.set_num_threads(2)
    prediction = predict(args.root,args.source,args.cached_kumo)
    with args.output.open('xb') as stream:
        np.savez_compressed(stream,**prediction)
