"""One-donor command for the family 211 calibrated surface-count predictor."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts import panel_consensus_predictor as prior
from scripts import repeat_panel_consensus as consensus
from scripts import surface_panel_predictor as previous
from scripts.repeat_population import additional, columns, corrected, models
from scripts.repeat_surface_depth_calibration import calibrated


SPEC = prior.SPEC.parent/'repeat_population_fit.json'


def apply(field,sample,forecasts,errors,weights):
    output = dict(field,**forecasts)
    base,terms = columns(output,sample,errors)
    output['starting_mean'] = base.astype('float32')
    output['population'] = corrected(base,terms,weights)
    return output


def predict(root,source,cached_kumo=None,spec_path=SPEC):
    sample = prior.read_packet(source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    ids,query = sample['ids'],sample['query']
    public = previous.checked_public(cached_kumo,digest,ids) if cached_kumo is not None else None
    spec = json.loads(spec_path.read_bytes())
    old = previous.SurfacePanelPredictor(root/'weights',cached=public is not None,depth_weights=root/'depth')
    if public is None:
        public = old.engine.predict(sample['x'],sample['y'],query)
    field = previous.neural(old.models,sample)
    field.update(previous.local_controls(sample['x'],sample['y'],query),kumo=public)
    estimator,coefficients = old.depth
    field['adapted'] = previous.forecast(estimator,*previous.inputs(sample))
    field['depth_corrected'] = calibrated(field,query,coefficients)
    shared = json.loads(prior.SPEC.read_bytes())
    networks = consensus.models(root/'training','none',shared['hashes'])
    field.update(consensus.predict(networks,sample))
    field['consensus'] = consensus.combine(field,query,shared['weights'])
    forecasts,errors = additional(models(root,7,spec['hashes']),sample)
    cdf = apply(field,sample,forecasts,errors,spec['weights']['deploy'])['population']
    if not np.isfinite(cdf).all():
        raise ValueError('Nonfinite population forecast')
    grid = previous.GRID
    return dict(model='population',source=digest,ids=ids,markers=previous.TARGETS,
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
    result = predict(args.root,args.source,args.cached_kumo)
    with args.output.open('xb') as stream:
        np.savez_compressed(stream,**result)
