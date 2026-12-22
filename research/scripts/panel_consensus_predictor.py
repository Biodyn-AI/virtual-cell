"""Predict seven missing antibody distributions for one 128-reference, 768-query packet."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts import repeat_panel_consensus as consensus
from scripts import surface_panel_predictor as previous
from scripts.repeat_surface_depth_calibration import calibrated


SPEC = Path(__file__).resolve().parents[1]/'results/repeat_panel_consensus.json'


def read_packet(path):
    with np.load(path, allow_pickle=False) as archive:
        required = {'x', 'y', 'query'}
        allowed = required | {'ids', 'reference_ids', 'markers', 'backbone', 'total', 'eligible'}
        if not required <= set(archive.files) <= allowed or len(set(archive.files)) != len(archive.files):
            raise ValueError('Supply only a calibration packet with masked queries')
        sample = {name: archive[name] for name in required}
        previous.inputs(sample)
        ids = archive['ids'] if 'ids' in archive else np.arange(768)
        if len(sample['query']) != 768 or ids.shape != (768,) or len(set(ids)) != 768:
            raise ValueError('Expected 768 distinct query cells')
        if 'reference_ids' in archive:
            refs = archive['reference_ids']
            if refs.shape != (128,) or len(set(refs)) != 128 or not set(refs).isdisjoint(ids):
                raise ValueError('Expected 128 distinct reference cells separate from the queries')
        for key, names in [('backbone', previous.BACKBONE), ('markers', previous.TARGETS)]:
            if key in archive and not np.array_equal(archive[key], names):
                raise ValueError('Unexpected antibody column order')
    return dict(sample, ids=ids)


def predict(weights, source, depth_weights, consensus_weights, *, cached_kumo=None, spec_path=SPEC):
    sample = read_packet(source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    ids, query = sample['ids'], sample['query']
    public = previous.checked_public(cached_kumo, digest, ids) if cached_kumo is not None else None
    spec = json.loads(spec_path.read_text())
    if not all(np.isfinite(v) for v in spec['weights'].values()):
        raise ValueError('Expected finite consensus coefficients')
    nets = consensus.models(consensus_weights, 'none', spec['hashes'])
    old = previous.SurfacePanelPredictor(weights, cached=public is not None, depth_weights=depth_weights)
    if public is None:
        public = old.engine.predict(sample['x'], sample['y'], query)

    # Keep the two intermediate forecasts needed for consensus. Calling old.apply
    # would discard them and require running the same estimators a second time.
    field = previous.neural(old.models, sample)
    field.update(previous.local_controls(sample['x'], sample['y'], query), kumo=public)
    estimator, coefficients = old.depth
    field['adapted'] = previous.forecast(estimator, *previous.inputs(sample))
    field['depth_corrected'] = calibrated(field, query, coefficients)
    field.update(consensus.predict(nets, sample))
    cdf = consensus.combine(field, query, spec['weights'])
    if not np.isfinite(cdf).all():
        raise ValueError('Nonfinite consensus distribution')
    grid = previous.GRID
    return dict(source=digest, model=consensus.NOMINEE, ids=ids, markers=previous.TARGETS,
                cdf=cdf, grid=grid, median=grid[(cdf < .5).sum(-1)])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path, help='Original surface panel checkpoint directory')
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--depth-weights', type=Path, required=True, help='Folder containing depth_none.pt')
    parser.add_argument('--consensus-weights', type=Path, required=True, help='Folder with three new checkpoints')
    parser.add_argument('--spec', type=Path, default=SPEC, help='Consensus coefficients and checkpoint hashes')
    parser.add_argument('--cached-kumo', type=Path, help='Use a matching saved Kumo CDF for CPU replay')
    args = parser.parse_args(argv)
    if args.output.exists() or args.output.suffix != '.npz':
        parser.error('Choose an unused .npz output file')
    torch.set_num_threads(2)
    packet = predict(args.weights, args.input, args.depth_weights, args.consensus_weights,
                     cached_kumo=args.cached_kumo, spec_path=args.spec)
    with args.output.open('xb') as stream:
        np.savez_compressed(stream, **packet)


if __name__ == '__main__':
    main()
