"""Predict seven missing protein distributions in a 768-cell query panel from one donor."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.repeat_surface_baselines import local_models
from scripts.repeat_surface_data import BACKBONE, TARGETS
from scripts.repeat_surface_fusion import predict
from scripts.repeat_surface_network import GRID
from scripts.repeat_surface_predict import WEIGHTS, forecast, inputs, load_weights, predict as neural

SPEC = Path(__file__).resolve().parents[1] / 'results/repeat_surface_fusion_future.json'
DEPTH_SPEC = SPEC.with_name('repeat_surface_depth_coefficients.json')


def depth_components(folder, path=DEPTH_SPEC):
    from scripts.repeat_surface_depth_issue import load_model
    spec = json.loads(path.read_text())
    if hashlib.sha256((folder/'depth_none.pt').read_bytes()).hexdigest() != spec['network_sha256']:
        raise ValueError('The depth checkpoint and correction were not released together')
    return load_model(folder), spec['depth_corrected']


def local_controls(x, y, query):
    controls = {}
    for key, estimates in local_models(x, y, query):
        if key in {'marginal', 'ridge_cdf_100', 'ridge_normal_100'}:
            controls[key] = estimates.astype('float32')
        if len(controls) == 3:
            break
    return controls


def checked_public(path, digest, ids):
    with np.load(path) as bank:
        if bank['source'] != digest or not np.array_equal(bank['ids'], ids):
            raise ValueError('Kumo inputs do not match the query panel')
        cdf = bank['cdf']
    if (cdf.shape != (768, 7, len(GRID)-1) or not np.isfinite(cdf).all()
            or cdf.min() < 0 or cdf.max() > 1 or np.diff(cdf).min() < -1e-6):
        raise ValueError('Invalid Kumo distribution')
    return cdf


class SurfacePanelPredictor:
    def __init__(self, weights, cached=False, depth_weights=None):
        self.spec = json.loads(SPEC.read_text())
        self.depth = depth_components(depth_weights) if depth_weights is not None else None
        self.models = {k: load_weights(weights, k) for k in WEIGHTS if k not in ('control', 'noshift')}
        self.engine = None
        if not cached:
            from scripts.repeat_surface_fast import Regressor
            self.engine = Regressor()

    def apply(self, source, cached=None):
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        with np.load(source) as sample:
            x, y, query = (sample[k] for k in ('x', 'y', 'query'))
            reference, queries = inputs(sample)
            ids = sample['ids'] if 'ids' in sample else np.arange(len(query))
            if len(query) != 768 or ids.shape != (768,) or len(set(ids)) != 768:
                raise ValueError('Supply exactly 768 distinct query cells')
            if 'reference_ids' in sample and not set(ids).isdisjoint(sample['reference_ids']):
                raise ValueError('Calibration and query cells overlap')
            if 'backbone' in sample and sample['backbone'].tolist() != list(BACKBONE):
                raise ValueError('Unexpected order for 20 input antibodies')
            if 'markers' in sample and sample['markers'].tolist() != list(TARGETS):
                raise ValueError('Unexpected order for seven reference targets')
            distributions = neural(self.models, sample)
        if cached is None and self.engine is None:
            raise ValueError('A cached Kumo forecast is required in CPU mode')
        public = (checked_public(cached, digest, ids) if cached is not None
                  else self.engine.predict(x, y, query))
        distributions.update(local_controls(x, y, query), kumo=public)
        selected = {k: distributions[k] for k in self.spec['required']}
        if self.depth is None:
            label = self.spec['proposal']
            output = predict(selected, query, self.spec['weights']).astype('float32')
        else:
            from scripts.repeat_surface_depth_calibration import calibrated
            estimator, correction = self.depth
            selected['adapted'] = forecast(estimator, reference, queries)
            label = 'depth_corrected'
            output = calibrated(selected, query, correction)
        return dict(source=digest, model=label, ids=ids, markers=TARGETS,
                    cdf=output, grid=GRID, median=GRID[(output < .5).sum(-1)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--cached-kumo', type=Path, help='Use a saved per-donor Kumo CDF for CPU replay')
    parser.add_argument('--depth-weights', type=Path, help='Use family 209 with its depth_none.pt folder')
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != '.npz':
        parser.error('Choose an unused .npz output file')
    torch.set_num_threads(2)
    predictor = SurfacePanelPredictor(args.weights, cached=args.cached_kumo is not None,
                                      depth_weights=args.depth_weights)
    np.savez_compressed(args.output, **predictor.apply(args.input, args.cached_kumo))
