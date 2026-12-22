"""Calibrate the new laboratory-balanced models on predictions excluding each UK study."""
from pathlib import Path
import hashlib

import numpy as np
import torch

from scripts.repeat_surface_capture import CaptureEstimator
from scripts.repeat_surface_depth_calibration import load_difference
from scripts.repeat_surface_fusion import fit_residual, project
from scripts.repeat_surface_predict import forecast, inputs
from scripts.repeat_surface_score import WIDTHS


MODES = ('contrast', 'background', 'thinning')
NOMINEE = 'consensus'


def models(folder, excluded, hashes):
    nets = {}
    for mode in MODES:
        path = Path(folder)/f'{mode}_{excluded}.pt'
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[path.name]:
            raise ValueError('Wrong training checkpoint')
        net = CaptureEstimator(head='mixture')
        net.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
        nets[mode] = net.eval()
    return nets


def predict(nets, sample):
    reference, query = inputs(sample)
    return {key:forecast(nets[key], reference, query) for key in MODES}


def previous(cdf):
    return .70*cdf['depth_corrected'].astype(float) + .30*cdf['adapted']


def columns(cdf, x):
    """Distinguish changes in distribution shape, level and shared capture."""
    earlier = previous(cdf)
    network = np.mean([cdf[k] for k in MODES], axis=0, dtype=float)
    base = .5*(earlier+network)
    variance = base*(1-base)
    width = np.maximum(variance @ WIDTHS, .10)[..., None]
    slope = variance/width
    log = np.log1p(x.astype(float))
    depth = np.median(log-np.median(log, axis=0), axis=1)
    depth = ((depth-depth.mean())/max(depth.std(), .15)).clip(-3, 3)[:, None, None]
    centered = base-base.mean(0)
    terms = dict(intensity=depth*variance, location=variance, sharpness=variance*(2*base-1),
                 variation=centered, selective=centered*variance,
                 thickness=centered*width, intensity_shape=depth*variance*(2*base-1))
    # A shift in the other six predicted markers may represent a cell-wide
    # measurement discrepancy. No other marker's measured query count is used.
    contrasts = dict(network=network-earlier, previous=cdf['adapted']-cdf['depth_corrected'].astype(float),
                     thinning=cdf['thinning']-network, background=cdf['background']-network,
                     local=cdf['kumo']-earlier)
    for name, diff in contrasts.items():
        terms[name] = diff
        terms[name+'_bias'] = np.broadcast_to(diff.mean(0), diff.shape)
        terms[name+'_shared'] = slope*load_difference(diff)
        terms[name+'_shape'] = diff*(2*base-1)
        terms[name+'_width'] = diff*width
    return base, terms


def fit(names, matrices):
    if set(matrices) != {'Oxford', 'Cambridge'} or not all(len(m) for m in matrices.values()):
        raise ValueError('Require both historical UK studies only')
    gram = np.mean([np.mean(matrices[site], axis=0) for site in ('Oxford','Cambridge')], axis=0)
    return fit_residual(names, gram, .0002)


def combine(cdf, query, weights):
    estimates, terms = columns(cdf, query)
    if set(terms) != set(weights):
        raise ValueError('Coefficients do not match feature definitions')
    for key, value in terms.items():
        estimates += weights[key]*value
    return project(estimates).astype('float32')
