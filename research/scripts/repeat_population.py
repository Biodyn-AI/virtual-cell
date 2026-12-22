"""Adapt the forecast using errors observed by holding out parts of the local reference."""
from pathlib import Path
import hashlib

import numpy as np
import torch

from scripts.repeat_context_net import contextual
from scripts.repeat_population_learning import estimate
from scripts.repeat_surface_capture import CaptureEstimator
from scripts.repeat_surface_depth_calibration import load_difference
from scripts.repeat_surface_fusion import project
from scripts.repeat_surface_network import GRID
from scripts.repeat_surface_predict import inputs
from scripts.repeat_surface_score import WIDTHS


@torch.inference_mode()
def local_errors(nets,reference):
    """Predict all reference cells from disjoint 112-cell subsets in one batched pass."""
    if reference.shape!=(1,128,27):
        raise ValueError('One paired reference packet required')
    idx = torch.arange(128).reshape(8,16)
    keep = (torch.arange(128)[None,:]//16)!=torch.arange(8)[:,None]
    ref = reference.expand(8,-1,-1)[keep].reshape(8,112,27)
    held = reference[0,idx,:20]
    predictions = torch.stack([net(ref,held) for net in nets]).mean(0)
    actual = reference[0,:,20:].numpy()[...,None] <= GRID[:-1]
    return np.subtract(actual,predictions.numpy().reshape(128,7,64),dtype=float)


def local_terms(x,query,base,errors):
    """Local reference residuals can reveal marker bias and count-depth dependence."""
    ref = np.log1p(x.astype(float))
    center = ref.mean(0)
    scale = ref.std(0).clip(.30)
    def design(logged):
        delta = logged-center
        depth = np.median(delta,axis=1,keepdims=True)
        return np.c_[(delta-depth)/scale,depth]
    z = design(ref)
    z0 = z-z.mean(0)
    q = design(np.log1p(query.astype(float)))-z.mean(0)
    operator = np.linalg.solve(z0.T@z0+90*np.eye(z.shape[1]),z0.T)
    conditional = ((q@operator)@errors.reshape(len(z),-1)).reshape(base.shape)
    bias = np.broadcast_to(errors.mean(0),base.shape)
    v = base*(1-base)
    slope = v/np.maximum(v @ WIDTHS,.1)[...,None]
    residual = conditional @ WIDTHS
    return dict(local_bias=bias, local_depth=slope*residual[...,None],
                local_shift=slope*load_difference(conditional),local_shape=conditional,
                local_level=slope*(bias @ WIDTHS)[...,None],local_scale=4*v*bias)


def corrected(base,terms,weights):
    if set(terms)!=set(weights):
        raise ValueError('Unexpected population correction')
    estimate = base.astype(float,copy=True)
    for k,value in terms.items():
        estimate += weights[k]*value
    return project(estimate).astype('float32')


def models(root,sites,hashes):
    loaded = {}
    for mode in ('stable','spectrum','context'):
        path = (Path(root)/'context_none.pt' if mode=='context'
                else Path(root)/'training'/f'{mode}_{sites}.pt')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=hashes[path.name]:
            raise ValueError('Unexpected population checkpoint')
        net = CaptureEstimator(head='mixture')
        if mode=='context':
            net = contextual(net)
        net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        loaded[mode] = net.eval()
    return loaded


@torch.inference_mode()
def additional(nets,sample):
    ref,query = inputs(sample)
    field = {}
    local = [nets[k] for k in ('stable','spectrum')]
    for key in ('stable','spectrum'):
        field[key] = nets[key](ref,query)[0].numpy()
        field[key+'_bag'] = estimate(nets[key],ref,query)[0].numpy()
    field['context'] = nets['context'](ref,query)[0].numpy()
    field['short_context'] = torch.cat([nets['context'](ref,x) for x in query.split(32,1)],1)[0].numpy()
    field['large_mean'] = (field['stable_bag']+field['spectrum_bag'])/2
    return field,local_errors(local,ref)


def columns(field,sample,errors):
    """The same residual rule applies to all seven proteins."""
    updated = field['large_mean'].astype(float)
    earlier = field['consensus'].astype(float)
    base = .55*earlier+.45*updated
    terms = local_terms(sample['x'],sample['query'],base,errors)
    spread = base*(1-base)
    width = np.maximum(.10,spread @ WIDTHS)[...,None]
    slope = spread/width
    within = base-base.mean(0)
    terms.update(sharpness=spread*(2*base-1),offset=spread,
                 selective=spread*within,signal=within,signal_width=within*width)
    for k,delta in {'larger':updated-earlier,
                    'simulation':field['spectrum_bag']-updated,
                    'shrink':field['stable'].astype(float)-field['stable_bag'],
                    'context':field['context']-base,
                    'public':field['kumo']-base,
                    'previous':field['depth_corrected']-base}.items():
        terms[k] = delta
        terms[k+'_bias'] = np.broadcast_to(delta.mean(0),base.shape)
        terms[k+'_capture'] = slope*load_difference(delta)
        terms[k+'_shape'] = delta*(2*base-1)
        terms[k+'_width'] = delta*width
    return base,terms
