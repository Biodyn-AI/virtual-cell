"""Calibrate distributions using reference cells with similar predicted antibody profiles."""
import numpy as np
from scipy.spatial.distance import cdist
import torch

from scripts.repeat_surface_depth_calibration import load_difference
from scripts.repeat_surface_fusion import project, fit_residual
from scripts.repeat_surface_predict import inputs
from scripts.repeat_surface_score import WIDTHS, GRID


@torch.inference_mode()
def crossfit(nets,reference):
    """For each of eight blocks, predict its 16 labeled cells from the other 112."""
    if reference.shape!=(1,128,27):
        raise ValueError('Expected one full reference')
    train = torch.arange(128)[None,:]//16!=torch.arange(8)[:,None]
    support = reference.expand(8,-1,-1)[train].reshape(8,112,27)
    held = reference[:,:,:20].reshape(8,16,20)
    prediction = torch.stack([net(support,held) for net in nets]).mean(0)
    prediction = prediction.reshape(128,7,64).numpy()
    observed = reference[0,:,20:].numpy()[...,None]<=GRID[:-1]
    return prediction,np.subtract(observed,prediction,dtype=float)


@torch.inference_mode()
def additional(nets,sample):
    ref,query = inputs(sample)
    field = {k:net(ref,query)[0].numpy() for k,net in nets.items()}
    field['continued'] = (field['stable_joint']+field['spectrum_joint'])/2
    field['marker'] = (field['stable_marker']+field['spectrum_marker'])/2
    predictions,errors = crossfit([nets['stable_marker'],nets['spectrum_marker']],ref)
    return field,predictions,errors


def similarities(x,query,ref,forecast,errors):
    """Smooth centered residuals using visible profiles and marker-specific CDF distances."""
    train = np.log1p(x.astype(float))
    center = train.mean(0)
    scale = train.std(0).clip(.3)

    def coordinates(values):
        delta = values-center
        depth = np.median(delta,axis=1,keepdims=True)
        return np.c_[(delta-depth)/scale,depth*2]

    z = coordinates(train)
    q = coordinates(np.log1p(query.astype(float)))
    shared = np.exp(-cdist(q,z,'sqeuclidean')/36)
    residual = errors-errors.mean(0)
    output = {key:np.empty_like(forecast,dtype=float) for key in ('visible','predicted','both')}
    for k in range(7):
        a,b = forecast[:,k]*np.sqrt(WIDTHS),ref[:,k]*np.sqrt(WIDTHS)
        target = np.exp(-cdist(a,b,'sqeuclidean')/.12)
        for key,weights in [('visible',shared),('predicted',target),('both',target*shared)]:
            # One zero-residual pseudo-observation prevents extrapolation in sparse regions.
            output[key][:,k] = (weights@residual[:,k])/(1+weights.sum(1,keepdims=True))
    return output


def columns(field,x,query,ref,errors):
    earlier = field['consensus'].astype(float)
    marker = field['marker'].astype(float)
    base = .55*earlier+.45*marker
    variance = base*(1-base)
    width = np.maximum(.10,variance@WIDTHS)[...,None]
    slope = variance/width
    offset = base-base.mean(0)
    terms = dict(sharpness=variance*(2*base-1),location=variance,variation=offset,
                 selective=variance*offset,thickness=width*offset)
    local = similarities(x,query,ref,marker,errors)
    local['bias'] = np.broadcast_to(errors.mean(0),base.shape)
    for k,residual in local.items():
        terms[k] = residual
        terms[k+'_peak'] = 4*variance*residual
        terms[k+'_location'] = slope*(residual@WIDTHS)[...,None]
    for k,other in [('network',marker),('joint',field['continued']),('spectrum',field['spectrum_marker']),
                    ('stable',field['large_mean']),('public',field['kumo']),('context',field['context']),
                    ('depth',field['depth_corrected']),('contrast',field['contrast']),
                    ('background',field['background']),('thinning',field['thinning'])]:
        difference = other-earlier
        terms[k] = difference
        terms[k+'_mean'] = np.broadcast_to(difference.mean(0),base.shape)
        terms[k+'_shared'] = slope*load_difference(difference)
        terms[k+'_shape'] = (2*base-1)*difference
    return base,terms


def fit(names,groups):
    """Give each acquisition equal weight and shrink marker slopes to the shared solution."""
    if len(groups)<2 or any(not len(rows) for rows in groups.values()):
        raise ValueError('Require at least two historical sites')
    gram = np.mean([np.mean(rows,0) for rows in groups.values()],0)
    if gram.shape!=(7,len(names)+1,len(names)+1) or not np.isfinite(gram).all():
        raise ValueError('Incomplete training moments')
    shared = fit_residual(names,gram.mean(0),.0002)
    coefficients = np.array([shared[k] for k in names])
    slopes = []
    for g in gram:
        curvature = g[:-1,:-1]
        discrepancy = g[:-1,-1]-curvature@coefficients
        change = np.linalg.solve(curvature+.002*np.eye(len(names)),discrepancy)
        slopes.append(coefficients+change)
    return {k:v.tolist() for k,v in zip(names,np.array(slopes).T,strict=True)}


def correct(base,terms,weights):
    if set(terms)!=set(weights):
        raise ValueError('Changed antibody correction')
    proposal = base.astype(float,copy=True)
    for k,t in terms.items():
        weight = np.asarray(weights[k],dtype=float)
        if weight.shape!=(7,) or not np.isfinite(weight).all():
            raise ValueError('Invalid marker weights')
        proposal += weight[None,:,None]*t
    return project(proposal).astype('float32')
