"""Calibrate sparse distribution forecasts using only a person's paired cells at inference."""
from hashlib import sha256

import numpy as np
from scipy.spatial.distance import cdist
import torch

from scripts.repeat_sparse_distill import new_model, sparse
from scripts.repeat_sparse_evaluate import MODES, arrays, load, predict
from scripts.repeat_surface_fusion import project, fit_residual
from scripts.repeat_surface_score import WIDTHS, GRID


def networks(folder,*,benchmarks=True):
    small,hashes = load(folder,benchmarks=benchmarks)
    students = {}
    for mode in MODES:
        path = folder/(mode+'_student.pt')
        digest = sha256(path.read_bytes()).hexdigest()
        if path.with_suffix('.sha256').read_text().split()!=[digest,path.name]:
            raise ValueError('Student checkpoint mismatch')
        hashes[path.stem] = digest
        weights = torch.load(path,weights_only=True,map_location='cpu')
        for branch in ('observed','distilled'):
            model = new_model()
            model.load_state_dict(weights[branch])
            students[mode+'_'+branch] = model.eval()
    return (small,students),hashes


@torch.inference_mode()
def crossfit(models,ref):
    if ref.shape!=(1,128,13) or not models:
        raise ValueError('Require 128 paired cells and trained predictors')
    mask = torch.arange(128)[None,:]//16!=torch.arange(8)[:,None]
    train = ref.expand(8,-1,-1)[mask].reshape(8,112,13)
    held = ref[:,:,:7].reshape(8,16,7)
    values = torch.stack([sparse(net,train,held) for net in models]).mean(0)
    forecast = values.reshape(128,6,64).numpy()
    truth = ref[0,:,7:].numpy()[...,None]<=GRID[:-1]
    return forecast,np.subtract(truth,forecast,dtype=float)


@torch.inference_mode()
def forecasts(models,sample):
    small,students = models
    field = predict(small,sample)
    ref,q = arrays(sample)
    for k,net in students.items():
        field[k] = sparse(net,ref,q)[0].numpy()
    for branch in ('observed','distilled'):
        field[branch] = (field['stable_'+branch]+field['spectrum_'+branch])/2
    for mode in MODES:
        field[mode+'_mean'] = (field[mode+'_observed']+field[mode+'_distilled'])/2
    field['student'] = (field['observed']+field['distilled'])/2
    field['starting'] = .75*field['student']+.25*field['small_mean']
    return field,*crossfit(list(students.values()),ref)


def columns(field,sample,reference,errors):
    """Estimate calibration errors conditional on the observed and predicted marker profiles."""
    base = field['starting'].astype(float)
    variance = base*(1-base)
    offset = base-base.mean(0)
    peak = 4*variance
    shape = 2*base-1
    slope = variance/np.maximum((variance@WIDTHS)[...,None],.10)
    effects = dict(location=variance,sharpness=variance*shape,variation=offset,selective=peak*offset)
    for tag in ('small_mean','auxiliary','observed','stable_mean','spectrum_mean'):
        delta = field[tag]-field['student']
        effects[tag] = delta
        effects[tag+'_mean'] = np.broadcast_to(delta.mean(0),base.shape)
        effects[tag+'_shape'] = delta*shape
    train = np.log1p(sample['x'].astype(float))
    query = np.log1p(sample['query'].astype(float))
    center = train.mean(0)
    scale = train.std(0).clip(.3)
    # A second kernel uses all six predicted distributions. It can group similar
    # profiles even when a noisy input makes their measured coordinates far apart.
    visible = np.exp(-cdist((query-center)/scale,(train-center)/scale,'sqeuclidean')/10)
    def embed(cdf):
        return (cdf*np.sqrt(WIDTHS)).reshape(len(cdf),-1)
    profile = np.exp(-cdist(embed(field['student']),embed(reference),'sqeuclidean')/.50)
    residual = (errors-errors.mean(0)).reshape(len(errors),-1)
    local = dict(bias=np.broadcast_to(errors.mean(0),base.shape))
    for k,w in [('visible',visible),('profile',profile),('joint',profile*visible)]:
        local[k] = ((w@residual)/(1+w.sum(1,keepdims=True))).reshape(base.shape)
    for k,difference in local.items():
        effects[k] = difference
        effects[k+'_peak'] = peak*difference
        effects[k+'_location'] = slope*(difference@WIDTHS)[...,None]
    return base,effects


def grams(base,terms,y):
    if base.shape!=(*y.shape,64) or y.shape[1]!=6:
        raise ValueError('Expected six aligned distributions')
    residual = (y[...,None]<=GRID[:-1])-base
    moments = []
    for j in range(6):
        block = np.stack([t[:,j] for t in (*terms.values(),residual)])
        features = (block*np.sqrt(WIDTHS)).reshape(len(block),-1)
        moments.append(features@features.T/len(base))
    return np.stack(moments)


def fit(names,groups):
    if not groups or any(not len(rows) for rows in groups.values()):
        raise ValueError('Missing historical calibration panels')
    gram = np.mean([np.mean(rows,0) for rows in groups.values()],0)
    if gram.shape!=(6,len(names)+1,len(names)+1) or not np.isfinite(gram).all():
        raise ValueError('Unexpected fitting moments')
    shared = fit_residual(names,gram.mean(0),.0003)
    common = np.array([shared[k] for k in names])
    slopes = []
    for g in gram:
        curvature = g[:-1,:-1]
        discrepancy = g[:-1,-1]-curvature@common
        slopes.append(common+np.linalg.solve(curvature+.003*np.eye(len(names)),discrepancy))
    return {name:v.tolist() for name,v in zip(names,np.array(slopes).T,strict=True)}


def risk(gram,names,coefficients):
    """Unprojected loss from historical moments. Deployment projects to a valid CDF."""
    vector = np.array([*[-np.asarray(coefficients[k]) for k in names],np.ones(6)]).T
    return np.einsum('mi,...mij,mj->...m',vector,gram,vector).mean(-1)


def correct(base,terms,weights):
    if set(terms)!=set(weights):
        raise ValueError('Different fitted correction')
    proposal = base.astype(float,copy=True)
    for name,value in terms.items():
        slope = np.array(weights[name])
        if slope.shape!=(6,) or not np.isfinite(slope).all():
            raise ValueError('Need six finite marker adjustments')
        proposal += slope[None,:,None]*value
    return project(proposal).astype(np.float32)
