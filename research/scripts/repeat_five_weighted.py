"""Cross-cohort calibration of the variance-weighted pair model alongside the previous ensemble."""
import numpy as np

from scripts.repeat_five_contextual import corrections
from scripts.repeat_five_pattern import BITS, ORDER, W, probabilities, project

METHODS = ('curvature_unit','curvature_mean','curvature_rotated','curvature_linear',
           'curvature_pair','curvature_continuous','curvature_product','curvature')


def features(p):
    base = corrections(p[:36])
    if (len(p)!=45 or not (0<=p[36:].min()<=p[36:].max()<=1.+2.e-12)
            or not np.allclose(p[36:].sum(2),1.,atol=2.e-11,rtol=0.)):
        raise ValueError('Require 36 original forecasts, within_all and eight new estimates')
    # The pair forecast already has a linear coefficient among the original columns.
    hinges = p[[37,38,39,44,27,36]]
    terms = np.maximum(0.,hinges[:,None]-np.array([.02,.08,.25])[None,:,None,None])
    terms -= terms.mean(-1,keepdims=True)
    return np.concatenate([p[:36],base,p[[37,38,39,44,36]],terms.reshape(18,*p.shape[1:])])


def reduce(g):
    prior = np.r_[:92,115]
    return g[:,:,prior,:][:,:,:,prior]


def moments(p,codes):
    x = features(p)
    n = p.shape[1]
    if codes.shape!=(n,) or codes.dtype.kind not in 'ui' or codes.min()<0 or codes.max()>63:
        raise ValueError('Require integer response codes 0 through 63')
    coord = np.concatenate([x@W,W[codes][None]])
    g = np.empty((2,6,116,116))
    for j in range(6):
        group = coord[:,:,ORDER==j+1]
        mu = group.mean(1)
        deviation = (group-mu[:,None]).reshape(116,-1)
        g[0,j] = mu@mu.T
        g[1,j] = deviation@deviation.T/n
    return g


def fit(grams,exclude):
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown excluded cohort')
    training = [v for k,v in grams.items() if k!=exclude]
    if not training:
        raise ValueError('No training cohorts')
    g = np.mean(training,axis=0)
    if g.shape!=(2,6,116,116) or not np.isfinite(g).all():
        raise ValueError('Invalid cross-products')
    weights = np.zeros((7,2,6,115))
    menus = ([92,97,98,99],[93,100,101,102],[94,103,104,105],[95],
             [109,110,111],[96,112,113,114],[95,106,107,108])
    for j,new in enumerate(menus):
        ids = np.r_[:92,new]
        direct = (ids<36)|((ids>=92)&(ids<97))
        ridge = np.diag(np.where(direct,.0001,.0003))
        for t in (0,1):
            for levels in ([0],[1],[2,3,4,5]):
                gram = g[t,levels].sum(0)
                coef = np.linalg.solve(gram[np.ix_(ids,ids)]+ridge,gram[ids,-1])
                weights[j,t][np.ix_(levels,ids)] = coef
    return weights


def predict(p,weights):
    if weights.shape!=(7,2,6,115) or not np.isfinite(weights).all():
        raise ValueError('Invalid coefficients')
    x = features(p)
    coord = (x@W)[:,:,1:]
    mu = coord.mean(1)
    out = np.empty((8,p.shape[1],64))
    for i,theta in enumerate(weights):
        center,change = theta[:,ORDER[1:]-1,:]
        values = np.empty((p.shape[1],64))
        values[:,0] = .125
        values[:,1:] = (np.einsum('ak,kna->na',change,coord)+
                        np.einsum('ak,ka->a',center-change,mu))
        out[i if i<6 else -1] = project(values@W.T)
    out[-2] = probabilities(out[-1]@BITS)
    return out
