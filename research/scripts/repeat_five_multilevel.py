"""Calibrate within-person deviations and participant means for each marker subset."""
import numpy as np

from scripts.repeat_five_fusion import validate
from scripts.repeat_five_orders import solve
from scripts.repeat_five_pattern import BITS, ORDER, W, probabilities, project

METHODS = ('multi_tied','multi_strong','multi_weak','multi_direct','multi_no_public',
           'multi_no_net','multi_product','multilevel')


def moments(p,codes):
    validate(p)
    n = p.shape[1]
    if codes.shape!=(n,) or codes.dtype.kind not in 'ui' or codes.min()<0 or codes.max()>63:
        raise ValueError('Require integer response codes 0 through 63')
    z = np.concatenate([p@W,W[codes][None]])[:,:,1:].transpose(2,0,1).copy()
    center = z.mean(2,keepdims=True)
    z -= center
    return np.stack([center@center.transpose(0,2,1),z@z.transpose(0,2,1)/n])


def fit(grams,exclude):
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown cohort')
    training = [g for k,g in grams.items() if k!=exclude]
    if not training:
        raise ValueError('No training studies')
    g = np.mean(training,axis=0)
    if g.shape!=(2,63,37,37) or not np.isfinite(g).all():
        raise ValueError('Incomplete training matrices')
    weights = np.zeros((7,2,63,36))
    for k,penalty in enumerate((.0001,.001,.00001,None,.0001,.0001,.0001)):
        ids = np.arange(36)
        if k==4:
            ids = ids[:34]
        elif k==5:
            ids = np.r_[:26,34:36]
        cols = np.r_[ids,36]
        # The tied control penalizes just one model on the sum of both Grams.
        for j,block in enumerate(g.sum(0,keepdims=True) if k==0 else g):
            if penalty is None:
                h = block[:,:-1,:-1]+.0001*np.eye(36)
                weights[k,j] = np.linalg.solve(h,block[:,:-1,-1:])[:,:,0]
                continue
            for order in range(1,7):
                pos = np.flatnonzero(ORDER[1:]==order)
                weights[k,j][np.ix_(pos,ids)] = solve(block[np.ix_(pos,cols,cols)],penalty)
    weights[0,1] = weights[0,0]
    return weights


def predict(p,weights):
    validate(p)
    if weights.shape!=(7,2,63,36) or not np.isfinite(weights).all():
        raise ValueError('Invalid coefficients')
    x = (p@W)[:,:,1:]
    mu = x.mean(1,keepdims=True)
    within = x-mu
    out = np.empty((8,p.shape[1],64))
    for k,(center,change) in enumerate(weights):
        values = np.empty((p.shape[1],64))
        values[:,0] = .125
        values[:,1:] = np.einsum('ak,kna->na',center,mu)+np.einsum('ak,kna->na',change,within)
        out[k if k<6 else -1] = project(values@W.T)
    out[-2] = probabilities(out[-1]@BITS)
    return out
