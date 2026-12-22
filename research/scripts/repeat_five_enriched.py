"""Calibrate within-side and threshold forecasts only on out-of-cohort responses."""
import numpy as np

from scripts.repeat_five_fusion import validate
from scripts.repeat_five_orders import solve
from scripts.repeat_five_pattern import BITS, ORDER, W, probabilities, project

METHODS = ('continuous_off','continuous_shuffle','continuous_single','continuous_pairs',
           'continuous_no_pair','continuous_no_public','continuous_product','continuous')


def _check(p):
    validate(p[:36])
    extra = p[36:]
    if (len(extra)!=8 or not (0<=extra.min()<=extra.max()<=1.+2.e-12)
            or not np.allclose(extra.sum(2),1.,atol=2.e-11,rtol=0.)):
        raise ValueError('Require eight extra normalized direct forecasts')


def moments(p,codes):
    _check(p)
    if codes.shape!=(p.shape[1],) or codes.dtype.kind not in 'ui' or codes.min()<0 or codes.max()>63:
        raise ValueError('Require integer response codes 0 through 63')
    z = np.concatenate([p@W,W[codes][None]])[:,:,1:].transpose(2,0,1).copy()
    center = z.mean(2,keepdims=True)
    z -= center
    return np.stack([center@center.transpose(0,2,1),z@z.transpose(0,2,1)/p.shape[1]])


def reduce(g):
    """Retain the original 36 forecasts and response for replay of the preceding calibration."""
    subset = np.r_[:36,44]
    return g[:,:,subset,:][:,:,:,subset]


def fit(grams,exclude):
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown cohort')
    training = [g for k,g in grams.items() if k!=exclude]
    if not training:
        raise ValueError('No training studies')
    g = np.mean(training,axis=0)
    if g.shape!=(2,63,45,45) or not np.isfinite(g).all():
        raise ValueError('Incomplete training matrices')
    weights = np.zeros((7,2,63,44))
    # Each control uses just one new direct estimate. No previously calibrated
    # prediction can be an input because its fit may include this study's outcomes.
    for k,index in enumerate((36,37,38,39,43,43,43)):
        ids = np.r_[:36,index]
        if k==4:
            ids = ids[ids!=27]
        elif k==5:
            ids = ids[(ids!=34)&(ids!=35)]
        cols = np.r_[ids,44]
        for j,block in enumerate(g):
            for order in range(1,7):
                pos = np.flatnonzero(ORDER[1:]==order)
                weights[k,j][np.ix_(pos,ids)] = solve(block[np.ix_(pos,cols,cols)],.0001)
    return weights


def predict(p,weights):
    _check(p)
    if weights.shape!=(7,2,63,44) or not np.isfinite(weights).all():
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
