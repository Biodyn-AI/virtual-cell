"""Learn centered corrections from six predicted protein distributions."""
import numpy as np

from scripts.repeat_five_component import project
from scripts.repeat_five_gating import WIDTH, valid
from scripts.repeat_surface_score import GRID

METHODS = ('cross_own', 'cross_other', 'cross_first', 'cross_shifted',
           'cross_weak', 'cross_strong', 'cross_half', 'cross_joint')


def features(p):
    """Three summaries per marker in normalized log-count coordinates."""
    spread = p*(1-p)
    return np.stack(((1-p)@WIDTH, spread@WIDTH, (spread*(1-2*p))@WIDTH), axis=-1)


def centered(x):
    blocks = x.reshape(-1,32,*x.shape[2:])
    return (blocks-blocks.mean(1,keepdims=True)).reshape(x.shape)


def design(inner, outer):
    train = centered(features(inner))
    scale = np.sqrt((train**2).mean((0,1))).clip(min=.001)
    query = centered(features(outer))
    return (train/scale).reshape(-1,18), (query/scale).reshape(-1,18), scale


def forecasts(inner, outer, y):
    """A person's held responses are absent. Each row is a probability curve."""
    n = len(y)
    if (not n or inner.shape!=(n,96,6,64) or outer.shape!=(n,32,6,64)
            or y.shape!=(n,96,6) or not valid(inner) or not valid(outer)
            or not np.isfinite(y).all() or y.min()<0):
        raise ValueError('Require complete inner blocks and outer predictions')
    x,q,scale = design(inner,outer)
    target = centered((y[...,None]<=GRID[:-1])-inner).reshape(len(x),6,64)
    shifted = np.roll(x.reshape(-1,32,18),1,axis=1).reshape(x.shape)
    markers = np.arange(18)//3
    weights = np.zeros((8,18,6,64))
    largest = 0.
    for j in range(6):
        own = markers==j
        for arm in (0,1,2,3,4,5,7):
            use = {0:own,1:~own,2:np.arange(18)%3==0}.get(arm,slice(None))
            train = np.where(own,x,shifted) if arm==3 else x[:,use]
            penalty = {4:.5,5:8.}.get(arm,2.)
            system = train.T@train/len(x)+penalty*np.eye(train.shape[1])
            coef = np.linalg.solve(system,train.T@target[:,j]/len(x))
            gradient = train.T@(train@coef-target[:,j])/len(x)+penalty*coef
            largest = max(largest,float(abs(gradient).max()))
            weights[arm,use,j] = coef
    weights[6] = .5*weights[7]
    estimates = []
    for coef in weights:
        delta = (q@coef.reshape(18,-1)).reshape(outer.shape)
        curves,gap = project((outer+delta).reshape(-1,64))
        largest = max(largest,gap,float(abs(delta.mean(1)).max()))
        estimates.append(curves.reshape(outer.shape))
    p = np.stack(estimates,axis=1)
    if not valid(p) or not largest<1.e-9:
        raise ArithmeticError('Unverified cross-marker correction')
    return p,weights,scale,largest
