"""Learn six conditional count distributions from raw and transferred cell features."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import rankdata

from scripts.repeat_five_component import project
from scripts.repeat_surface_score import GRID

MODES = ('joint','raw','learned','linear','pooled','rotated')
METHODS = ('tangent_source','tangent_marker','tangent_raw','tangent_learned',
           'tangent_linear','tangent_pooled','tangent_rotated','tangent_joint')


def kernel(left, right, linear=False):
    """Normalized two-hidden-layer ReLU tangent kernel on unit vectors."""
    similarity = (left @ right.T).clip(-1.,1.)
    if linear:
        return similarity
    # Snap identical rows before arccos, whose derivative diverges at one.
    similarity[similarity>1.-1.e-14] = 1.
    tangent = similarity
    for _ in range(2):
        angle = np.arccos(similarity.clip(-1.,1.))
        slope = 1.-angle/np.pi
        similarity = np.sin(angle)/np.pi + slope*similarity
        tangent = similarity + slope*tangent
    return tangent/3.


def solve(k, target):
    """Center training and query columns on the same support. Verify the raw system."""
    n = len(target)
    column = k[:n].mean(0)
    centered = k-column
    centered -= centered.mean(1,keepdims=True)
    rhs = target-target.mean(0)
    centered[np.diag_indices(n)] += .75
    weights = cho_solve(cho_factor(centered[:n]),rhs)
    intercept = target.mean(0)-column@weights
    error = k[:n]@weights + intercept + .75*weights-target
    gap = max(abs(error).max(),abs(weights.sum(0)).max())
    if not gap<1.e-9:
        raise ArithmeticError('Unverified kernel ridge fit')
    return k[n:]@weights+intercept,float(gap)


def coordinates(x, count):
    """Order support before queries, then normalize using the support scale."""
    dimension = x.shape[2]
    support = x[:,:count].reshape(-1,dimension)
    query = x[:,count:].reshape(-1,dimension)
    scale = np.sqrt(max(np.mean(np.sum(support**2,axis=1)),1.e-6))
    rows = np.vstack((support,query))/scale
    rows = np.column_stack((rows,np.ones(len(rows))))
    return rows/np.linalg.norm(rows,axis=1,keepdims=True)


def predict(x, features, y):
    """Only the support y values are supplied. Predict every query and all controls."""
    people, count, _ = y.shape
    if (not people or not count or y.shape[-1]!=6 or x.shape!=(people,x.shape[1],5)
            or x.shape[1]<=count or features.shape!=(*x.shape[:2],64)
            or not all(np.isfinite(v).all() for v in (x,features,y)) or x.min()<0 or y.min()<0):
        raise ValueError('Require visible cells, both encoders and complete paired counts')
    log = np.log1p(x.astype(float))
    z = (log-log.mean(1,keepdims=True))/log.std(1,keepdims=True,ddof=1).clip(.15)
    low = rankdata(x,axis=1,method='min')-1.
    high = rankdata(x,axis=1,method='max')
    raw = np.concatenate((z,(low+high)/x.shape[1]-1.,(high-low)/x.shape[1]),axis=2)
    raw = coordinates(raw,count)
    learned = coordinates(features,count)
    rolled = coordinates(np.concatenate([np.roll(a,1,axis=1) for a in
                                         (features[:,:count],features[:,count:])],axis=1),count)
    size = people*count
    held = x.shape[1]-count
    ids = np.r_[np.repeat(np.arange(people),count),np.repeat(np.arange(people),held)]
    target = (y[...,None]<=GRID[:-1]).reshape(size,-1).astype(float)
    estimates = []
    error = 0.
    k = np.empty((len(ids),size))
    for mode in MODES:
        transfer = rolled if mode=='rotated' else learned
        # A query-by-support matrix suffices. No query-by-query kernel is used.
        for start in range(0,len(ids),256):
            block = slice(start,start+256)
            linear = mode=='linear'
            if mode!='learned':
                k[block] = kernel(raw[block],raw[:size],linear)
            if mode!='raw':
                other = kernel(transfer[block],transfer[:size],linear)
                k[block] = other if mode=='learned' else .5*(other+k[block])
            if mode!='pooled':
                k[block] += .05*(ids[block,None]==ids[:size])*(1.+k[block])
        values,check = solve(k,target)
        projected,residual = project(values.reshape(-1,64))
        estimates.append(projected.reshape(people,held,6,64))
        error = max(error,check,residual)
    return np.stack(estimates,axis=1),error
