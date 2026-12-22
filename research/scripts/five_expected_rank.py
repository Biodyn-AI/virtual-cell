"""Study 831. Conditional count distributions as evidence for relative ranks."""
from itertools import combinations

import numpy as np
from scipy.stats import rankdata

from scripts.repeat_five_slopes import BASE, PENALTY, nested, score_error
from scripts.repeat_percentile_projection import project

GRID=np.unique(np.r_[np.arange(16),np.round(np.geomspace(16,2048,49))]).astype(int)[:-1]
METHODS=tuple('expected_'+name for name in
              ('joint','local','query','twelve','no_interactions','rotated','strong','full'))


def center(x):
    return x-x.mean(0)


def expected(cdf,reference):
    """Integrate the mid-distribution function. The final category is an open tail."""
    if (cdf.ndim!=4 or cdf.shape!=(6,cdf.shape[1],6,64) or not cdf.shape[1]
            or reference.ndim!=2 or reference.shape[1]!=6 or not len(reference)
            or not np.isfinite(reference).all() or reference.min()<0
            or not 0<=cdf.min()<=cdf.max()<=1 or np.diff(cdf,axis=-1).min() < -1.e-12):
        raise ValueError('Invalid conditional curves or reference labels')
    mass=np.diff(cdf,axis=-1,prepend=0.,append=1.)
    marginal=mass.mean(1,keepdims=True)
    mid=marginal.cumsum(-1)-.5*marginal
    win=np.sum(mass*mid,axis=-1)
    ref=(reference[...,None]<=GRID).mean(0)
    observed=.5*(np.pad(ref,((0,0),(1,0)))+np.pad(ref,((0,0),(0,1)),constant_values=1.))
    against=np.sum(mass*observed,axis=-1)
    n=cdf.shape[1]
    scores=center(np.concatenate([win,against*((n-1)/n)]).transpose(1,2,0))
    residual=mid[0]-win[0,:,:,None]
    variance=(mass[0]*residual**2).sum(-1)
    third=(mass[0]*residual**3).sum(-1)
    return scores,center(np.stack([mass[0,:,:,0],variance,third],axis=-1))


def local_weights(x,y):
    """Two shrinkage levels, each supervised only by the local paired references."""
    eye=np.eye(12)
    def solve(x,y,start,penalty):
        a=x.transpose(0,2,1,3)
        t=y.transpose(0,2,1)[...,None]
        b=a.swapaxes(-1,-2)
        scale=penalty*x.shape[1]
        return np.linalg.solve(b@a+scale*eye,b@t+scale*start[...,None])[...,0]
    lab=solve(x.reshape(1,-1,6,12),y.reshape(1,-1,6),eye[0],.0001)
    return solve(x,y,lab,.002)


def reference_fit(y,blocks):
    people=len(y)
    rows=np.arange(people)[:,None]
    x=np.empty((people,128,6,12))
    t=np.empty((people,128,6))
    available=np.ones((people,128),bool)
    for ids,cdf in blocks:
        if (ids.shape!=(people,32) or ids.min()<0 or ids.max()>=128 or not available[rows,ids].all()
                or not np.diff(np.sort(ids,axis=1),axis=1).all()):
            raise ValueError('Invalid omitted reference block')
        available[rows,ids]=False
        keep=np.ones_like(available)
        keep[rows,ids]=False
        for i in range(people):
            x[i,ids[i]]=expected(cdf[i],y[i,keep[i]])[0]
        t[rows,ids]=(rankdata(y[rows,ids],axis=1)-.5)/32.-.5
    if available.any():
        raise ValueError('Uncovered reference rows')
    return local_weights(x,t)


def transform(cdf,y,weights,anchor):
    scores,aux=expected(cdf,y)
    local=np.einsum('nmk,mk->nm',scores,weights)
    joint=scores[...,0]
    products=[aux]+[center(aux*v[...,None]) for v in (joint,local,local-anchor)]
    features=np.concatenate([scores,local[...,None],*products],axis=-1)
    return np.stack([project(joint+.5),project(local+.5)]),features


def extend(previous,features):
    return np.concatenate([previous,features,np.roll(features,1,axis=0)],axis=-1)


def moments(x,y):
    rows=np.concatenate([x,y[:,:,None]-.5],axis=2).transpose(1,0,2).copy()
    return rows.transpose(0,2,1)@rows/len(x)


def fit(grams,exclude):
    """Keep 506's original fit first so the caller can verify exact reconstruction."""
    training=np.stack([m for site,m in grams.items() if site!=exclude])
    base=np.r_[BASE,127:181]
    prior=np.r_[PENALTY[BASE],np.full(20,.00001),np.full(34,.0001)]
    weights=np.zeros((7,6,249))
    worst=0.
    # Original, query, twelve, no interactions, rotated, strong, full.
    for i,count in enumerate((0,6,12,13,25,25,25)):
        extra=np.arange(count)+(224 if i==4 else 199)
        ids=np.r_[base,extra]
        cols=np.r_[ids,249]
        penalty=np.r_[prior,np.where(np.arange(count)<13,1.e-5,1.e-4)*(4. if i==5 else 1.)]
        block=training[:,:,cols,:][:,:,:,cols]
        b,a,d=nested(block,penalty,16,64)
        error=score_error(block,penalty,16,64,b,a,d)
        if not error<1.e-10:
            raise ArithmeticError('Nested ridge check failed')
        worst=max(worst,error)
        weights[i][:,ids]=b+a
    return weights,worst


def predict(x,weights):
    raw=.5+np.einsum('nmc,kmc->knm',x,weights)
    return np.stack([project(v) for v in raw])


def field(labels):
    if len(set(labels))!=len(labels) or any('+' in name for name in labels):
        raise ValueError('Repeated or ambiguous labels')
    names=list(labels)
    spec=[(i,i,1.) for i in range(len(labels))]
    for prefix,w in (('',.5),('25:',.25),('75:',.75)):
        for i,j in combinations(range(len(labels)),2):
            spec.append((i,j,w))
            names.append(prefix+labels[i]+'+'+labels[j])
    return names,np.asarray(spec)


def losses(p,y,spec):
    """Squared pair losses are quadratic in the two original error vectors."""
    a,b=spec[:,:2].astype(int).T
    w=spec[:,2]
    error=np.ascontiguousarray((p-y).transpose(2,0,1))
    gram=(error@error.transpose(0,2,1))/len(y)
    return gram[:,a,a]*w**2+gram[:,b,b]*(1-w)**2+2*w*(1-w)*gram[:,a,b]
