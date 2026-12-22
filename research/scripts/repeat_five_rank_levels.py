"""Calibrate the threshold and within-group parts of a learned protein rank."""
import numpy as np

from scripts.repeat_five_slopes import BASE,PENALTY,nested,score_error
from scripts.repeat_pattern_target import BITS
from scripts.repeat_percentile_projection import project

METHODS=('levels_raw','levels_bit','levels_fit_bit','levels_fit_side','levels_fit_tied',
         'levels_fit_shuffle','levels_fit_pooled','rank_levels')


def features(x,p,rank,rng):
    if (x.ndim!=3 or x.shape[1:]!=(6,127) or not len(x) or rank.shape!=x.shape[:2]
            or p.shape!=(len(x),64) or not np.isfinite(x).all()
            or not (0<=rank.min()<=rank.max()<=1 and 0<=p.min()<=p.max()<=1.+2.e-12)
            or np.max(abs(p.sum(1)-1.))>2.e-12 or np.max(abs(rank.mean(0)-.5))>2.e-12):
        raise ValueError('Require matching complete probabilities, ranks and earlier design')
    high=p@BITS
    bit=.5*(high-high.mean(0))
    side=rank-.5-bit
    # Keep the six deviations together when breaking the cell pairing.
    controls=np.stack([bit,side,rank-.5,rng.permutation(side)],axis=2)
    return np.concatenate([x,controls],axis=2)


def moments(x,y):
    if (x.ndim!=3 or x.shape[1:]!=(6,131) or not len(x) or y.shape!=x.shape[:2]
            or not np.isfinite(x).all() or not (0<=y.min()<=y.max()<=1)):
        raise ValueError('Invalid rank design')
    rows=np.concatenate([x,y[:,:,None]-.5],axis=2).transpose(1,0,2).copy()
    return rows.transpose(0,2,1)@rows/len(x)


def original(g):
    cols=np.r_[:127,131]
    return g[:,cols,:][:,:,cols]


def fit(grams,exclude):
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown cohort')
    g=np.stack([v for k,v in grams.items() if k!=exclude])
    if g.shape[1:]!=(6,132,132) or not np.isfinite(g).all():
        raise ValueError('Invalid training block')
    weights=np.zeros((6,6,131))
    penalty=np.r_[PENALTY,np.full(4,.00001)]
    errors={}
    for j,extra in enumerate(([127],[128],[129],[127,130],[127,128],[127,128])):
        ids=np.r_[BASE,extra]
        cols=np.r_[ids,131]
        block=g[:,:,cols,:][:,:,:,cols]
        alpha,beta=(None,None) if j==4 else (16,64)
        b,a,d=nested(block,penalty[ids],alpha,beta)
        error=score_error(block,penalty[ids],alpha,beta,b,a,d)
        if not np.isfinite(error) or error>1.e-10:
            raise ValueError('Failed a nested normal equation')
        errors[METHODS[j+2]]=error
        weights[j][:,ids]=b+a
    return weights,errors


def predict(x,weights):
    if (weights.shape!=(6,6,131) or x.ndim!=3 or x.shape[1:]!=(6,131)
            or not np.isfinite(weights).all() or not np.isfinite(x).all()):
        raise ValueError('Invalid prediction inputs')
    raw=.5+np.einsum('nmc,kmc->knm',x,weights)
    return np.stack([x[:,:,129]+.5,x[:,:,127]+.5,*[project(v) for v in raw]])
