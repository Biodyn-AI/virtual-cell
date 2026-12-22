"""Calibrate rank forecasts separately using other historical cohorts."""
import numpy as np
from scripts.repeat_five_slopes import BASE,PENALTY,nested,score_error
from scripts.repeat_percentile_projection import project

DIRECT=('ordinal_mean','ordinal_unbalanced','ordinal_shuffle','ordinal_direct')
METHODS=DIRECT+('ordinal_fit_mean','ordinal_fit_unbalanced','ordinal_fit_shuffle','ordinal')


def features(x,rank):
    if (x.ndim!=3 or x.shape[1:]!=(6,127) or not len(x) or rank.shape!=(4,len(x),6)
            or not np.isfinite(x).all() or not (0<=rank.min()<=rank.max()<=1)
            or np.max(abs(rank.mean(1)-.5))>2.e-12):
        raise ValueError('Require four complete, aligned rank forecasts')
    return np.concatenate([x,rank.transpose(1,2,0)-.5],axis=2)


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
    weights=np.zeros((4,6,131))
    penalty=np.r_[PENALTY,np.full(4,.00001)]
    errors={}
    for j in range(4):
        ids=np.r_[BASE,127+j]
        cols=np.r_[ids,131]
        block=g[:,:,cols,:][:,:,:,cols]
        alpha,beta=16,64
        b,a,d=nested(block,penalty[ids],alpha,beta)
        error=score_error(block,penalty[ids],alpha,beta,b,a,d)
        if not np.isfinite(error) or error>1.e-10:
            raise ValueError('Failed a nested normal equation')
        errors[METHODS[j+4]]=error
        weights[j][:,ids]=b+a
    return weights,errors


def predict(x,weights):
    if (weights.shape!=(4,6,131) or x.ndim!=3 or x.shape[1:]!=(6,131)
            or not np.isfinite(weights).all() or not np.isfinite(x).all()):
        raise ValueError('Invalid prediction inputs')
    raw=.5+np.einsum('nmc,kmc->knm',x,weights)
    return np.stack([*(x[:,:,127:].transpose(2,0,1)+.5),*[project(v) for v in raw]])
