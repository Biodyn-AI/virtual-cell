"""Adapt rank calibration to the amount of nearby paired evidence."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from scripts.repeat_five_diversity import SOURCES
from scripts.repeat_five_slopes import BASE,PENALTY,nested,score_error
from scripts.repeat_percentile_projection import project

METHODS=('support_global','support_no_personal','support_no_peers','support_no_residual',
         'support_local','support_rotated','support_strong','support')


def context(x,y,query,person):
    """Use only the reference counts for the six hidden markers."""
    if (x.ndim!=3 or x.shape[1:]!=(128,5) or len(x)<2 or y.shape!=(len(x),128,6)
            or query.ndim!=2 or query.shape[1]!=5 or not len(query)
            or not 0<=person<len(x) or any(t.dtype.kind not in 'iu' or t.min()<0
                                           for t in (x,y,query))):
        raise ValueError('Require integer panel counts and an eligible person')
    scores=(rankdata(y,axis=1)-64.5)/128.
    terms=np.empty((len(query),6,6))
    exact=np.zeros(len(query),bool)
    same=np.arange(len(x))==person
    visible=2.*np.sqrt(query+.375)
    for j,(keep,k) in enumerate([(same,1.),(~same,8.)]):
        ref=2.*np.sqrt(x[keep].reshape(-1,5)+.375)
        d=cdist(visible,ref,'sqeuclidean')
        exact|=(d==0.).any(1)
        # Reuse the distance buffer for kernel weights.
        d*=-.5
        np.exp(d,out=d)
        total=d.sum(1,keepdims=True)
        terms[:,:,j]=total/(total+k)
        terms[:,:,j+2]=(d@scores[keep].reshape(-1,6))/(total+k)
    med=np.median(x[person].sum(1))
    terms[:,:,4]=med/(med+64.)
    for j,values in enumerate(y[person].T):
        counts=np.unique(values,return_counts=True)[1]
        terms[:,j,5]=((counts/128.)**3).sum()
    return terms,exact


def features(x,p,c):
    """Append the signed local terms and the rotated control, separately centered."""
    if (x.ndim!=3 or x.shape[1:]!=(6,127) or c.shape!=(len(x),6,6)
            or p.shape!=(len(SOURCES),len(x),6) or not len(x)
            or not np.isfinite(x).all() or not np.isfinite(c).all()
            or not (0<=p.min()<=p.max()<=1) or np.max(abs(p.mean(1)-.5))>2.e-12):
        raise ValueError('Misaligned or invalid direct estimates')
    rank={k:v-.5 for k,v in zip(SOURCES,p,strict=True)}
    a=(rank['schedule_direct']+rank['sweep_direct']+rank['cumulative_direct'])/3.
    # Columns 95,96 and 100,101 are the tie-aware and adjusted public
    # forecasts respectively, as assembled in repeat_five_hybrid.extend.
    directions=np.stack([a,x[:,:,95]-a,x[:,:,96]-a,x[:,:,100]-x[:,:,95],
                         x[:,:,101]-x[:,:,96],rank['reconcile_long']-a,
                         rank['sweep_direct']-a,rank['cumulative_direct']-a],axis=2)
    extra=[]
    for group,indices in [(c,(0,1,4,5)),(np.roll(c,1,axis=0),(0,1))]:
        for j in indices:
            extra.append(directions*group[:,:,j,None])
        extra.append(group[:,:,2:4]-a[:,:,None]*group[:,:,:2])
    raw=np.concatenate(extra,axis=2)
    return np.concatenate([x,p.transpose(1,2,0)-.5,raw-raw.mean(0)],axis=2)


def moments(x,y):
    if (x.ndim!=3 or x.shape[1:]!=(6,199) or not len(x) or y.shape!=x.shape[:2]
            or not np.isfinite(x).all() or not (0<=y.min()<=y.max()<=1)):
        raise ValueError('Invalid rank design')
    rows=np.concatenate([x,y[:,:,None]-.5],axis=2).transpose(1,0,2).copy()
    return rows.transpose(0,2,1)@rows/len(x)


def original(g):
    cols=np.r_[:127,199]
    return g[:,cols,:][:,:,cols]


def fit(grams,exclude):
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown cohort')
    g=np.stack([v for k,v in grams.items() if k!=exclude])
    if g.shape[1:]!=(6,200,200) or not np.isfinite(g).all():
        raise ValueError('Invalid training block')
    weights=np.zeros((8,6,199))
    errors={}
    # Each control removes the indicated columns from the actual fit.
    groups=[np.r_[163:179],np.r_[155:179,180],np.r_[147:155,163:180],np.r_[147:179],
            np.r_[147:163,179:181],np.r_[163:179,181:199],np.r_[147:181],np.r_[147:181]]
    for name,extra in zip(METHODS,groups,strict=True):
        ids=np.r_[BASE,127:147,extra]
        penalty=np.r_[PENALTY[BASE],np.full(20,.00001),
                      np.full(len(extra),.0004 if name=='support_strong' else .0001)]
        cols=np.r_[ids,199]
        block=g[:,:,cols,:][:,:,:,cols]
        b,a,d=nested(block,penalty,16,64)
        error=score_error(block,penalty,16,64,b,a,d)
        if not np.isfinite(error) or error>1.e-10:
            raise ArithmeticError('Calibration equation failed')
        errors[name]=error
        weights[METHODS.index(name)][:,ids]=b+a
    return weights,errors


def predict(x,weights):
    if (weights.shape!=(8,6,199) or x.ndim!=3 or x.shape[1:]!=(6,199)
            or not np.isfinite(weights).all() or not np.isfinite(x).all()):
        raise ValueError('Invalid prediction inputs')
    raw=.5+np.einsum('nmc,kmc->knm',x,weights)
    return np.stack([project(v) for v in raw])
