"""Calibrate rank estimates using cellwise agreement of paired prediction changes."""
import numpy as np
from scripts.repeat_five_slopes import BASE,PENALTY,nested,score_error
from scripts.repeat_percentile_projection import project

SOURCES=('ordinal_direct','rerank_short','rerank_long','rerank_direct',
         'reconcile_uniform','reconcile_long','reconcile_direct','moments_base','moments_direct',
         'sweep_uniform','sweep_median','sweep_initial','sweep_direct',
         'schedule_equal','schedule_best','schedule_direct',
         'cumulative_one','cumulative_plain','cumulative_source','cumulative_direct')
PAIRS=(('rerank_direct','ordinal_direct','cumulative_direct','cumulative_source'),
       ('rerank_long','rerank_direct','reconcile_long','reconcile_direct'),
       ('reconcile_direct','rerank_direct','sweep_direct','rerank_direct'),
       ('schedule_direct','reconcile_direct','schedule_best','reconcile_direct'),
       ('sweep_direct','sweep_uniform','reconcile_direct','reconcile_uniform'),
       ('cumulative_direct','cumulative_plain','cumulative_direct','cumulative_one'))
METHODS=('diversity_linear','diversity_absolute','diversity_rotated','diversity_recent',
         'diversity_no_marker','diversity_no_lab','diversity_strong','diversity')


def features(x,p):
    """Build all controls within one participant, separately by marker."""
    if (x.ndim!=3 or x.shape[1:]!=(6,127) or not len(x) or set(p)!=set(SOURCES)
            or not np.isfinite(x).all() or any(v.shape!=x.shape[:2] for v in p.values())):
        raise ValueError('Expected aligned estimates and the original rank design')
    rank=np.stack([p[k] for k in SOURCES],axis=-1)
    if not (0<=rank.min()<=rank.max()<=1) or np.max(abs(rank.mean(0)-.5))>2.e-12:
        raise ValueError('Incomplete midrank estimates')
    left=np.stack([p[l]-p[r] for l,r,_,_ in PAIRS],axis=-1)
    right=np.stack([p[u]-p[v] for _,_,u,v in PAIRS],axis=-1)
    score=2.*left*right/(left**2+right**2+.02**2)
    changes=np.stack((left,right),axis=-1)
    blocks=[x,rank-.5]
    for alignment in (score,abs(score),np.roll(score,1,axis=0)):
        raw=(changes*alignment[...,None]).reshape(*x.shape[:2],12)
        blocks.append(raw-raw.mean(0))
    return np.concatenate(blocks,axis=2)


def moments(x,y):
    if (x.ndim!=3 or x.shape[1:]!=(6,183) or not len(x) or y.shape!=x.shape[:2]
            or not np.isfinite(x).all() or not (0<=y.min()<=y.max()<=1)):
        raise ValueError('Invalid rank design')
    rows=np.concatenate([x,y[:,:,None]-.5],axis=2).transpose(1,0,2).copy()
    return rows.transpose(0,2,1)@rows/len(x)


def original(g):
    cols=np.r_[:127,183]
    return g[:,cols,:][:,:,cols]


def fit(grams,exclude):
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown cohort')
    g=np.stack([v for k,v in grams.items() if k!=exclude])
    if g.shape[1:]!=(6,184,184) or not np.isfinite(g).all():
        raise ValueError('Invalid training block')
    weights=np.zeros((8,6,183))
    errors={}
    for i,name in enumerate(METHODS):
        penalty=np.r_[PENALTY,np.full(20,.00001),np.full(36,.0004 if i==6 else .0001)]
        ids=np.arange(127,147) if i==3 else np.r_[BASE,127:147]
        if i!=0:
            start={1:159,2:171}.get(i,147)
            ids=np.r_[ids,start:start+12]
        cols=np.r_[ids,183]
        block=g[:,:,cols,:][:,:,:,cols]
        alpha=None if i==4 else 16
        beta=None if i==5 else 64
        b,a,d=nested(block,penalty[ids],alpha,beta)
        error=score_error(block,penalty[ids],alpha,beta,b,a,d)
        if not np.isfinite(error) or error>1.e-10:
            raise ArithmeticError('Calibration equation failed')
        errors[name]=error
        weights[i][:,ids]=b+a
    return weights,errors


def predict(x,weights):
    if (weights.shape!=(8,6,183) or x.ndim!=3 or x.shape[1:]!=(6,183)
            or not np.isfinite(weights).all() or not np.isfinite(x).all()):
        raise ValueError('Invalid prediction inputs')
    raw=.5+np.einsum('nmc,kmc->knm',x,weights)
    return np.stack([project(v) for v in raw])
