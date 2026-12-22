"""Separate cross-protein associations from marginal probability errors by raking."""
import numpy as np
from scripts.repeat_five_contextual import corrections
from scripts.repeat_five_fusion import DIRECT as RAW
from scripts.repeat_five_pattern import BITS,ORDER,W,probabilities,project

ANCHORS=('extra_8','gamma','categorical','pooled_tabdpt','pooled_tabicl','within_all')
DIRECT=tuple('aligned_'+k for k in ANCHORS)+('aligned_product','aligned_mean')
METHODS=('raking_product_only','raking_excess','raking_no_public','raking_no_tree_gamma',
         'raking_no_network','raking_unaligned','raking_product','raking')
MENUS=([96],list(range(97,103)),[96,97,98,99,102],[96,99,100,101,102],
       [96,97,98,100,101],[96,103,104,105,106,107,108],list(range(96,103)))


def align(p,target):
    """Update a single binary margin exactly at each step, stopping converged rows."""
    if (p.ndim!=2 or p.shape[1]!=64 or target.shape!=(len(p),6) or not len(p)
            or not (p.min()>0 and target.min()>0 and target.max()<1.)
            or not np.isfinite(p).all() or np.max(abs(p.sum(1)-1.))>2.e-11):
        raise ValueError('Require positive laws and interior probabilities')
    q=p.astype(float,copy=True)
    pending=np.arange(len(p))
    for sweep in range(1,10001):
        x=q[pending]
        for j in range(6):
            # In bit order, contiguous groups of 2**j share the same side.
            block=x.reshape(len(x),-1,2,1<<j)
            high=target[pending,j]
            desired=np.stack([1.-high,high],axis=1)
            block*=(desired/block.sum((1,3)))[:,None,:,None]
        q[pending]=x
        pending=pending[np.max(np.abs(x@BITS-target[pending]),axis=1)>2.e-11]
        if not len(pending):
            return q,sweep
    raise ValueError('Unresolved alignment')


def smooth(p):
    if (p.ndim!=3 or len(p)!=37 or p.shape[2]!=64 or not p.shape[1]
            or not (0<=p.min()<=p.max()<=1.+2.e-12)
            or not np.allclose(p.sum(2),1.,rtol=0.,atol=2.e-11)):
        raise ValueError('Require 36 original forecasts and within_all')
    return .999*p[[(RAW+('within_all',)).index(k) for k in ANCHORS]]+.001/64.


def direct(p):
    z=smooth(p)
    target=z.mean(0)@BITS
    q,sweeps=align(z.reshape(-1,64),np.tile(target,(6,1)))
    q=q.reshape(z.shape)
    odds=float(np.abs(((np.log(q)-np.log(z))@W)[:,:,ORDER>1]).max())
    marginal=float(np.abs(q@BITS-target).max())
    if not (odds<1.e-8 and marginal<1.e-10 and q.min()>0.):
        raise ValueError('Conditional odds or marginal mismatch')
    values=np.concatenate([q,probabilities(target)[None],q.mean(0,keepdims=True)])
    return values,dict(sweeps=sweeps,odds=odds,marginal=marginal)


def features(p,q):
    if q.shape!=(8,p.shape[1],64):
        raise ValueError('Expected eight estimates on the same roster')
    z=smooth(p)
    hinge=np.maximum(p[36]-np.array([.02,.08,.25])[:,None,None],0.)
    hinge-=hinge.mean(2,keepdims=True)
    extra=np.concatenate([q[:6]-q[6],z-probabilities(z@BITS)])
    if not np.max(abs(extra@BITS))<1.e-10:
        raise ValueError('Association terms changed the marginals')
    return np.concatenate([p[:36],corrections(p[:36]),p[36:],hinge,q[6:7],extra])


def moments(p,q,codes):
    x=features(p,q)
    n=p.shape[1]
    if codes.shape!=(n,) or codes.dtype.kind not in 'ui' or codes.min()<0 or codes.max()>63:
        raise ValueError('Require integer response codes 0 through 63')
    coord=np.concatenate([x@W,W[codes][None]])
    g=np.empty((2,6,110,110))
    for j in range(6):
        group=coord[:,:,ORDER==j+1]
        mu=group.mean(1)
        deviation=(group-mu[:,None]).reshape(110,-1)
        g[0,j]=mu@mu.T
        g[1,j]=deviation@deviation.T/n
    return g


def _fit(grams,exclude,menus):
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown cohort')
    g=np.mean(np.stack([v for k,v in grams.items() if k!=exclude]),axis=0)
    if g.shape!=(2,6,110,110) or not np.isfinite(g).all():
        raise ValueError('Invalid cross-products')
    weights=np.zeros((len(menus),2,6,109))
    for j,new in enumerate(menus):
        ids=np.r_[np.arange(96),np.asarray(new,dtype=int)]
        direct=(ids<36)|(ids==92)|(ids>=96)
        ridge=np.diag(np.where(direct,.0001,.0003))
        for t in (0,1):
            for levels in ([0],[1],[2,3,4,5]):
                gram=g[t,levels].sum(0)
                coef=np.linalg.solve(gram[np.ix_(ids,ids)]+ridge,gram[ids,-1])
                weights[j,t][np.ix_(levels,ids)]=coef
    return weights


def base(grams,exclude):
    return _fit(grams,exclude,[[]])[0]


def fit(grams,exclude):
    return _fit(grams,exclude,MENUS)


def predict(p,q,weights):
    if weights.shape!=(7,2,6,109) or not np.isfinite(weights).all():
        raise ValueError('Invalid coefficients')
    x=features(p,q)
    coord=(x@W)[:,:,1:]
    mu=coord.mean(1)
    out=np.empty((8,p.shape[1],64))
    for i,theta in enumerate(weights):
        center,change=theta[:,ORDER[1:]-1,:]
        values=np.empty((p.shape[1],64))
        values[:,0]=.125
        values[:,1:]=(np.einsum('ak,kna->na',change,coord)+
                      np.einsum('ak,ka->a',center-change,mu))
        out[i if i<6 else -1]=project(values@W.T)
    out[-2]=probabilities(out[-1]@BITS)
    return out
