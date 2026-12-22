"""Loss budgets only. No fitted corrections or reconstructed oracle vectors."""
import itertools
from math import factorial
import numpy as np

ALPHA=.05/(367*368)
LEVELS=['lower99375','lower975','lower95','upper95','upper975','upper99375']
QUANTILES=[.003125,.0125,.025,.975,.9875,.996875]
STRATA=('unknown_birth','known_birth','recent','boundary','sister')


def groups(p,lag,x):
    split=lag>0
    cut=np.partition(p,9*len(p)//10)[9*len(p)//10]
    quota=(len(p)/10.-np.sum(p>cut))/np.sum(p==cut)
    top=(p>cut)+quota*(p==cut)
    age,born,sister,since,edge=x[:,:5].T
    return dict(interrupted=lag<0,nonsplit=~split,split=split,top_tenth=top,
                top_split=top*split,missed_split=(1.-top)*split,top_false=top*~split,
                unknown_birth=born==0,known_birth=born==1,recent=age<4,boundary=edge<=1.,
                sister=(sister==1)&(since<=2.))


def image(p,lag,x):
    """Sums over eligible cells. Future outcomes are used only for the ceilings."""
    if len(p)==0 or not np.isfinite(p).all() or p.min()<0. or p.max()>1.:
        raise ValueError('Require a complete image of valid probabilities')
    y=lag>0
    k=int(y.sum())
    best=np.sort(p)[::-1][:k].sum()
    order=2.*(best-p[y].sum())
    avg=p.mean()
    d=y.mean()-avg
    shift=np.clip(d,-p.min(),1.-p.max())
    z=p-avg
    spread=0.
    if np.ptp(p)>0.:
        s=z@z
        c=z[y].sum()
        # Distance from the unconstrained optimum to the allowed scale interval.
        limit=min(avg/(avg-p.min()) if avg>p.min() else np.inf,
                  (1.-avg)/(p.max()-avg) if avg<p.max() else np.inf)
        step=np.clip(c/s,0.,limit)
        spread=(1.-step)*((1.+step)*s-2.*c)
    loss=(p-y)**2
    reductions=dict(unchanged=0.,perfect_order=max(0.,order),
        image_shift=len(p)*(2*d*shift-shift**2),shift_relaxed=len(p)*d**2,
        image_spread=max(0.,spread))
    reductions.update({k:loss@mask for k,mask in groups(p,lag,x).items()})
    assert min(reductions.values())>=-1.e-10 and max(reductions.values())<=loss.sum()+1.e-10
    return reductions


def errors(field,p,y,names):
    """Compute each loss by the residual Gram. Check every new pair by direct averaging."""
    i,j=np.triu_indices(len(names),1)
    labels=names+[names[a]+'+'+names[b] for a,b in zip(i,j,strict=True)]
    assert len(set(labels))==len(labels)
    order=np.argsort(field,kind='stable')
    units=np.split(order,np.flatnonzero(field[order][1:]!=field[order][:-1])+1)
    out=np.empty((len(units),len(labels)))
    for k,ix in enumerate(units):
        z=p[ix]-y[ix,None]
        gram=(z.T@z)/len(ix)
        single=gram.diagonal()
        pair=(single[i]+single[j]+2*gram[i,j])*.25
        np.testing.assert_allclose(single,(z*z).mean(0),rtol=0.,atol=2.e-12)
        direct=((z[:,:-1]+z[:,[-1]])*.5)**2
        np.testing.assert_allclose(pair[j==len(names)-1],direct.mean(0),rtol=0.,atol=2.e-12)
        out[k,:len(names)]=single
        out[k,len(names):]=pair
    return labels,out


def minima(draws,loss):
    best=np.empty(len(draws))
    for start in range(0,len(draws),160):
        rows=draws[start:start+160]
        best[start:start+len(rows)]=(rows@loss).min(1)/loss.shape[0]
    return best


def exact(n):
    rows=np.array([np.bincount(g,minlength=n) for g in itertools.combinations_with_replacement(range(n),n)])
    multiplicity=np.array([factorial(i) for i in range(n+1)])[rows].prod(1)
    return rows.astype(float),factorial(n)/multiplicity/n**n


def required(raw,capacity,q):
    """Strictly positive paired lower quantile. Return a passing upper bracket."""
    def passes(f):
        delta=raw+f*capacity
        return (delta.min() if q is None else np.quantile(delta,q))>1.e-14
    if not passes(1.):
        return None
    if passes(0.):
        return 0.
    lo,hi=0.,1.
    for _ in range(35):
        mid=(lo+hi)/2
        if passes(mid):
            hi=mid
        else:
            lo=mid
    return hi


def field_info(labels,matrix):
    n=len(matrix)
    draws=np.random.default_rng(367).multinomial(n,[1/n]*n,16384).astype(float)
    means=matrix.mean(0)
    # Whole-recording resampling. Identical count vectors are interchangeable.
    if n<=7:
        counts,index=np.unique(draws,axis=0,return_inverse=True)
        sampled=minima(counts,matrix)[index]
        counts,w=exact(n)
        exact_stats=counts,w,minima(counts,matrix)
    else:
        sampled=minima(draws,matrix)
        exact_stats=None
    omitted=(matrix.sum(0)-matrix)/(n-1)
    where=omitted.argmin(1)
    return dict(draws=draws/n,sampled=sampled,exact=exact_stats,minimum=means.min(),
                winner=labels[means.argmin()],omitted=omitted.min(1),drops=[labels[j] for j in where],
                means=means,low=matrix.min(0),high=matrix.max(0))


def serial(info,loss,factor):
    if info['exact'] is not None:
        counts,mass,best=info['exact']
        delta=factor*best-counts@loss/len(loss)
        order=delta.argsort()
        cdf=mass[order].cumsum()
        return delta[order[np.searchsorted(cdf,[ALPHA/2.,1.-ALPHA/2.])]]
    # For larger panels bound the range of each paired gain by the sum of
    # the two component ranges. Intersect Hoeffding bounds with support.
    mean=factor*info['means']-loss.mean()
    width=factor*(info['high']-info['low'])+np.ptp(loss)
    left=mean-width*np.sqrt(np.log(2*len(mean)/ALPHA)/(2*len(loss)))
    right=mean+width*np.sqrt(np.log(2/ALPHA)/(2*len(loss)))
    return (np.maximum(left,factor*info['low']-loss.max()).min(),
            np.minimum(right,factor*info['high']-loss.min()).min())


def paired(info,base,save,margin):
    """Gains for full optimistic repairs and minimum savings for each screen."""
    factor=1.-margin
    raw=factor*info['minimum']-base.mean()
    raw_draw=factor*info['sampled']-info['draws']@base
    saved_draw=info['draws']@save
    raw_omit=factor*info['omitted']-(base.sum()-base)/(len(base)-1)
    saved_omit=(save.sum()-save)/(len(base)-1)
    delta=raw_draw+saved_draw
    drop=raw_omit+saved_omit
    best=info['minimum']
    lo,hi=serial(info,base-save,factor)
    out=dict(margin=margin,rival=info['winner'],rival_loss=best,reference_loss=base.mean(),
             budget=save.mean(),best_case=(base-save).mean(),gain=raw+save.mean(),
             gain_pct=100*(raw+save.mean())/best,draws=len(delta),serial_alpha=ALPHA,
             serial_lower=lo,serial_upper=hi,min_drop=drop.min(),max_drop=drop.max(),
             fraction_point=required(np.array([raw]),np.array([save.mean()]),None),
             fraction_all_omissions=required(raw_omit,saved_omit,None),
             fraction_interval=required(raw_draw,saved_draw,.003125))
    out.update(dict(zip(LEVELS,np.quantile(delta,QUANTILES),strict=True)))
    rel=100*delta/info['sampled'] if info['sampled'].min()>0. else [np.nan]
    q=np.quantile(rel,QUANTILES) if np.isfinite(rel).all() else [None]*6
    out.update(dict(zip([key+'_pct' for key in LEVELS],q,strict=True)))
    return out,drop
