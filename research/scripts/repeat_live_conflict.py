"""Bounds on every fixed convex mixture of archived two-hour split forecasts."""
from itertools import combinations
from math import factorial,prod

import numpy as np
from scripts.repeat_panel_opportunity import optimise,require

MARGIN=1.e-10


def resamples(n):
    if n==275:
        draws=np.random.default_rng(450).multinomial(n,[1/n]*n,16384)
        return draws/n,np.ones(len(draws),dtype=int)
    require(n in (6,7),'Unknown panel')
    counts=np.array([np.diff((-1,)+cuts+(2*n-1,))-1 for cuts in combinations(range(2*n-1),n-1)])
    mass=np.array([factorial(n)//prod(factorial(int(v)) for v in x) for x in counts])
    require(mass.sum()==n**n and (counts.sum(1)==n).all(),'Incomplete bootstrap')
    return counts/n,mass


def threshold(n,denominator):
    return (n+denominator-1)//denominator


def limits(values,mass,denominator):
    # Weighted order statistics use the first index at or beyond the target.
    order=np.argsort(values)
    n=int(mass.sum())
    positions=[threshold(n,denominator),n-n//denominator]
    return values[order[np.searchsorted(mass[order].cumsum(),positions)]]


def paired_order(order,capacity):
    """Match disjoint occurrences from opposite ends of the ordered count vectors."""
    remaining=capacity.copy()
    lo,hi=0,len(order)-1
    while lo<hi:
        i,j=order[lo],order[hi]
        count=min(remaining[i],remaining[j])
        if count:
            yield int(i),int(j),int(count)
            remaining[i]-=count
            remaining[j]-=count
        if not remaining[i]:lo+=1
        if not remaining[j]:hi-=1


def validate_capacity(pairs,capacity):
    used=np.zeros_like(capacity)
    for i,j,n in pairs:
        require(min(i,j)>=0 and max(i,j)<len(used) and n>0,'Invalid witness')
        used[i]+=n
        used[j]+=n
    require((used<=capacity).all(),'Draw used more times than available')
    return used


def gram_blocks(p,y,groups,loss):
    """Verify every archived score and recover inner products two different ways."""
    grams=[];alternate=[];gap=0.
    left,right=np.triu_indices(p.shape[1]-1,1)
    for idx,group in enumerate(np.unique(groups)):
        ix=groups==group
        r=p[ix]-y[ix,None]
        g=r.T@r/len(r)
        d=g.diagonal()
        pairs=(d[left]+d[right]+2.*g[left,right])*.25
        row=np.r_[d[:-1],pairs,d[-1]]
        # The error difference between forecasts equals their prediction difference.
        raw=p[ix].T@p[ix]/len(r)
        distance=raw.diagonal()[:,None]+raw.diagonal()[None,:]-2.*raw
        singles=np.r_[loss[idx,:len(d)-1],loss[idx,-1]]
        h=.5*(singles[:,None]+singles[None,:]-distance)
        gap=max(gap,float(abs(row-loss[idx]).max()),float(abs(g-h).max()))
        grams.append(g)
        alternate.append(h)
    require(gap<2.e-12,'Signed comparison replay failed')
    return np.array(grams),np.array(alternate),gap


def tangent(g,w):
    """A lower bound on the minimum absolute Brier loss over a simplex."""
    require(w.min()>=0 and abs(w.sum()-1.)<1.e-11,'Invalid mixture')
    v=g@w
    return 2.*v.min()-w@v-1.e-11


def challenge(a,b,first,second):
    for alpha in (.5,.25,.75,.125,.875):
        g=alpha*a+(1.-alpha)*b
        w=optimise(g[None])[0][0]
        upper=alpha*first+(1.-alpha)*second-tangent(g,w)
        if upper < -MARGIN:
            return alpha,w,float(upper)
        if w@a@w<first and w@b@w<second:
            break
    return None
