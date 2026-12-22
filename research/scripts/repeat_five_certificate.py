"""Finite resampling obstruction to a simultaneous pass by any fixed mixture."""
import numpy as np
from scripts.repeat_panel_opportunity import optimise,require

THRESHOLD=-1.e-6
MIXES=(.5,.25,.75,.125,.875,0.,1.)


def required(draws):
    # Interpolated lower percentile is between sorted values k and k+1.
    # A positive limit permits at most k+1 nonpositive values.
    return 2*((draws-1)//80+1)+1


def unique_pairs(pairs,n):
    for ids in zip(*pairs):
        require(len(set(ids))==len(pairs) and min(ids)>=0 and max(ids)<n,'Reused or invalid index')
    return True


def quarter_gram(single,quarters):
    n=len(single)
    g=np.diag(single)
    i,j=np.triu_indices(n,1)
    g[i,j]=g[j,i]=(16.*quarters-single[i]-9.*single[j])/6.
    return g


def upper(gram,w,minimum):
    """Certify a tangent minorant, allowing small eigenvalue and arithmetic errors."""
    require(w.min()>=0 and abs(w.sum()-1)<1.e-11,'Invalid tangent weights')
    y=gram@w
    bound=2*y.min()-w@y+2.*min(minimum,0.)
    return float(100.*(1.-bound)+1.e-7)


def witness(a,b):
    """Inputs must be PSD residual matrices divided by their own draw's best loss."""
    for alpha in MIXES:
        g=alpha*a+(1.-alpha)*b
        w=optimise(g[None])[0][0]
        u=upper(g,w,0.)
        if u<THRESHOLD:
            return alpha,w,u
        if w@a@w<1. and w@b@w<1.:
            break
    return None
