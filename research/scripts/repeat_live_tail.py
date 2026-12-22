"""Identify feasible or incompatible tail constraints on historical recording mixtures."""
import numpy as np
from scripts.repeat_live_conflict import challenge,tangent,MARGIN
from scripts.repeat_panel_opportunity import optimise


def attempts(grams,draws,hurdle,k,steps):
    """Average recording weights suffice for each dual update."""
    weights=draws.mean(0)
    for t in range(steps+1):
        g=np.tensordot(weights,grams,axes=1)
        w=optimise(g[None])[0][0]
        gains=hurdle-draws@(grams@w@w)
        yield w,gains
        hardest=np.argsort(gains,kind='stable')[:k]
        weights+=(draws[hardest].mean(0)-weights)*(2./(3.+t))


def rank_limits(gains,k):
    """For the nonintegral tail counts here the upper index is n-k."""
    ordered=np.partition(gains,[k-1,len(gains)-k])
    return ordered[k-1],ordered[-k]


def screen(gains,i,j):
    return bool(((gains[:,i]>0.)&(gains[:,j]>0.)).any())


def conflict(a,b,first,second):
    initial=challenge(a,b,first,second)
    if initial is not None:
        return initial
    lo,hi=0.,1.
    for _ in range(12):
        alpha=.5*(lo+hi)
        g=alpha*a+(1.-alpha)*b
        w=optimise(g[None])[0][0]
        upper=alpha*first+(1.-alpha)*second-tangent(g,w)
        if upper < -MARGIN:
            return alpha,w,float(upper)
        x,y=w@a@w-first,w@b@w-second
        if max(x,y)<0.:
            break
        # The derivative of the minimized objective with respect to the
        # first draw's weight is its excess loss minus the second's.
        if x>y:
            lo=alpha
        else:
            hi=alpha
    return None
