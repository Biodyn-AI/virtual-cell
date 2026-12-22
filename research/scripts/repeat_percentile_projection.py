"""Euclidean projection onto the convex hull of permutations of normalized midranks."""
import numpy as np
from scipy.optimize import isotonic_regression


def _extreme(ordered, ranks):
    # For widely shifted values subtraction of the fitted residual can lose all
    # precision. Gaps >= 1 separate PAVA blocks since ranks span less than 1.
    # Work in translated coordinates within each group. Never clip any value.
    with np.errstate(over='ignore'):
        cuts=np.flatnonzero(np.diff(ordered)>=1.)+1
    out=np.empty_like(ordered)
    start=0
    for end in [*cuts,len(ordered)]:
        centered=ordered[start:end]-ordered[start]
        out[start:end]=centered-isotonic_regression(centered-ranks[start:end]).x
        start=end
    return out


def project(x):
    """Return a new float64 matrix. Each column's n entries form one rank forecast."""
    if np.iscomplexobj(x):
        raise ValueError('Require real-valued forecasts')
    values=np.asarray(x,dtype=np.float64)
    if values.ndim!=2 or 0 in values.shape or not np.isfinite(values).all():
        raise ValueError('Require a finite, nonempty n by m forecast matrix')
    n,m=values.shape
    ranks=(np.arange(n,dtype=float)+.5)/n
    out=np.empty_like(values)
    for j in range(m):
        order=np.argsort(values[:,j],kind='stable')
        ordered=values[order,j]
        if max(abs(ordered[0]),abs(ordered[-1]))>1024.:
            mapped=_extreme(ordered,ranks)
        else:
            mapped=ordered-isotonic_regression(ordered-ranks).x
        out[order,j]=mapped
    return out


def bounds(x,p):
    """Sharp per-column lower and upper decreases in MSE, for p = project(x)."""
    delta=np.asarray(x,dtype=float)-p
    n=len(delta)
    low=np.mean(delta**2,axis=0)
    # The normal cone yields delta.p = max(delta.v). Opposite ordering gives
    # the minimum inner product. Pair symmetric terms to avoid cancellation.
    ordered=np.sort(delta,axis=0)
    i=np.arange(n//2)
    spread=(ordered[n-1-i]-ordered[i])*((n-1-2*i)/n)[:,None]
    return low,low+2*spread.sum(axis=0)/n
