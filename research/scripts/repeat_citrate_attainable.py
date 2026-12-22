"""Historical limits on total variation error, with the outcomes supplied explicitly."""
from itertools import combinations

import numpy as np

from scripts.repeat_citrate_regimes import limits


def pair_loss(left, right, truth):
    """Minimize the mean TV of a single mixture across every supplied row."""
    delta = (left-right).ravel()
    offset = (truth-right).ravel()

    def loss(fraction):
        return np.abs(offset-fraction*delta).sum()/(2*len(truth))

    # A piecewise linear minimum occurs at an endpoint or a change of slope.
    moving = delta != 0.
    if not moving.any():
        return loss(0.)
    roots = offset[moving]/delta[moving]
    direct = min(loss(w) for w in [0.,1.,*roots[(roots>0.) & (roots<1.)]])

    # Constant terms have no effect on the weighted median of the remaining roots.
    order = np.argsort(roots)
    cumulative = np.cumsum(np.abs(delta[moving][order]))
    middle = np.searchsorted(cumulative,cumulative[-1]/2)
    median = loss(np.clip(roots[order[middle]],0.,1.))
    if abs(median-direct)>1.e-12:
        raise ArithmeticError('Breakpoint and median minima disagree')
    return float(direct)


def class_losses(donors, x, y):
    """Return one loss per donor in sorted order for each of the eight limits."""
    n = len(donors)
    if (not n or donors.shape!=(n,) or x.shape!=(n,6,6) or y.shape!=(n,6)
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or min(x.min(),y.min()) < 0 or np.max(abs(x.sum(2)-y.sum(1)[:,None]))>1.e-10):
        raise ValueError('Require six profiles matching the actual labeled mass per specimen')
    simplex = limits(donors,x,y)
    people = [np.flatnonzero(donors==d) for d in np.unique(donors)]
    output = {}
    for unit,groups in [('donor',people),('tumor',[[i] for i in range(n)])]:
        rows = []
        for idx,best in zip(groups,simplex[unit],strict=True):
            forecasts = x[idx].transpose(1,0,2)
            target = y[idx]
            def tv(p):
                return np.abs(p-target).sum()/(2*len(idx))
            one = min(map(tv,forecasts))
            equal = min(one,min(tv((a+b)/2) for a,b in combinations(forecasts,2)))
            pair = min(pair_loss(a,b,target) for a,b in combinations(forecasts,2))
            rows.append([one,equal,pair,best])
        matrix = np.asarray(rows)
        if unit=='tumor':
            matrix = np.stack([matrix[idx].mean(0) for idx in people])
        if not np.isfinite(matrix).all() or np.max(np.diff(matrix,axis=1))>1.e-10:
            raise ArithmeticError('Class limits are not nested')
        for rule,values in zip(('one','equal','pair','simplex'),matrix.T,strict=True):
            if unit=='tumor' and (values-output['donor_'+rule]).max()>1.e-10:
                raise ArithmeticError('Specimen-specific optimum was worse than shared weights')
            output[unit+'_'+rule] = values
    return output


def required_fraction(margin):
    """Bracket the first strictly positive gain along a monotone loss path."""
    if margin(0.)>0.:
        return (0.,0.)
    if margin(1.)<=0.:
        return None
    low,high = 0.,1.
    for _ in range(40):
        mid = (low+high)/2
        if margin(mid)>0.:
            high = mid
        else:
            low = mid
    return low,high
