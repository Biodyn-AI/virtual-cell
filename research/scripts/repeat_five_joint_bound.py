"""Bound the gain from one common convex combination, including all omissions."""
import numpy as np

from scripts.repeat_five_frontier import bounds
from scripts.repeat_panel_opportunity import require


def regimes(grams, losses):
    """Use equal participants at each site. Index zero keeps the full cohort."""
    def views(x):
        total=x.sum(0)
        return np.concatenate([x.mean(0,keepdims=True),(total-x)/(len(x)-1)])
    require(len(grams)==len(losses)>1,'Require aligned participant losses')
    return views(grams),views(losses).min(1)


def common(grams, best, initial):
    """Separate the worst missing inequality until feasible on the full panel."""
    require(grams.shape[0]==len(best) and (best>0.).all(),'Invalid constraints')
    active=list(initial)
    for _ in range(len(best)+1):
        _,upper,w,dual,_=bounds(grams[active,None],best[active])
        gains=100.*(1.-(grams@w[0]@w[0])/best)
        worst=int(gains.argmin())
        lower=float(gains[worst])
        if upper-lower<1.e-5:
            require(upper-lower>=-1.e-9,'Inverted bound')
            multipliers=np.zeros(len(best))
            multipliers[active]=dual
            return w[0],multipliers,lower,max(upper,lower)
        require(worst not in active,'Stalled on active constraints')
        active.append(worst)
    raise ValueError('Unresolved full-field bound')


def quarter_loss(single, quarter, weights):
    """Replay the candidate using the weighted variance identity per participant."""
    i,j=np.triu_indices(len(weights),1)
    distance=(.25*single[:,i]+.75*single[:,j]-quarter)/.1875
    return single@weights-distance@(weights[i]*weights[j])


def interval(draws, minima, losses):
    """Conditional paired interval after fixing weights, reselecting the hurdle."""
    return np.quantile(100.*(1.-draws@losses/minima),[.0125,.9875])
