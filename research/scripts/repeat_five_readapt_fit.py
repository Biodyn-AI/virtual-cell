"""Fit one extra probability per adaptation control, with a separate nonlinear control."""
import numpy as np


def fit(grams,exclude):
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown excluded cohort')
    training = [v for k,v in grams.items() if k!=exclude]
    if not training:
        raise ValueError('No training cohorts')
    g = np.mean(training,axis=0)
    if g.shape!=(2,6,117,117) or not np.isfinite(g).all():
        raise ValueError('Invalid cross-products')
    weights = np.zeros((7,2,6,116))
    # Retain exactly one column except in the fourth (piecewise) control.
    menus = ([92],[93],[94],[95,107,108,109],[96],[97],[95])
    for j,new in enumerate(menus):
        ids = np.r_[:92,new]
        direct = (ids<36)|((ids>=92)&(ids<98))
        ridge = np.diag(np.where(direct,.0001,.0003))
        for t in (0,1):
            for levels in ([0],[1],[2,3,4,5]):
                gram = g[t,levels].sum(0)
                coef = np.linalg.solve(gram[np.ix_(ids,ids)]+ridge,gram[ids,-1])
                weights[j,t][np.ix_(levels,ids)] = coef
    return weights
