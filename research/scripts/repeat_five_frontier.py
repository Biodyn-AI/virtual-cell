"""Bound what any fixed mixture can achieve on the historical score tables."""
from itertools import combinations

import numpy as np

from scripts.repeat_panel_opportunity import minimax, objective, require


def alternatives(n, full):
    for size in ([1,2,n-1,n] if full else [1,2,n]):
        yield from combinations(range(n),size)


def check_nested(restricted, flexible):
    """Allow numerical overlap, but never certify a loss from more flexibility."""
    require(restricted[0]<=flexible[1]+1.e-8,'Incompatible nested bounds')


def independent_loss(single, quarters, weights):
    """Weighted variance identity using only the 25% mixtures."""
    i,j = np.triu_indices(single.shape[1],1)
    distances = (.25*single[:,i]+.75*single[:,j]-quarters)/(.25*.75)
    correction = (distances*weights[:,i]*weights[:,j]).sum(1)
    return float(((single*weights).sum(1)-correction).mean())


def bounds(grams, best):
    """Certify the minimum worst relative loss using feasible primal and dual weights."""
    require(grams.ndim==4 and grams.shape[0]==len(best) and (best>0).all()
            and np.isfinite(grams).all(),'Invalid laboratory residual inputs')
    g = grams/best[:,None,None,None]
    require(np.max(np.abs(g-g.swapaxes(-1,-2)))<1.e-11,'Asymmetric Gram matrix')
    weights,dual,_,_ = minimax(grams,best)
    require(min(weights.min(),dual.min())>=0. and abs(dual.sum()-1)<1.e-10
            and np.max(np.abs(weights.sum(1)-1))<1.e-10,'Invalid simplex')
    mixed = np.tensordot(dual,g,axes=1)
    minimum = np.linalg.eigvalsh(mixed)[:,0]
    require(minimum.min()>-1.e-8,'Invalid covariance')
    v = np.einsum('mij,mj->mi',mixed,weights)
    # A tangent gives a lower bound on each marker's quadratic. The squared
    # distance between any two simplex points is at most two.
    tangent = 2*v.min(1)-(v*weights).sum(1)+2*np.minimum(minimum,0.)
    upper = 100*(1-tangent.mean())
    losses = objective(grams,weights)
    lower = 100*(1-(losses/best).max())
    require(-1.e-9<=upper-lower<1.e-5,'Unresolved duality gap')
    return float(lower),float(max(upper,lower)),weights,dual,losses
