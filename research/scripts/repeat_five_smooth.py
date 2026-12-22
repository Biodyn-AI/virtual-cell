"""Share fine-scale count variation using quantile intervals from other people."""
from itertools import combinations

import numpy as np

from scripts.repeat_five_pooling import PRIOR, GRID, WIDTHS, leave_out, peer_weights, optimum
from scripts.repeat_five_simplex import simplex

METHODS = ('smooth_four', 'smooth_sixteen', 'smooth_sixtyfour', 'smooth_common',
           'smooth_equal', 'smooth_rotated', 'smooth_endpoints', 'smooth_joint')
PILOT = ('shift_joint', 'pool_external', 'pool_joint') + METHODS


def transition(q, count):
    """Probability of moving between counts via their intersecting rank bins."""
    if (q.ndim != 1 or not np.all(q>0) or abs(q.sum()-1)>1e-12 or count < 1):
        raise ValueError('Require a full-support peer distribution and a positive bin count')
    upper = np.cumsum(q)
    lower = upper - q
    a = np.arange(count)/count
    h = (np.minimum(upper[:,None],a+1/count) - np.maximum(lower[:,None],a)).clip(0)
    return (count*h/q[:,None]) @ h.T


def basis(personal, peer):
    """Transform all deletion estimates together, keeping a separate overflow bin."""
    q = np.diff(np.r_[0.,peer,1.])
    p = np.diff(personal,axis=1,prepend=0.,append=1.)
    outputs = [np.broadcast_to(peer, personal.shape)]
    gap = 0.
    for count in (4,16,64):
        k = transition(q,count)
        adjusted = p@k
        # Independently integrate the personal CDF over peer quantile intervals,
        # then interpolate back. The two endpoints of a tie may span many bins.
        edges = np.linspace(0,1,count+1)
        support = np.r_[0.,peer,1.]
        below = ((edges[:,None]-support[:-1])/q).clip(0,1)
        mass = np.diff(p@below.T,axis=1)
        covered = (count*(peer[:,None]-edges[:-1])).clip(0,1)
        direct = mass@covered.T
        cdf = adjusted.cumsum(1)[:,:-1]
        gap = max(gap, abs(k.sum(1)-1).max(), abs(q@k-q).max(),
                  abs(cdf-direct).max(), abs(adjusted.sum(1)-1).max())
        outputs.append(cdf)
    return np.stack([*outputs,personal],axis=1), float(gap)


def solve(gram):
    """Check the minimum independently on all 31 nonempty faces or fewer."""
    n = len(gram)
    cost = gram + 1.e-5*np.eye(n)
    weights,gap = simplex(cost)
    minimum = np.inf
    for size in range(1,n+1):
        for cols in combinations(range(n), size):
            sub = cost[np.ix_(cols,cols)]
            w = np.linalg.solve(sub,np.ones(size))
            w /= w.sum()
            if w.min()>=0:
                minimum = min(minimum,float(w@sub@w))
    return weights, max(gap,abs(minimum-weights@cost@weights))


def _fit(y, w, peers):
    """A person's peer law never uses their own paired outcome."""
    n = y.shape[1]
    measured = y[:,:,:,None] <= GRID[:-1]
    own = (np.einsum('ipjk,ip->ijk',measured,w) + .25*PRIOR)/(n+.25)
    others = (peers@own.reshape(len(y),-1)).reshape(own.shape)
    curves = np.empty((len(y),6,5,64))
    gram = np.zeros((6,5,5))
    curvature, benefit = np.zeros((2,6))
    gap = 0.
    for i, (counts, weights) in enumerate(zip(y,w,strict=True)):
        reduced = leave_out(counts,weights)
        delta = others[i]-reduced
        curvature += ((delta**2)@WIDTHS).mean(0)
        benefit += (((measured[i]-reduced)*delta)@WIDTHS).mean(0)
        for j in range(6):
            panel = np.vstack([own[i,j],reduced[:,j]])
            pred, discrepancy = basis(panel,others[i,j])
            gap = max(gap,discrepancy)
            curves[i,j] = pred[0]
            errors = pred[1:] - measured[i,:,j,None]
            gram[j] += np.einsum('ibk,ick,k->bc',errors,errors,WIDTHS)
    gram /= len(y)*n
    alpha,err = optimum(curvature,benefit)
    shared,certificate = solve(gram.mean(0))
    gap = max(gap,err,certificate)
    coef = np.zeros((6,5))
    endpoints = np.zeros_like(coef)
    for j in range(6):
        coef[j],err = solve(gram[j])
        endpoints[j,[0,4]],err2 = solve(gram[j][np.ix_([0,4],[0,4])])
        gap = max(gap,err,err2)
    if not gap < 1.e-9:
        raise ArithmeticError('Unverified transition or simplex optimum')
    joint = np.einsum('ijck,jc->ijk',curves,coef)
    return dict(own=own, peer=others, pool=own+alpha[:,None]*(others-own),
                fixed=curves[:,:,1:4].transpose(0,2,1,3), joint=joint,
                common=np.einsum('ijck,c->ijk',curves,shared),
                endpoints=np.einsum('ijck,jc->ijk',curves,endpoints),
                stats=dict(gap=float(gap),weights=coef.tolist(),common=shared.tolist(),
                           endpoints=endpoints.tolist(),peer=alpha.tolist()))


def smooth(y,w,visible):
    if (y.ndim != 3 or y.shape[1:] not in ((96,6),(128,6)) or w.shape!=y.shape[:2]
            or visible.shape!=(len(y),10) or not np.isfinite(y).all() or y.min()<0
            or not np.isfinite(w).all() or w.min()<0 or abs(w.mean(1)-1).max()>1e-12):
        raise ValueError('Misaligned or invalid paired examples')
    fitted = _fit(y,w,peer_weights(visible))
    equal = _fit(y,w,peer_weights(visible,0.))
    rotated = _fit(y,w,peer_weights(np.roll(visible,1,axis=0)))
    forecasts = np.stack([fitted['own'],fitted['peer'],fitted['pool'],
                          *fitted['fixed'].transpose(1,0,2,3),fitted['common'],equal['joint'],
                          rotated['joint'],fitted['endpoints'],fitted['joint']],axis=1)
    if (not np.isfinite(forecasts).all() or forecasts.min() < -1e-12 or forecasts.max()>1.+1e-12
            or np.diff(forecasts,axis=-1).min() < -1e-12):
        raise ArithmeticError('Invalid estimated cumulative probability')
    stats = dict(joint=fitted['stats'],equal=equal['stats'],rotated=rotated['stats'])
    stats['gap'] = max(v['gap'] for v in stats.values())
    return forecasts.clip(0.,1.), stats


def split(people):
    rng = np.random.default_rng(533)
    return np.stack([rng.permutation(128) for _ in range(people)]).reshape(people,4,32).transpose(1,0,2)


def reference_block(y,w,x,omit):
    """Omit the same block from every participant before computing any peer estimate."""
    if (omit.shape!=(len(y),32) or omit.min()<0 or omit.max()>=128
            or np.diff(np.sort(omit,axis=1),axis=1).min()<1):
        raise ValueError('Need 32 different row indices per participant')
    keep = np.ones((len(y),128),dtype=bool)
    keep[np.arange(len(y))[:,None],omit] = False
    retained = w[keep].reshape(len(y),96)
    return smooth(y[keep].reshape(len(y),96,6),retained/retained.mean(1,keepdims=True),x)[0]
