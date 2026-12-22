"""A common estimate per interaction order with ridge corrections for each subset."""
import numpy as np

from scripts.repeat_five_pattern import BITS, ORDER, W, probabilities, project

METHODS = ('orders_tied','orders_grouped','orders_strong','orders_weak','orders_no_pair',
           'orders_no_net','orders_product','orders')
SHARED = .0001


def validate(p):
    # Retain the 427 tolerance for accumulated quadrature roundoff without changing the inputs.
    if (p.ndim!=3 or p.shape[0]!=34 or p.shape[1]<1 or p.shape[2]!=64
            or not (0<=p.min()<=p.max()<=1.+2.e-12) or not np.allclose(p.sum(2),1.,atol=2.e-11,rtol=0.)):
        raise ValueError('Require 34 aligned probability arrays')


def moments(p,codes):
    validate(p)
    n = p.shape[1]
    if codes.shape!=(n,) or codes.dtype.kind not in 'ui' or codes.min()<0 or codes.max()>63:
        raise ValueError('Expected codes from 0 to 63')
    z = np.concatenate([p@W,W[codes][None]])[:,:,1:].transpose(2,0,1).copy()
    return z@z.transpose(0,2,1)/n


def solve(gram,penalty):
    """Eliminate each deviation d using d = (A + penalty I)^-1 (h - A b)."""
    x = gram[:,:-1]
    eye = np.eye(x.shape[1])
    scaled = np.linalg.solve(x[:,:,:-1]+penalty*eye,x)
    # The shared normal equation is SHARED b = penalty times the sum of d.
    total = penalty*scaled.sum(0)
    b = np.linalg.solve(total[:,:-1]+SHARED*eye,total[:,-1])
    return b+scaled[:,:,-1]-scaled[:,:,:-1]@b


def _mean(grams,exclude):
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown cohort')
    train = [g for k,g in grams.items() if k!=exclude]
    if not train:
        raise ValueError('No training studies')
    g = np.mean(train,axis=0)
    if g.shape!=(63,35,35) or not np.isfinite(g).all():
        raise ValueError('Incomplete training matrices')
    return g


def _tied(gram):
    h = gram.sum(0)
    return np.linalg.solve(h[:-1,:-1]+SHARED*np.eye(len(h)-1),h[:-1,-1])


def separate(grams,exclude):
    """Recover the six-order fit on the original 26 estimates for verification."""
    g = _mean(grams,exclude)
    theta = np.zeros((63,34))
    ids = np.r_[:26,34]
    for j in range(1,7):
        pos = ORDER[1:]==j
        theta[pos,:26] = _tied(g[pos][:,ids,:][:,:,ids])
    return theta


def fit(grams,exclude):
    g = _mean(grams,exclude)
    theta = np.zeros((7,63,34))
    for k,penalty in enumerate((None,None,.01,.0001,.001,.001,.001)):
        # Input 27 is pair_net, the second of eight additional neural models.
        ids = np.delete(np.arange(34),27) if k==4 else np.arange(26 if k==5 else 34)
        cols = np.r_[ids,34]
        groups = np.minimum(3,ORDER[1:]) if k==1 else ORDER[1:]
        for j in np.unique(groups):
            pos = np.flatnonzero(groups==j)
            block = g[np.ix_(pos,cols,cols)]
            theta[k][np.ix_(pos,ids)] = _tied(block) if penalty is None else solve(block,penalty)
    return theta


def probability(p,theta):
    coord = np.empty((p.shape[1],64))
    coord[:,0] = .125
    coord[:,1:] = np.einsum('ac,cna->na',theta,(p@W)[:,:,1:])
    return project(coord@W.T)


def predict(p,weights):
    validate(p)
    if weights.shape!=(7,63,34) or not np.isfinite(weights).all():
        raise ValueError('Invalid coefficients')
    forecasts = np.stack([probability(p,w) for w in weights])
    product = probabilities(forecasts[-1]@BITS)
    return np.concatenate([forecasts[:-1],product[None],forecasts[-1:]])
