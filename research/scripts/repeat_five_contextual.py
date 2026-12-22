"""Correct joint marker estimates using confidence, prevalence and disagreement."""
import numpy as np

from scripts.repeat_five_fusion import DIRECT, validate
from scripts.repeat_five_pattern import BITS, ORDER, W, probabilities, project

ANCHORS = ('extra_8','gamma','meta_two_adjusted','categorical','pooled_tabdpt','pooled_tabicl')
METHODS = ('context_no_threshold','context_no_concentration','context_no_frequency',
           'context_no_disagreement','context_consensus','context_strong','context_product','contextual')


def corrections(p):
    """Each slope is shared across categories. The constant component stays fixed."""
    validate(p)
    raw = p[[DIRECT.index(k) for k in ANCHORS]]
    c = raw.mean(0)
    r = p[DIRECT.index('personal')]
    concentration = (c*c).sum(1,keepdims=True)
    frequency = .25*np.log1p(64*r)
    out = np.empty((56,*c.shape))
    for j,q in enumerate([*raw,c]):
        block = out[j*8:(j+1)*8]
        for k,t in enumerate((.02,.08,.25)):
            block[k] = np.maximum(0.,q-t)
        block[3] = q*concentration
        block[4] = q*(q*q).sum(1,keepdims=True)
        block[5] = q*r
        block[6] = q*frequency
        block[7] = q*np.minimum(1.,4*((q-c)**2).sum(1,keepdims=True))
    out -= out.mean(2,keepdims=True)
    return out


def moments(p,codes):
    x = np.concatenate([p,corrections(p)])
    n = p.shape[1]
    if codes.shape!=(n,) or codes.dtype.kind not in 'ui' or codes.min()<0 or codes.max()>63:
        raise ValueError('Require integer response codes 0 through 63')
    coord = np.concatenate([x@W,W[codes][None]])
    g = np.empty((2,6,93,93))
    for j in range(6):
        group = coord[:,:,ORDER==j+1]
        mu = group.mean(1)
        deviation = (group-mu[:,None]).reshape(93,-1)
        g[0,j] = mu@mu.T
        g[1,j] = deviation@deviation.T/n
    return g


def fit(grams,exclude):
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown excluded cohort')
    training = [v for k,v in grams.items() if k!=exclude]
    if not training:
        raise ValueError('No training cohorts')
    g = np.mean(training,axis=0)
    if g.shape!=(2,6,93,93) or not np.isfinite(g).all():
        raise ValueError('Invalid cross-products')
    weights = np.zeros((7,2,6,92))
    for j,removed in enumerate(([0,1,2],[3,4],[5,6],[7],[],[],[])):
        # In the consensus control only the seventh anchor is allowed.
        keep = [i for i in range(36,92) if (i-36)%8 not in removed and (j!=4 or i>=84)]
        ids = np.r_[np.arange(36),keep]
        ridge = np.diag(np.where(ids<36,.0001,.001 if j==5 else .0003))
        for t in (0,1):
            for levels in ([0],[1],[2,3,4,5]):
                gram = g[t,levels].sum(0)
                coef = np.linalg.solve(gram[np.ix_(ids,ids)]+ridge,gram[ids,-1])
                weights[j,t][np.ix_(levels,ids)] = coef
    return weights


def predict(p,weights):
    if weights.shape!=(7,2,6,92) or not np.isfinite(weights).all():
        raise ValueError('Invalid coefficients')
    x = np.concatenate([p,corrections(p)])
    coord = (x@W)[:,:,1:]
    mu = coord.mean(1)
    out = np.empty((8,p.shape[1],64))
    for i,theta in enumerate(weights):
        center,change = theta[:,ORDER[1:]-1,:]
        values = np.empty((p.shape[1],64))
        values[:,0] = .125
        values[:,1:] = (np.einsum('ak,kna->na',change,coord)+
                        np.einsum('ak,ka->a',center-change,mu))
        out[i if i<6 else -1] = project(values@W.T)
    out[-2] = probabilities(out[-1]@BITS)
    return out
