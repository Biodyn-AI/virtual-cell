"""Calibrate confidence jointly across marker subsets with separately penalized slopes."""
import numpy as np

from scripts.repeat_five_contextual import ANCHORS
from scripts.repeat_five_fusion import DIRECT, validate
from scripts.repeat_five_pattern import BITS, ORDER, W, probabilities, project

METHODS = ('hierarchy_tied','hierarchy_linear','hierarchy_no_continuous','hierarchy_no_split',
           'hierarchy_strong','hierarchy_no_public','hierarchy_product','hierarchical')
PENALTY = np.r_[np.full(37,.0001),np.full(30,.0003)]


def features(p):
    validate(p[:36])
    if (len(p)!=44 or not (0<=p[-1].min()<=p[-1].max()<=1.+2.e-12)
            or not np.allclose(p[-1].sum(1),1.,rtol=0.,atol=2.e-11)):
        raise ValueError('Require 36 original forecasts and eight continuous alternatives')
    anchors = p[[DIRECT.index(k) for k in ANCHORS]]
    # The final three columns use a consensus rebuilt without the public classifiers.
    q = np.concatenate([anchors,anchors.mean(0,keepdims=True),p[[27,43]],anchors[:4].mean(0,keepdims=True)])
    curves = np.maximum(0.,q[:,None]-np.array([.02,.08,.25])[None,:,None,None])
    curves -= curves.mean(-1,keepdims=True)
    return np.concatenate([p[:36],p[-1:],curves.reshape(30,*p.shape[1:])])


def moments(p,codes):
    if codes.shape!=(p.shape[1],) or codes.dtype.kind not in 'ui' or codes.min()<0 or codes.max()>63:
        raise ValueError('Require integer response codes 0 through 63')
    z = np.concatenate([features(p)@W,W[codes][None]])[:,:,1:].transpose(2,0,1).copy()
    center = z.mean(2,keepdims=True)
    z -= center
    return np.stack([center@center.transpose(0,2,1),z@z.transpose(0,2,1)/p.shape[1]])


def solve(g,penalty,count,strength):
    """Eliminate the subset deviations, which are active only on the first count columns."""
    reduced = g[:,:-1].copy()
    if count:
        local = np.linalg.solve(g[:,:count,:count]+np.diag(penalty[:count]*strength),g[:,:count])
        reduced -= g[:,:-1,:count]@local
    global_system = reduced.sum(0)
    shared = np.linalg.solve(global_system[:,:-1]+np.diag(penalty),global_system[:,-1])
    weights = np.tile(shared,(len(g),1))
    if count:
        weights[:,:count] += local[:,:,-1]-local[:,:,:-1]@shared
    return weights


def columns(k):
    if k==2:
        return np.r_[:36,37:61]
    if k==5:
        return np.r_[:34,36:49,58:67]
    return np.arange(64)


def _mean(grams,exclude):
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown cohort')
    training = [g for k,g in grams.items() if k!=exclude]
    if not training:
        raise ValueError('No training studies')
    g = np.mean(training,axis=0)
    if g.shape!=(2,63,68,68) or not np.isfinite(g).all():
        raise ValueError('Incomplete training matrices')
    return g


def _fit(g,ids,count,strength):
    weights = np.zeros((2,63,67))
    cols = np.r_[ids,67]
    for j,block in enumerate(g):
        for order in range(1,7):
            pos = np.flatnonzero(ORDER[1:]==order)
            weights[j][np.ix_(pos,ids)] = solve(block[np.ix_(pos,cols,cols)],PENALTY[ids],count,strength)
    if len(g)==1:
        weights[1] = weights[0]
    return weights


def fit_previous(grams,exclude):
    return _fit(_mean(grams,exclude),np.arange(37),37,1.)[:,:,:37]


def fit(grams,exclude):
    g = _mean(grams,exclude)
    arms = []
    for k in range(7):
        ids = columns(k)
        count = 0 if k==0 else 37 if k==1 else len(ids)
        block = g.sum(0,keepdims=True) if k==3 else g
        arms.append(_fit(block,ids,count,4. if k==4 else 1.))
    return np.stack(arms)


def predict(p,weights):
    if weights.shape!=(7,2,63,67) or not np.isfinite(weights).all():
        raise ValueError('Invalid coefficients')
    x = (features(p)@W)[:,:,1:]
    mu = x.mean(1,keepdims=True)
    within = x-mu
    out = np.empty((8,p.shape[1],64))
    for k,(center,change) in enumerate(weights):
        values = np.empty((p.shape[1],64))
        values[:,0] = .125
        values[:,1:] = np.einsum('ak,kna->na',center,mu)+np.einsum('ak,kna->na',change,within)
        out[k if k<6 else -1] = project(values@W.T)
    out[-2] = probabilities(out[-1]@BITS)
    return out
