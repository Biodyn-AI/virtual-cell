"""Use held tree and network errors to calibrate forecasts in a receiving assay."""
import numpy as np

from scripts.repeat_five_feedback import METHODS as FEEDBACK, prepare as earlier
from scripts.repeat_five_refits import METHODS as REFITS
from scripts.repeat_five_stack import METHODS as STACK

METHODS = ('without_refits','main_only','random_refits','interactions','reliability')


def exclude(names):
    blocked = set(STACK+FEEDBACK)
    if len(set(names))!=len(names) or not blocked.issubset(names):
        raise ValueError('Require a unique roster including both calibrated groups')
    return [i for i,k in enumerate(names) if k not in blocked]


def maps(values):
    """Use a fixed equal mixture by family. Dimensions end in cells, markers, estimators."""
    trees = values[...,:4].mean(-1)
    adapted = values[...,[4,5,8,9]].mean(-1)
    anchor = (trees+values[...,4]+values[...,5]+values[...,8:].mean(-1))/4
    axes = [6*anchor,10*(trees-adapted),20*(values[...,5]-values[...,4])]
    products = [a*b for i,a in enumerate(axes) for b in axes[i:]]
    nonlinear = np.stack(products+[a**3 for a in axes],axis=-1)
    raw = 6*values
    return anchor,(raw-raw.mean(-3,keepdims=True),nonlinear-nonlinear.mean(-3,keepdims=True))


def regress(z, residual):
    """Fit the same two outcomes (actual and shuffled) at three levels of pooling."""
    n,_,_,markers,k = z.shape
    x = z.transpose(0,3,1,2,4).reshape(n,markers,-1,k)
    y = residual.transpose(0,3,1,2,4).reshape(n,markers,-1,2)
    cross = (x.swapaxes(-1,-2)@np.concatenate((x,y),axis=-1))/x.shape[2]

    def ridge(terms, penalty):
        w = np.linalg.solve(terms[...,:k]+penalty*np.eye(k),terms[...,k:])
        return np.broadcast_to(w,(n,markers,k,2))

    return np.stack((ridge(cross.mean((0,1)),.01),ridge(cross.mean(0),.01),
                     ridge(cross,.1)),axis=-2)


def local(held, targets, queries):
    n = len(held)
    if (held.shape!=(n,10,128,6) or targets.shape!=(n,128,6) or len(queries)!=n):
        raise ValueError('Incomplete refit panels')
    anchor,designs = maps(held.transpose(0,2,3,1).reshape(n,4,32,6,10)-.5)
    errors = targets.reshape(n,4,32,6)-.5-anchor
    rng = np.random.default_rng(386)
    shuffled = np.array([[rng.permutation(block) for block in person] for person in errors])
    residual = np.stack([errors,shuffled],axis=-1)
    slopes = [regress(z,residual) for z in designs]
    for i,query in enumerate(queries):
        _,blocks = maps(query.transpose(1,2,0)-.5)
        changes = np.concatenate([np.einsum('cmk,mkdr->cmdr',z,w[i])
                                  for z,w in zip(blocks,slopes,strict=True)],axis=2)
        yield np.concatenate((changes[...,0],changes[...,1]),axis=2)


def prepare(names, forecasts, x, y, queries, held, targets, refits):
    # The original preparer removes study 369. Strip 376 first, retaining
    # their predecessors solely so the study 369 roster check still applies.
    keep = exclude(names)
    ids = [i for i,k in enumerate(names) if k not in FEEDBACK]
    old = earlier([names[i] for i in ids],[p[ids] for p in forecasts],
                  x,y,queries,held,targets)
    positions = [names.index(k) for k in REFITS]
    extra = local(refits,targets,[p[positions] for p in forecasts])
    for prior,changes,forecast in zip(old,extra,forecasts,strict=True):
        if prior.shape[-1]!=340 or not np.array_equal(
                prior[:,:,:54],forecast[keep[1:]].transpose(1,2,0)-.5):
            raise ValueError('Unexpected design or inherited predictor')
        yield np.concatenate([prior[:,:,:332],changes],axis=2)


def fits(grams, exclude=None):
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown laboratory')
    g = np.mean([m for k,m in grams.items() if k!=exclude],axis=0)
    if g.shape!=(345,345) or not np.isfinite(g).all():
        raise ValueError('Expected 344 regressors and one target')
    penalty = np.r_[np.full(54,1.e-5),np.full(270,.0003),np.full(20,.0001)]
    main = np.arange(54)
    base = np.r_[main,324:332]

    def ridge(ids):
        w = np.zeros(344)
        w[ids] = np.linalg.solve(g[np.ix_(ids,ids)]+np.diag(penalty[ids]),g[ids,-1])
        return w

    return dict(without_refits=ridge(base),main_only=ridge(main),
                random_refits=ridge(np.r_[base,338:344]),interactions=ridge(np.arange(332)),
                reliability=ridge(np.r_[base,332:338]))
