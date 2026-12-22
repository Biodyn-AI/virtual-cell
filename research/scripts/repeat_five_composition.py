"""Calibrate marker ranks using the level and composition of five visible counts."""
import numpy as np

from scripts.repeat_five_refits import METHODS as REFITS
from scripts.repeat_five_reliability import METHODS as EARLIER, maps, prepare as earlier
from scripts.repeat_five_stack import project_all

METHODS = ('level_only','balance_only','log_only','shuffled_level','composition')
CORE = np.r_[0:54,324:338]


def features(x):
    """Use only the five visible channels, including all visible query rows."""
    if x.shape != (len(x),5) or x.dtype.kind not in 'ui' or x.min()<0:
        raise ValueError('Expected five nonnegative integer counts')
    x = x.astype(float)

    def norm(v):
        return ((v-v.mean(0))/np.maximum(v.std(0),.15)).clip(-4,4)

    log = norm(np.log1p(x))
    total = x.sum(1,keepdims=True)
    levels = norm(np.column_stack([np.log1p(total),np.median(log,axis=1),np.log1p(total-x)]))
    # Keep marker zero in the numerator so complementary partitions occur once.
    included = np.column_stack((np.ones(15),(np.arange(15)[:,None]>>np.arange(4))&1))
    left = (x+.5)@included.T
    right = (x+.5)@(1-included).T
    return levels,norm(np.log(left)-np.log(right)),log


def design(groups, anchor, size):
    level,balance,raw = groups
    if len(anchor)%size or anchor.shape!=(len(level),6):
        raise ValueError('Expected complete scoring groups')

    def center(v):
        blocks = v.reshape(-1,size,v.shape[-1])
        return (blocks-blocks.mean(1,keepdims=True)).reshape(v.shape)

    def both(z):
        return center(np.column_stack((z,z*z)))

    def interact(z):
        return center(np.column_stack([z*level[:,[k]] for k in (0,1)]))

    return both(level),both(balance),interact(balance),interact(6*(anchor-.5)),both(raw)


def regress(z, residual):
    """Share one fit over people in a laboratory and regularize individual fits more."""
    k = z.shape[-1]
    g = (z.swapaxes(-1,-2) @ np.concatenate((z,residual),axis=2))/z.shape[1]

    def ridge(matrix, penalty):
        return np.linalg.solve(matrix[...,:k]+penalty*np.eye(k),matrix[...,k:])

    return ridge(g.mean(0),.1),ridge(g,1.)


def directions(x, queries, held, targets, forecasts):
    anchor = maps(held.transpose(0,2,3,1)-.5)[0]+.5
    error = (targets-anchor)*(32./31.)
    rng = np.random.default_rng(389)
    permuted = np.array([[rng.permutation(block) for block in person]
                         for person in error.reshape(-1,4,32,6)]).reshape(error.shape)
    residual = np.concatenate([error,permuted],axis=2)
    raw = [features(np.vstack([v,q])) for v,q in zip(x,queries,strict=True)]
    train = [design([u[:128] for u in g],a,32) for g,a in zip(raw,anchor,strict=True)]
    slopes = [regress(np.stack(z),residual) for z in zip(*train,strict=True)]
    for i,(g,p) in enumerate(zip(raw,forecasts,strict=True)):
        query_anchor = maps(p.transpose(1,2,0)-.5)[0]+.5
        blocks = design([u[128:] for u in g],query_anchor,len(query_anchor))
        changes = np.stack([z@w for z,(shared,individual) in zip(blocks,slopes,strict=True)
                            for w in (shared,individual[i])],axis=2)
        yield np.concatenate((changes[:,:6],changes[:,6:,:8]),axis=2)


def reduce_inputs(names, forecasts):
    """Drop all predictions fit on other query cohorts before building regressors."""
    if len(set(names))!=len(names) or not set(EARLIER).issubset(names):
        raise ValueError('Missing or duplicated historical estimates')
    ids = [i for i,k in enumerate(names) if k not in EARLIER]
    return [names[i] for i in ids],[p[ids] for p in forecasts]


def prepare(names, forecasts, x, y, queries, held, targets, refits):
    # The study 386 preparer removes both earlier fitted groups (369 and 376).
    clean,values = reduce_inputs(names,forecasts)
    original = earlier(clean,values,x,y,queries,held,targets,refits)
    indices = [clean.index(k) for k in REFITS]
    extra = directions(x,queries,refits,targets,[p[indices] for p in values])
    for prior,changes in zip(original,extra,strict=True):
        yield np.concatenate([prior[:,:,CORE],changes],axis=2)


def fits(grams, exclude=None):
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown laboratory')
    g = np.mean([m for k,m in grams.items() if k!=exclude],axis=0)
    if g.shape!=(87,87) or not np.isfinite(g).all():
        raise ValueError('Expected 86 regressors and one target')
    penalty = np.r_[np.full(54,1.e-5),np.full(32,1.e-4)]

    def ridge(group):
        ids = np.r_[np.arange(68),68+np.asarray(group)]
        w = np.zeros(86)
        w[ids] = np.linalg.solve(g[np.ix_(ids,ids)]+np.diag(penalty[ids]),g[ids,-1])
        return w

    groups = ([0,1],[2,3],[8,9],range(10,18),range(8))
    return {k:ridge(group) for k,group in zip(METHODS,groups,strict=True)}
