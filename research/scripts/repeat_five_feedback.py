"""Learn how reference-cell errors transfer across distinct historical assays."""
import numpy as np
from scipy.stats import rankdata

from scripts.repeat_five_stack import METHODS as CALIBRATED, design, expand
from scripts.repeat_five_rotations import METHODS as ROTATIONS


METHODS = ('no_errors','own_errors','peer_errors','visible_errors','main','rotated_errors','feedback')
ANCHORS = ('untrained_pool','shared','matched','context')


def select(names):
    """Remove every predictor fitted on other receiving cohorts before learning new weights."""
    if len(set(names)) != len(names) or not set(CALIBRATED).issubset(names):
        raise ValueError('Missing or duplicated historical predictors')
    ids = [i for i,k in enumerate(names) if k not in CALIBRATED]
    return ids, [names[i] for i in ids]


def center(x):
    return x-x.mean(axis=-2, keepdims=True)


def covariates(x, estimates):
    """Compute each design within one held block or query group, including tied values."""
    mid = center(rankdata(x, method='average', axis=-2))*np.sqrt(12)/x.shape[-2]
    log = np.log1p(x)
    scaled = center(log)/np.maximum(.15,log.std(axis=-2,keepdims=True))
    predicted = 6*center(estimates)
    left,right = np.triu_indices(6)
    return mid, scaled, predicted, center(predicted[...,left]*predicted[...,right])


def transfer(x, residual):
    """Use one separate system per person and a second one omitting that person."""
    n = len(x)
    if n < 2:
        raise ValueError('Peer correction requires at least two people')
    design = x.reshape(n,-1,x.shape[-1])
    y = residual.reshape(n,-1,residual.shape[-1])
    products = design.transpose(0,2,1) @ np.concatenate([design,y],axis=-1)/design.shape[1]
    # Explicit exclusion avoids subtracting potentially large personal moments.
    peers = np.stack([products[np.arange(n)!=i].mean(0) for i in range(n)])
    k = design.shape[-1]

    def solve(g):
        return np.linalg.solve(g[:,:,:k]+.25*np.eye(k), g[:,:,k:])
    return solve(products), solve(peers)


def prepare(names, forecasts, x, y, queries, held, targets):
    """Yield one matrix at a time to bound memory when cohorts have many cells."""
    ids,eligible = select(names)
    features, summaries = design([p[ids] for p in forecasts], eligible, y)
    if held.shape != (len(x),6,128,6) or targets.shape != (len(x),128,6):
        raise ValueError('Require a complete set of held-block rank estimates')
    blocks = (len(x),4,32)
    reference = held[:,[ROTATIONS.index(k) for k in ANCHORS]].mean(1)
    designs = covariates(x.reshape(*blocks,5),reference.reshape(*blocks,6))
    error = (targets-reference).reshape(*blocks,6)
    rng = np.random.default_rng(376)
    permuted = np.array([[rng.permutation(block) for block in person] for person in error])
    slopes = [transfer(z,np.concatenate((error,permuted),axis=-1)) for z in designs]
    indices = [names.index(k) for k in ANCHORS]
    for i,(query,p,f,s) in enumerate(zip(queries,forecasts,features,summaries,strict=True)):
        query_design = covariates(query,p[indices].mean(0))
        corrections = np.stack([z@pair[group][i] for group in range(2)
                                for z,pair in zip(query_design,slopes,strict=True)],axis=-1)
        yield np.concatenate((expand(f,s),corrections[:,:6],corrections[:,6:]),axis=-1)


def fits(grams, exclude=None):
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown held laboratory')
    g = np.mean([item for key,item in grams.items() if key != exclude],axis=0)
    k = (len(g)-17)//6
    if 6*k+17!=len(g) or k<=0 or not np.isfinite(g).all():
        raise ValueError('Require six forecast blocks and 16 error columns')
    main = np.arange(k)
    stack = np.arange(k*6)
    errors = len(stack)+np.arange(8)
    penalty = np.r_[np.full(k,.00001),np.full(k*5,.0003),np.full(16,.0001)]

    def ridge(ids):
        w = np.zeros(len(g)-1)
        w[ids] = np.linalg.solve(g[np.ix_(ids,ids)]+np.diag(penalty[ids]), g[ids,-1])
        return w

    return dict(no_errors=ridge(stack), own_errors=ridge(np.r_[stack,errors[:4]]),
                peer_errors=ridge(np.r_[stack,errors[4:]]),
                visible_errors=ridge(np.r_[stack,errors[[0,1,4,5]]]), main=ridge(main),
                rotated_errors=ridge(np.r_[stack,errors+8]), feedback=ridge(np.r_[stack,errors]))
