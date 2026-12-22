"""Nested ridge calibration across laboratories and proteins with unseen-laboratory prediction."""
import numpy as np

from scripts.repeat_percentile_projection import project

METHODS = ('slopes_no_marker','slopes_no_lab','slopes_pooled','slopes_strong',
           'slopes_weak','slopes_no_bridge','slopes_no_public','slopes')
BASE = np.r_[:93,94:100,102,106,118,126]
PENALTY = np.full(127,.0001)
PENALTY[np.r_[:54,68:81,91:127]] = .00001


def moments(x,y):
    if (x.ndim!=3 or x.shape[1:]!=(6,127) or y.shape!=x.shape[:2] or len(x)==0
            or not np.isfinite(x).all() or not (0<=y.min()<=y.max()<=1)):
        raise ValueError('Expected aligned uncalibrated estimates and bounded ranks')
    rows = np.concatenate([x,y[:,:,None]-.5],axis=2).transpose(1,0,2).copy()
    return rows.transpose(0,2,1)@rows/len(x)


def eliminate(system,penalty,scale):
    """Solve a local deviation as an affine function of the coefficient at the next level."""
    if scale is None:
        return system,np.zeros_like(system)
    ridge = scale*penalty
    response = np.linalg.solve(system[...,:-1]+np.diag(ridge),system)
    # The local normal equation makes the remaining score equal to ridge × deviation.
    return ridge[:,None]*response,response


def nested(grams,penalty,alpha,beta):
    """Fit the common vector, marker deviations and nested site-marker deviations."""
    site_gram,site_map = eliminate(grams[:,:,:-1,:],penalty,beta)
    marker_gram,marker_map = eliminate(site_gram.mean(0),penalty,alpha)
    shared = marker_gram.mean(0)
    b = np.linalg.solve(shared[:,:-1]+np.diag(penalty),shared[:,-1])
    a = marker_map[:,:,-1]-marker_map[:,:,:-1]@b
    d = site_map[:,:,:,-1]-np.einsum('smij,mj->smi',site_map[:,:,:,:-1],a+b)
    return b,a,d


def score_error(g,penalty,alpha,beta,b,a,d):
    """Evaluate every active score equation on the original unreduced matrices."""
    w = b+a+d
    gradient = np.einsum('smij,smj->smi',g[:,:,:-1,:-1],w)-g[:,:,:-1,-1]
    errors = [np.max(abs(gradient.mean((0,1))+penalty*b))]
    if alpha is not None:
        errors.append(np.max(abs(gradient.mean(0)+alpha*penalty*a)))
    if beta is not None:
        errors.append(np.max(abs(gradient+beta*penalty*d)))
    return float(max(errors))


def fit(grams,exclude):
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown cohort')
    training = [g for k,g in grams.items() if k!=exclude]
    if not training:
        raise ValueError('No training studies')
    g = np.stack(training)
    if g.shape[1:]!=(6,128,128) or not np.isfinite(g).all():
        raise ValueError('Incomplete training moments')
    weights = np.zeros((8,6,127))
    report = {}
    regularization = [(None,64),(16,None),(None,None),(64,256),(4,16),(16,64),(16,64),(16,64)]
    for k,(alpha,beta) in enumerate(regularization):
        ids = BASE
        if k==5:
            ids = BASE[BASE!=126]
        elif k==6:
            ids = BASE[(BASE!=95)&(BASE!=96)]
        cols = np.r_[ids,127]
        block = g[:,:,cols,:][:,:,:,cols]
        b,a,d = nested(block,PENALTY[ids],alpha,beta)
        error = score_error(block,PENALTY[ids],alpha,beta,b,a,d)
        if not np.isfinite(error) or error>1.e-10:
            raise ValueError('Normal equations failed')
        report[METHODS[k]] = error
        # The scored study supplied no responses. Its unknown local term stays at zero.
        weights[k][:,ids] = b+a
    return weights,report


def predict(x,weights):
    if (weights.shape!=(8,6,127) or x.ndim!=3 or x.shape[1:]!=(6,127)
            or not np.isfinite(weights).all() or not np.isfinite(x).all()):
        raise ValueError('Invalid prediction dimensions or values')
    values = .5+np.einsum('nmc,kmc->knm',x,weights)
    return np.stack([project(v) for v in values])
