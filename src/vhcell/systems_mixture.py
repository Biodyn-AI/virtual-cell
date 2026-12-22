"""An empirical noise model and Bayesian averaging over RNA synthesis time courses."""
import numpy as np
from scipy.linalg import block_diag
from scipy.special import softmax


def basis(half, times):
    """Exact response of one decaying pool to each of three disjoint birth windows."""
    elapsed = np.maximum(0., np.asarray(times)[:,None]-np.array([0.,30.,90.]))
    sustained = -np.expm1(-np.log(2)*elapsed[None]/half[:,None,None])
    return -np.diff(sustained, axis=2, append=0.)


def posterior(values, half, clocks, query, covariance, use_null):
    """Integrate all drive amplitudes exactly for genes with the same observation mask."""
    source = basis(half,clocks)
    joined = np.concatenate((source,basis(half,query)),axis=1)
    terms = [joined.sum(-1, keepdims=True),joined[:,:,:1],joined,joined[:,:,2:]]
    n, m = values.shape
    log_weight, means = [], []
    if use_null:
        _, logdet = np.linalg.slogdet(covariance)
        squared = (values*np.linalg.solve(covariance, values.T).T).sum(1)
        log_weight.append(np.log(.8)-.5*(squared+logdet))
        means.append(np.zeros((n,len(query))))
    for matrix in terms:
        train = matrix[:,:m]
        scale = np.sqrt(np.square(train).sum(-1).mean(1))
        # A basis with no active interval in training has zero posterior mean.
        design = matrix/np.where(scale>0,scale,1.)[:,None,None]
        gram = design @ design[:,:m].transpose(0,2,1)
        for sd in (.15,.5,1.5):
            kernel = covariance[None] + sd**2*gram[:,:m]
            sign, logdet = np.linalg.slogdet(kernel)
            if np.any(sign<=0):
                raise ArithmeticError('Nonpositive marginal covariance')
            coefficients = np.linalg.solve(kernel, values[:,:,None])
            squared = (values*coefficients[:,:,0]).sum(1)
            log_weight.append(np.log(.05/3)-.5*(squared+logdet))
            means.append(sd**2*(gram[:,m:] @ coefficients)[:,:,0])
    return np.einsum('kn,knq->nq', softmax(np.stack(log_weight),axis=0), np.stack(means))


def predict(half_times, training, genes, minutes, *, use_null=True):
    """Use only the other program's responses. Missing source observations carry no weight."""
    minutes = np.asarray(minutes, dtype=float)
    if (len(genes) != len(set(genes)) or not len(genes) or not len(training)
            or not np.isfinite(minutes).all() or minutes.min()<0):
        raise ValueError('Require unique targets, source curves and valid clocks')
    responses, clocks, errors = [], [], []
    for symbols, times, observed in training:
        mapping = {g:i for i,g in enumerate(symbols)}
        if (len(mapping)!=len(symbols) or not set(genes)<=mapping.keys()
                or observed.shape!=(len(symbols),len(times)) or np.any(np.diff(times)<=0)
                or np.min(times)<=0 or not np.isfinite(times).all() or np.isinf(observed).any()):
            raise ValueError('Misaligned or invalid training curves')
        chosen = observed[[mapping[k] for k in genes]]
        deviations = []
        for column in chosen.T:
            vals = column[np.isfinite(column)]
            if len(vals):
                deviations.append(np.median(abs(vals-np.median(vals)))/.67449)
        sigma = max(.05, float(np.median(deviations))) if deviations else .05
        errors.append(np.eye(len(times))*sigma**2 + .1**2)
        responses.append(chosen)
        clocks.extend(times)
    y = np.concatenate(responses,axis=1)
    times = np.asarray(clocks)
    covariance = block_diag(*errors)
    half = np.array([half_times.get(g,240.) for g in genes])
    if not np.isfinite(half).all() or half.min()<=0:
        raise ValueError('Invalid half-time')
    predictions = np.zeros((len(genes),len(minutes)))
    finite = np.isfinite(y)
    for mask in np.unique(finite,axis=0):
        if not mask.any():
            continue
        rows = (finite==mask).all(1)
        predictions[rows] = posterior(y[rows][:,mask], half[rows], times[mask],
                                      np.minimum(minutes,times.max()),covariance[np.ix_(mask,mask)],use_null)
    return predictions
