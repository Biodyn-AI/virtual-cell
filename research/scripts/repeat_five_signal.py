"""Couple the predicted adjustments of six proteins with a learned output map."""
import numpy as np
import torch

from scripts.repeat_five_covariance import joint
from scripts.repeat_percentile_projection import project

METHODS = ('signal_split_raw','signal_press_raw','signal_split','signal_press',
           'signal_errors','signal_precision','signal_shuffled','signal_strong','signal')


def signal_fit(shared, local, residual, covariance):
    """Solve for latent outputs F with a prediction F H and ordinary squared loss."""
    eigenvalues,basis = np.linalg.eigh(covariance)
    if eigenvalues.min()<=0 or not np.allclose(covariance,covariance.T,atol=1.e-13,rtol=0.):
        raise ValueError('Require a symmetric positive definite output covariance')
    h = (basis*np.sqrt(eigenvalues))@basis.T
    weights = joint(shared,local,residual@np.linalg.inv(h),np.linalg.inv(covariance))
    return *weights,h


def signal_correlation(corrections, seed=None):
    """Each participant contributes one centered moment, regardless of query count."""
    rng = np.random.default_rng(seed) if seed is not None else None
    cross = np.zeros((6,6))
    if not len(corrections):
        raise ValueError('Need at least one participant')
    for values in corrections:
        if values.shape!=(len(values),6) or not len(values) or not np.isfinite(values).all():
            raise ValueError('Require six finite corrections per cell')
        centered = values-values.mean(0)
        centered[:,np.ptp(values,axis=0)==0] = 0.
        if rng is not None:
            for column in centered.T:
                column[:] = rng.permutation(column)
        cross += centered.T@centered/len(values)
    scale = np.sqrt(np.diag(cross))
    denom = np.outer(scale,scale)
    return np.divide(cross,denom,out=np.eye(6),where=denom>0)


def design(model, panels, paired):
    blocks = [model.design(x[None],y[None]) for x,y in zip(panels,paired,strict=True)]
    reference,errors,query,initial = zip(*blocks)
    a,b = [torch.cat(items).numpy() for items in zip(*reference,strict=True)]
    return (a,b,torch.cat(errors).numpy()),query,[p[0].numpy() for p in initial]


def adjust(batch, covariance, mix=True):
    reference,query,_ = batch
    if mix:
        common,individual,h = signal_fit(*reference,covariance)
    else:
        common,individual = joint(*reference,np.linalg.inv(covariance))
        h = np.eye(6)
    changes = []
    for (u,v),w in zip(query,individual,strict=True):
        delta = np.einsum('mtk,mk->tm',u[0].numpy(),common)
        delta += np.einsum('mtk,mk->tm',v[0].numpy(),w)
        changes.append(delta@h)
    return changes


@torch.inference_mode()
def predict_signal(models, panels, paired, error_correlation, seed):
    """Estimate the shared signal once. Avoid feeding mixed predictions back into it."""
    a,b = [design(m,panels,paired) for m in models]
    def average(left,right):
        return [(u+v)*.5 for u,v in zip(left,right,strict=True)]

    eye = np.eye(6)
    prior = average(a[2],b[2])
    independent = average(adjust(a,eye),adjust(b,eye))
    r = signal_correlation(independent)
    shuffled = signal_correlation(independent,seed)
    c = .5*(eye+r)
    matrices = [c,.5*(eye+error_correlation),c,.5*(eye+shuffled),.1*eye+.9*r]
    def add(rows):
        return [v+d for v,d in zip(prior,rows,strict=True)]

    forecasts = [add(independent)]
    for i,mat in enumerate(matrices):
        changes = average(adjust(a,mat,i!=2),adjust(b,mat,i!=2))
        forecasts.append(add(changes))
    metrics = dict(correlation=r.tolist(),permuted=shuffled.tolist(),
                   eigenvalues=np.linalg.eigvalsh(matrices).tolist(),
                   condition=np.linalg.cond(matrices).tolist())
    return forecasts,metrics


def combine(parent, predictions):
    if predictions.shape!=(2,6,*parent.shape):
        raise ValueError('Expected two training rules and six output maps')
    merged = np.stack([[project(p) for p in row] for row in predictions])
    delta = merged[:,1:]-merged[:,[0]]
    updates = [*delta[:,0],*delta.mean(0)[[1,2,3,4,0]]]
    forecasts = [*merged[:,1],*(project(parent+u) for u in updates)]
    return dict(zip(METHODS,forecasts,strict=True))
