"""Fit all six protein residuals jointly under measured cross-marker error correlation."""
import numpy as np
import torch

from scripts.repeat_percentile_projection import project

METHODS = ('joint_split_raw','joint_press_raw','joint_split','joint_press',
           'joint_strong','joint_shuffled','joint_covariance')


def correlation(errors, seed=None):
    """Use only the four groups of held reference rows from each participant."""
    if errors.shape!=(len(errors),128,6) or not np.isfinite(errors).all() or not len(errors):
        raise ValueError('Require 128 held errors per person on six markers')
    block = errors.astype(float).reshape(-1,32,6)
    block -= block.mean(1,keepdims=True)
    if seed is not None:
        rng = np.random.default_rng(seed)
        for group in block:
            for column in group.T:
                column[:] = rng.permutation(column)
    flat = block.reshape(-1,6)
    cross = flat.T@flat
    scale = np.sqrt(np.diag(cross))
    denom = np.outer(scale,scale)
    return np.divide(cross,denom,out=np.eye(6),where=denom>0)


def joint(shared, local, residual, covariance):
    """Eliminate each person's ridge coefficients before solving the common system."""
    n,m,t,k = shared.shape
    if (m!=6 or shared.shape!=local.shape or residual.shape!=(n,t,m)
            or covariance.shape!=(m,m) or not np.isfinite(covariance).all()
            or not np.allclose(covariance,covariance.T,rtol=0.,atol=1.e-13)
            or np.linalg.eigvalsh(covariance).min()<=0):
        raise ValueError('Incompatible design or invalid error covariance')
    precision = np.linalg.solve(covariance,np.eye(m))
    eye = np.eye(m*k)
    # A block (j,l) has design j transposed times design l, weighted by
    # the corresponding precision entry. Never materialize the full design.
    x,z = [v.transpose(0,1,3,2).reshape(n,m*k,t) for v in (shared,local)]
    weights = precision.repeat(k,0).repeat(k,1)
    target = (residual@precision).transpose(0,2,1)

    def rhs(v):
        return np.einsum('nmtk,nmt->nmk',v,target).reshape(n,-1,1)

    local_system = (z@z.swapaxes(1,2))*weights+eye
    cross = (x@z.swapaxes(1,2))*weights
    parts = np.linalg.solve(local_system,np.concatenate([rhs(local),cross.swapaxes(1,2)],axis=2))
    fixed = (x@x.swapaxes(1,2))*weights
    reduced = np.concatenate([rhs(shared),fixed],axis=2)-cross@parts
    total = reduced.sum(0)
    common = np.linalg.solve(total[:,1:]+eye,total[:,:1])
    individual = parts[:,:,:1]-parts[:,:,1:]@common
    return common.reshape(m,k),individual.reshape(n,m,k)


@torch.inference_mode()
def predict_joint(model, panels, paired, matrices):
    """Encode once per participant. Preserve the actual number of queries at each site."""
    blocks = [model.design(x[None],y[None]) for x,y in zip(panels,paired,strict=True)]
    reference,errors,query,initial = zip(*blocks)
    a,b = [torch.cat(items).numpy() for items in zip(*reference,strict=True)]
    residual = torch.cat(errors).numpy()
    estimates = []
    for c in matrices:
        common,individual = joint(a,b,residual,c)
        predictions = []
        for (u,v),prior,w in zip(query,initial,individual,strict=True):
            delta = np.einsum('mtk,mk->tm',u[0].numpy(),common)
            delta += np.einsum('mtk,mk->tm',v[0].numpy(),w)
            predictions.append(prior[0].numpy()+delta)
        estimates.append(predictions)
    return estimates


def combine(parent, predictions):
    """Use changes relative to each training rule's own independent ridge forecast."""
    if predictions.shape!=(2,2,4,*parent.shape):
        raise ValueError('Expected two rules, two seeds and four covariance settings')
    merged = np.stack([[project(p) for p in row] for row in predictions.mean(1)])
    delta = merged[:,1:]-merged[:,[0]]
    updates = [*delta[:,0],*delta.mean(0)[[1,2,0]]]
    forecasts = [*merged[:,1],*(project(parent+u) for u in updates)]
    return dict(zip(METHODS,forecasts,strict=True))
