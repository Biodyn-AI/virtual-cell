"""Study 734. Empirical Bayes RNA histories and two-program residual calibration."""
import numpy as np
from scipy.special import softmax


def _steps(times,half):
    elapsed = np.maximum(times[:,None]-np.array([0.,6.,12.]),0.)
    return -np.expm1(-np.log(2.)*elapsed[None,:,:]/half[:,None,None])


def posterior(y,times,half,noise,*,sustained=False,steps=40):
    """Average signed transcript responses in a sparse Gaussian mixture.

    Each component is one amplitude and one trajectory. Conditional on the
    observed clocks, determinant and inverse updates are scalar even with a
    shared control. Keep the point mass at zero in the normalization.
    """
    axes = np.array([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[1.,-1.,0.],[1.,-2.,0.]])
    if sustained:
        axes = axes[:1]
    shapes = np.repeat(axes,3,axis=0)*np.tile([.2,.75,2.],len(axes))[:,None]
    design = _steps(times,half) @ shapes.T
    valid = np.isfinite(y)
    active = valid[:,-1]
    odds = np.zeros((len(y),1+len(shapes)))
    mean = np.zeros((len(y),len(shapes)))
    for take in np.unique(valid[active],axis=0):
        rows = (valid==take).all(axis=1)
        x = design[rows][:,take]
        precision = np.linalg.inv(noise[np.ix_(take,take)])
        score = np.einsum("nt,ntc->nc",y[rows][:,take]@precision,x)
        divisor = 1.+np.einsum("ntc,tu,nuc->nc",x,precision,x)
        mean[rows] = score/divisor
        odds[rows,1:] = .5*(score*mean[rows]-np.log(divisor))
    prior = np.ones(odds.shape[1])
    for step in range(steps+1):
        weights = softmax(odds+np.log(prior),axis=1)
        if step!=steps:
            prior = 1.+weights[active].sum(axis=0)
    return (weights[:,1:]*mean) @ shapes


def convolve(coeff,half,protein,*,lag=0.):
    """Two first-order stages, limited continuously at equal rates."""
    age = np.maximum(0.,24.-lag-np.array([0.,6.,12.]))
    a,k = np.log(2.)/half[:,None],np.log(2.)/protein[:,None]
    slow,fast = np.minimum(a,k),np.maximum(a,k)
    d = (fast-slow)*age
    divided = np.divide(-np.expm1(-d),d,out=np.ones_like(d),where=d!=0)
    kernel = 1.-np.exp(-slow*age)*(1.+slow*age*divided)
    return np.einsum("ij,ij->i",coeff,kernel)


def interpolate(y,times,at):
    """Linearly interpolate from a true zero change, skipping unavailable early clocks."""
    out = np.zeros((len(y),len(at)))
    patterns, ids = np.unique(np.isfinite(y),axis=0,return_inverse=True)
    for i,good in enumerate(patterns):
        if not good[-1]:
            continue
        knots = np.r_[0.,times[good]]
        basis = np.array([np.interp(at,knots,v) for v in np.eye(len(knots))[1:]])
        out[ids==i] = y[ids==i][:,good] @ basis
    return out


def piecewise(y,times,protein):
    """Exact protein integration over each linear RNA segment."""
    k = np.log(2.)/protein
    grid = interpolate(y,times,times)
    p,u,start = np.zeros(len(y)),np.zeros(len(y)),0.
    for end,v in zip(times,grid.T,strict=True):
        d = k*(end-start)
        fraction = -np.expm1(-d)
        p = p+fraction*(u-p)+(v-u)*(1.-fraction/d)
        u,start = v,end
    return p


def scramble(y,reference):
    result = y.copy()
    valid = np.isfinite(y[:,-1])
    deciles = np.searchsorted(np.quantile(y[valid,-1],np.arange(1,10)/10.),y[:,-1])
    rng = np.random.default_rng(734)
    for status in (False,True):
        for j in range(10):
            ids = np.flatnonzero(valid & (reference==status) & (deciles==j))
            result[ids,:-1] = y[rng.permutation(ids),:-1]
    return result


def _mad(y):
    return np.nanmedian(np.abs(y-np.nanmedian(y,axis=0)),axis=0)/.67449


def paths(values,times,reference,half,protein,*,shared=False,sustained=False):
    """Estimate the same candidate and control features without any protein outcomes."""
    valid = np.isfinite(values[:,-1])
    y = np.where(valid[:,None],values,np.nan)
    y = (y-np.nanmedian(y,axis=0)).clip(-5.,5.)
    sigma = np.maximum(.02,np.minimum(_mad(y[reference]),.9*_mad(y)))
    if not np.all(np.isfinite(sigma)):
        raise ValueError("No reference for at least one RNA time")
    cov = np.diag(sigma**2)
    if shared:
        cov = .5*(cov+np.outer(sigma,sigma))
    coeff = posterior(y,times,half,cov,sustained=sustained)
    grid = np.array([2.,4.,6.,12.,24.])
    curves = np.einsum("nti,ni->nt",_steps(grid,half),coeff)
    fitted = dict(kinetic=convolve(coeff,half,protein),fast=convolve(coeff,half,protein/2),
                  slow=convolve(coeff,half,protein*2),lag=convolve(coeff,half,protein,lag=2.),
                  common=convolve(coeff,half,np.full(len(half),24.)),linear=piecewise(y,times,protein),
                  end=curves[:,-1],interp=interpolate(y,times,grid),trajectory=curves,coeff=coeff)
    return {k:np.where(valid,x-np.median(x[valid]),0.) if x.ndim==1 else x for k,x in fitted.items()}


def _fit(x,y,mask,local):
    """Shared and donor-specific residual coefficients under a quadratic prior."""
    width = x.shape[2]
    selected = np.where(mask)
    z = x[selected]
    design = z
    penalty = np.full(width,.001)
    if local:
        first = z*(selected[0]==0)[:,None]
        design = np.column_stack((z,first,z-first))
        penalty = np.r_[penalty,np.full(width*2,.004)]
    if not mask.any(1).all():
        raise ValueError("Need both donor programs")
    weights = .5/mask.sum(1)[selected[0]]
    deviation = y[selected]-z[:,0]
    weight = weights
    for _ in range(13):
        left = design.T*weight
        beta = np.linalg.solve(left@design+np.diag(penalty),left@deviation)
        weight = weights*(.12/np.maximum(abs(deviation-design@beta),.12))
    return (beta[:width],beta[:width]+beta[width:].reshape(2,width) if local else
            np.tile(beta,(2,1)))


def outside(x,y,mask,block,*,local=True):
    """Two donors' out-of-block predictions for estimating common error."""
    forecast = x[:,:,0].copy()
    for b in np.unique(block):
        hold = block==b
        _,coefs = _fit(x,y,mask & ~hold,local)
        forecast[:,hold] += np.einsum("dnk,dk->dn",x[:,hold],coefs)
    return forecast


def effect(residual,mask):
    """Empirical donor covariance and shrinkage of incomplete gene pairs."""
    r = np.where(mask,residual,np.nan)
    r -= np.nanmedian(r,axis=1,keepdims=True)
    limit = 3.*np.maximum(.02,_mad(r.T))[:,None]
    r = np.where(mask,np.clip(r,-limit,limit),0.)
    second = np.sum(r*r,axis=1)/mask.sum(1)
    common = mask.all(0)
    v = np.clip(np.mean(r[0,common]*r[1,common]),0.,.5*second.min()) if common.any() else 0.
    weights = v/np.maximum(second-v,.0004)
    return (weights@r)/(1.+weights@mask),float(v)


def predict(x,y,mask,block,test,*,local=True):
    common,_ = _fit(x,y,mask,local)
    base = test[:,0]+test@common
    fitted = outside(x,y,mask,block,local=local)
    shift,v = effect(y-fitted,mask)
    return dict(history=base+shift,no_match=base,v=v,coefficients=common.tolist())
