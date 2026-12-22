"""Calibrate RNA trajectories by hiding complete source assays."""
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from scripts import trajectory1061_issue as old

PLAN = '1afbcea63c860fc619758a1b88c298e53ea67fde4639b4b294e49396f4a9a240'
NAMES = ['1065.'+k for k in ('calibrated','start','constant','no_adapt','no_size','no_time',
                              'no_agreement','strong','weak','adaptive','linear','half','quarter','flat')]


def make(y,t,g,q,shared,noise):
    """Solve standard and outlier-weighted Gaussian conditioning in each observation mask."""
    n = len(t)
    pred = np.zeros((len(y),len(q),4))
    agreement = np.zeros(len(y))
    patterns,index = np.unique(np.isfinite(y),axis=0,return_inverse=True)
    for i,mask in enumerate(patterns):
        if not mask.any():
            continue
        take = np.flatnonzero(index==i)
        k = np.flatnonzero(mask)
        block = y[np.ix_(take,k)]
        series = g[k]
        kernel = shared[np.ix_(k,k)]
        cross = shared[k,n:]
        err = noise[np.ix_(k,k)]
        coef = np.linalg.solve(kernel+err,block.T).T
        pred[take,:,0] = coef@cross
        residual = (block-coef@kernel)**2/np.diag(err)
        multiplier = np.ones_like(block)
        means = []
        for s in np.unique(series):
            subset = series==s
            multiplier[:,subset] = residual[:,subset].mean(1,keepdims=True).clip(1.,16.)
            means.append(np.tanh(block[:,subset].mean(1)/.3))
        if len(means)>1:
            z = np.stack(means)
            agreement[take] = (z.sum(0)**2-(z*z).sum(0))/(len(z)*(len(z)-1))
        diagonal = np.diag(np.diag(err))
        pred[take,:,1] = block@np.linalg.solve(kernel+diagonal,cross)
        for j,r in enumerate([err,diagonal],2):
            # Each series forms an independent covariance block.
            for left in range(0,len(take),512):
                sl = slice(left,left+512)
                v = kernel+multiplier[sl,:,None]*r
                pred[take[sl],:,j] = np.linalg.solve(v,block[sl,:,None])[:,:,0]@cross
    size = abs(pred[:,:,:1]).clip(max=1.5)
    time = abs(np.log((15.+q)/135.)).clip(max=2.)
    return np.concatenate([pred,pred*size,pred*time[None,:,None],pred*agreement[:,None,None]],axis=2)


def design(y,t,g,q,var,r):
    b = old.basis(np.r_[t,q])
    return make(y,t,g,q,(b*var)@b.T,r)


def task(y,t,g,var,r,hidden):
    use = g!=hidden
    x = design(y[:,use],t[use],g[use],t[~use],var,r[np.ix_(use,use)])
    label = y[:,~use]
    valid = np.isfinite(label)
    return x[valid],label[valid],np.ones(valid.sum())/valid.sum()


def start(lab):
    return np.r_[([.75,.25] if lab=='Kiselev' else [.5,0.]),np.zeros(14)]


def risk(x,y,mass,prior,multiplier):
    penalty = np.repeat([.002,.01],[4,12])*multiplier
    def objective(w):
        e = x@w-y
        distance = np.hypot(e,.12)
        d = w-prior
        value = mass@distance+penalty@(d*d)
        return value,x.T@(mass*e/distance)+2*penalty*d
    return objective


def solve(x,y,mass,prior,k):
    if k==1:
        return prior.copy()
    z = x.copy()
    if k==2:
        z[:,4:] = 0.
    if k==3:
        z[:,np.arange(16)%4>=2] = 0.
    if k in (4,5,6):
        z[:,4*(k-3):4*(k-2)] = 0.
    objective = risk(z,y,mass,prior,{7:5.,8:.2}.get(k,1.))
    fit = minimize(objective,prior,jac=True,method='BFGS',options={'gtol':1.e-9})
    assert np.max(abs(fit.jac))<1.e-7,fit.message
    return fit.x


def inputs(lab):
    genes,minutes,means = old.prior.priors()
    y,t,g = old.prior.training(lab,genes)
    q = np.array([15,40,90,180,300] if lab=='Kiselev' else [20,30,40,60,120,240])
    source = old.sources(lab)
    assert all(s not in old.RECEIVERS[lab] for s in source)
    scale = np.array([.6 if s==old.prior.AUX else 1. if s=='GSE69822' else 1.5 for s in source])[g]
    mu = means[0]*(.25/.65)
    a,b = np.searchsorted(minutes,t),np.searchsorted(minutes,q)
    np.testing.assert_array_equal(minutes[a],t)
    np.testing.assert_array_equal(minutes[b],q)
    observed,(variance,noise) = old.estimate(y*scale-mu[a].T,t,g)
    return genes,observed,t,g,q,variance,noise,mu[b].T


def issue(root,lab,pin):
    old.pulse.lock(root,'issue',pin)
    old.pulse.check('docs/trajectory1065_plan.md',PLAN)
    genes,y,t,g,q,var,r,mean = inputs(lab)
    blocks = [task(y,t,g,var,r,i) for i in np.unique(g)]
    x,target,weight = [np.concatenate(v) for v in zip(*blocks,strict=True)]
    weight /= len(blocks)
    coefs = np.stack([solve(x,target,weight,start(lab),k) for k in range(9)])
    z = design(y,t,g,q,var,r)
    unit = 1. if lab=='Kiselev' else .4
    linear = unit*(mean+z[:,:,0])
    pred = np.stack([*[unit*(mean+z@w) for w in coefs],unit*(mean+z[:,:,2]),linear,
                     .5*linear,.25*linear,np.zeros_like(linear)])
    assert np.isfinite(pred).all() and pred.shape==(14,19301,len(q))
    path = root/(lab+'.npz')
    with path.open('xb') as f:
        np.savez_compressed(f,genes=genes,minutes=q,models=NAMES,sources=old.sources(lab),
                            variance=var,noise=r,weights=coefs,predictions=pred)
    print(lab,len(target),old.pulse.digest(path),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]),*sys.argv[2:])
