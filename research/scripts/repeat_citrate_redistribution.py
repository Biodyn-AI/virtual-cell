"""Calibrate disagreements between six held forecasts under a mass constraint."""
from itertools import combinations_with_replacement
import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize

ARMS = ('bias','no_bias','diagonal','square','weak','strong','rotated','half','joint')
NAMES = ['redistribute/'+k for k in ARMS[:-1]]+['redistribute543']
H = np.eye(6)-1./6


def choice(x, donors, y):
    """Select a single or half pair using the deterministic study 512 tie order."""
    weights = [(np.eye(6)[i]+np.eye(6)[j])*.5 for i,j in combinations_with_replacement(range(6),2)]
    weights.sort(key=lambda w:(w@w,tuple(w)))
    risk = .5*abs(np.einsum('we,nek->wnk',weights,x)-y).sum(2)
    mean = np.mean([risk[:,donors==d].mean(1) for d in np.unique(donors)],axis=0)
    return weights[np.flatnonzero(mean <= mean.min()+1.e-14)[0]]


def project(z):
    """Euclidean nearest nonnegative composition of unit mass."""
    order = np.sort(z,axis=1)[:,::-1]
    threshold = ((order.cumsum(1)-1)/np.arange(1,7)).max(1)
    return np.maximum(z-threshold[:,None],0.)


def design(x, mode):
    """Map the allowed coefficients to the six zero-sum responses."""
    if mode=='bias':
        x=x[:,-1:]
    elif mode=='no_bias':
        x=x[:,:-1]
    if mode=='diagonal':
        changes=x[:,:-1,None]*np.tile(H,(6,1))[None]
        intercept=x[:,-1:,None]*H[None]
        return np.concatenate([changes,intercept],axis=1).transpose(0,2,1)
    return (x[:,None,:,None]*H[None,:,None,:]).reshape(len(x),6,-1)


def solve_fit(X, r, w, penalty, square, verify):
    """Newton updates for the smoothed absolute loss and an independent BFGS check."""
    a=X.reshape(-1,X.shape[-1])
    target=r.ravel()
    weight=np.repeat(w,6)
    eye=np.eye(a.shape[1])*penalty

    def objective(b):
        err=a@b-target
        return weight@(.5*err**2 if square else np.hypot(err,.1))+.5*penalty*(b@b)

    b=np.zeros(a.shape[1])
    for _ in range(80):
        err=a@b-target
        scale=np.ones_like(err) if square else np.hypot(err,.1)
        grad=a.T@(weight*err/scale)+penalty*b
        if abs(grad).max()<2.e-10:
            break
        curvature=weight if square else .01*weight/scale**3
        step=solve((a.T*curvature)@a+eye,grad,assume_a='pos')
        rate=1.
        while objective(b-rate*step)>objective(b)-1.e-4*rate*(step@grad)+1.e-14:
            rate*=.5
            if rate<1.e-12:
                raise ArithmeticError('No descent')
        b-=rate*step
    else:
        raise ArithmeticError('Uncertified TV correction')
    discrepancy=0.
    if verify:
        def replay(other):
            u=X@other-r
            if square:
                loss,derivative=u*u/2,u
            else:
                loss=np.sqrt(u*u+.01)
                derivative=u/loss
            gradient=np.einsum('i,ij,ijk->k',w,derivative,X,optimize=False)
            return w@loss.sum(1)+penalty*np.sum(other**2)/2, gradient+penalty*other
        check=minimize(replay,np.zeros_like(b),jac=True,method='BFGS',
                       options={'gtol':1.e-10,'maxiter':500})
        discrepancy=float(np.max(abs(b-check.x)))
        if discrepancy>=1.e-7 or abs(check.fun-objective(b))>1.e-11:
            raise ArithmeticError('Independent objective mismatch')
    return b,float(abs(grad).max()),discrepancy


def forecast(x,m,d,y,held,h,verify=False):
    """The receiving outcomes are absent from this interface."""
    if (x.shape!=(len(y),6,6) or y.shape!=(len(d),6) or m.shape!=(len(y),)
            or held.shape!=(len(h),6,6) or np.unique(d).size<3
            or any(not np.isfinite(t).all() for t in (x,m,y,held,h))
            or min(m.min(),h.min())<=0):
        raise ValueError('Need complete nested predictions and positive labeled totals')
    _,ids,count=np.unique(d,return_inverse=True,return_counts=True)
    uniform=1./(count[ids]*len(count))
    w=uniform*m/(uniform@m)
    anchor=choice(x,d,y)
    shares=x/m[:,None,None]
    q=held/h[:,None,None]
    r=y/m[:,None]-np.einsum('ijk,j->ik',shares,anchor)
    base=np.einsum('ijk,j->ik',q,anchor)
    delta=shares-shares.mean(1,keepdims=True)
    scale=max(1.e-6,np.sqrt(uniform@(delta**2).sum((1,2))))
    s=max(1.e-6,np.sqrt(uniform@(r*r).mean(1)))
    train=np.column_stack([delta.reshape(len(y),-1)/scale,np.full(len(y),.5)])
    test=np.column_stack([(q-q.mean(1,keepdims=True)).reshape(len(h),-1)/scale,np.full(len(h),.5)])
    changes={}
    gradient=gap=projection=0.
    for arm in ARMS:
        if arm=='half':
            continue
        training=np.roll(train,1,axis=0) if arm=='rotated' else train
        penalty={'weak':.0625,'strong':1.}.get(arm,.25)
        b,g,err=solve_fit(design(training,arm),r/s,w,penalty,arm=='square',verify)
        gradient=max(gradient,g)
        gap=max(gap,err)
        changes[arm]=s*(design(test,arm)@b)
    changes['half']=.5*changes['joint']
    values=[]
    for arm in ARMS:
        z=base+changes[arm]
        p=project(z)
        # All positive coordinates have the same shift. Inactive ones
        # cannot improve the objective by entering the support.
        diff=z-p
        threshold=diff.max(1,keepdims=True)
        projection=max(projection,float(np.max(abs(p*(threshold-diff)))))
        values.append(h[:,None]*p)
    out=np.stack(values)
    if projection>1.e-11 or np.max(abs(out.sum(2)-h))>1.e-12 or not np.isfinite(out).all():
        raise ArithmeticError('Invalid projection or mass balance')
    return out,dict(anchor=anchor.tolist(),scale=float(scale),s=float(s),gradient=gradient,
                    replay=gap,projection=projection)
