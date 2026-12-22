"""Correct reference count frequencies for imbalances in five visible markers."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax
from scripts.repeat_five_cdf import integral
from scripts.repeat_surface_network import GRID

METHODS=('shift_weak','shift_strong','shift_main','shift_log','shift_rotated',
         'shift_half','shift_unbalanced','shift_joint')


def features(reference,query):
    if (reference.shape!=(128,5) or query.ndim!=2 or query.shape[1]!=5 or not len(query)
            or any(not np.isfinite(v).all() or v.min()<0 for v in (reference,query))):
        raise ValueError('Require reference and query rows on five visible markers')

    def standardize(x):
        return (x-x.mean(0))/np.maximum(.25,x.std(0))

    values=np.vstack([reference,query]).astype(float)
    log=standardize(np.log1p(values)).clip(-3.,3.)
    i,j=np.triu_indices(5,1)
    x=standardize(np.column_stack([log,values>0,log[:,i]*log[:,j]]))
    return x[:128],x[128:]


def fit(r,q,penalty):
    """Solve the strictly convex exponential tilt and check both optimality and mass."""
    if penalty<=0. or r.ndim!=2 or q.ndim!=2 or r.shape[1]!=q.shape[1] or min(len(r),len(q))<1:
        raise ValueError('Require nonempty feature matrices and positive regularization')
    target=q.mean(0)
    identity=np.eye(r.shape[1])

    def loss(a):
        return logsumexp(r@a)-target@a+.5*penalty*(a@a)

    def gradient(a):
        return r.T@softmax(r@a)-target+penalty*a

    def covariance(a):
        prob=softmax(r@a)
        centered=r-prob@r
        return centered.T@(centered*prob[:,None])+penalty*identity

    # Solve independently from zero by BFGS and damped Newton iteration.
    start=np.zeros(r.shape[1])
    check=minimize(loss,start,jac=gradient,method='BFGS',options={'gtol':1.e-9})
    a=start.copy()
    for _ in range(60):
        grad=gradient(a)
        if abs(grad).max()<1.e-11:
            break
        delta=np.linalg.solve(covariance(a),grad)
        value=loss(a)
        rate=1.
        while loss(a-rate*delta)>value-.2*rate*(grad@delta)+1.e-14:
            rate*=.5
            if rate<1.e-12:
                raise ArithmeticError('Unstable reference tilt')
        a-=rate*delta
    w=len(r)*softmax(r@a)
    residual=w@r/len(w)-target
    gap=max(abs(residual+penalty*a).max(),abs(loss(a)-check.fun),abs(w.mean()-1.))
    before=np.linalg.norm(r.mean(0)-target)
    after=np.linalg.norm(residual)
    if not (np.isfinite(w).all() and w.min()>0 and gap<1.e-8 and after<=before+1.e-10):
        raise ArithmeticError('Reference weighting did not converge')
    return w,dict(effective=float(w.sum()**2/(w@w)),before=float(before),after=float(after),gap=float(gap))


def levels(y,w):
    if (y.shape!=(128,6) or not np.isfinite(y).all() or y.min()<0 or w.shape!=(128,)
            or not np.isfinite(w).all() or w.min()<0 or abs(w.mean()-1.)>1.e-12):
        raise ValueError('Expected paired counts and nonnegative mean-one weights')
    grid=np.log1p(GRID)
    prior=(grid[:-1]+grid[1:])/(2*grid[-1])
    counts=np.einsum('ijk,i->jk',y[:,:,None]<=GRID[:-1],w)
    return (counts+.25*prior)/(len(y)+.25)


def verify(cumulative,p,y,w):
    """Independently count weighted observations in each interval and sum rank overlaps."""
    widths=np.diff(np.log1p(GRID))
    peak=0.
    lo=np.arange(16)/16.
    for j in range(6):
        bins=np.searchsorted(GRID[:-1],y[:,j])
        mass=np.bincount(bins,w,minlength=len(GRID))
        mass+=.125*(np.r_[0.,widths]+np.r_[widths,0.])/widths.sum()
        edges=np.r_[0.,mass.cumsum()/mass.sum()]
        hi=np.minimum(lo[:,None]+1/16.,edges[1:])
        left=np.maximum(lo[:,None],edges[:-1])
        direct=p[:,j]@(16*np.maximum(hi-left,0.))
        peak=max(peak,abs(direct.sum(1)-1.).max(),abs(direct.cumsum(1)[:,:-1]-cumulative[:,j]).max())
    if not (peak<1.e-10 and cumulative.min()>=0 and cumulative.max()<=1.+1.e-12
            and np.diff(cumulative,axis=-1).min()>=-1.e-12):
        raise ArithmeticError('Count distribution mismatch')
    return float(peak)


def reference_weights(r,q):
    info={}
    weights=[]
    for name,n,penalty in [('weak',20,.125),('strong',20,2.),('main',10,.5),('log',5,.5),('joint',20,.5)]:
        w,info[name]=fit(r[:,:n],q[:,:n],penalty)
        weights.append(w)
    joint=weights.pop()
    weights.extend([np.roll(joint,1),.5*(1+joint),joint,joint])
    return weights,info


def forecasts(x,query,y,balanced,unbalanced):
    r,q=features(x,query)
    for p in (balanced,unbalanced):
        if (p.shape!=(len(q),6,16) or not np.isfinite(p).all()
                or p.min()<0 or np.max(abs(p.sum(-1)-1.))>1.e-10):
            raise ValueError('Expected two sets of valid bin probabilities')
    if np.max(abs(balanced.mean(0)-1/16.))>1.e-10:
        raise ValueError('First prediction must be balanced')

    weights,info=reference_weights(r,q)
    forecasts_by_method=np.empty((len(METHODS),len(q),6,64))
    peak=0.
    for i,(name,w) in enumerate(zip(METHODS,weights,strict=True)):
        p=unbalanced if name=='shift_unbalanced' else balanced
        f=levels(y,w)
        for j in range(6):
            forecasts_by_method[i,:,j]=integral(p[:,j],f[j])
        peak=max(peak,verify(forecasts_by_method[i],p,y,w))
        if p is balanced:
            peak=max(peak,float(abs(forecasts_by_method[i].mean(0)-f).max()))
    if peak>1.e-9:
        raise ArithmeticError('Balanced forecast mismatch')
    info['gap']=peak
    return forecasts_by_method.clip(0.,1.),info
