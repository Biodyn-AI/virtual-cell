"""One shared MAE calibration over archived out-of-fold predictions."""
import warnings
import numpy as np
from scipy import sparse
from scipy.optimize import linprog,OptimizeWarning

CONFIG={
    'uniform14':('all',8.,.1),'plain14':('all',8.,.1),
    'without_zero':('zero',8.,.1),'without_upper':('upper',8.,.1),
    'without_excess':('excess',8.,.1),'without_penalty':('',8.,0.),
    'more_penalty':('',8.,.5),'smaller_step':('',4.,.1),'larger_step':('',16.,.1),
    'endpoint_calibration':('',8.,.1),
}


def expand(x,raw,omit='',step=8.):
    if x.shape!=(len(raw),4) or not np.isfinite(x).all() or not np.isfinite(raw).all():
        raise ValueError('Four complete visible readings and aligned forecasts required')
    bottom=x.min()==0.
    top=x.max()==100. and np.count_nonzero(x==100.)*100>=x.size
    lo=0. if bottom else -np.inf
    hi=100. if top else np.inf
    base=np.clip(raw,lo,hi)
    parts=[base]
    strengths=dict(zero=bottom*np.mean(x==0.,axis=1),upper=top*np.mean(x==100.,axis=1),
                   excess=np.mean(np.clip((x-100.)/20.,0.,1.),axis=1))
    for k,value in strengths.items():
        if omit not in (k,'all'):
            for sign in (1.,-1.):
                parts.append(np.clip(base+sign*step*value[:,None],lo,hi))
    return np.column_stack(parts)


def balance(sites,pairs):
    sites=np.asarray(sites)
    pairs=np.asarray(pairs)
    levels=np.unique(sites)
    mass=np.zeros(len(sites))
    for s in levels:
        which=sites==s
        _,codes,n=np.unique(pairs[which],return_inverse=True,return_counts=True)
        mass[which]=1./(len(levels)*len(n)*n[codes])
    return mass


def solve(x,y,cost,penalty=0.,target=None):
    """Minimize the largest normalized site loss, plus optional L1 displacement.

    Variables are simplex weights, absolute response residuals, absolute
    displacements from the target and a free common upper limit on site losses.
    The post-solve bracket uses feasible weights and a separately projected dual.
    """
    n,m=x.shape
    if y.shape!=(n,) or cost.shape[1]!=n or np.any(cost<0) or penalty<0:
        raise ValueError('Incompatible data or costs')
    if target is None:
        target=np.ones(m)/m
    eye=sparse.eye(m,format='csr')
    rows=sparse.eye(n,format='csr')
    X=sparse.csr_matrix(x)
    k=len(cost)
    A=sparse.bmat([[X,-rows,None,None],[-X,-rows,None,None],
                   [eye,None,-eye,None],[-eye,None,-eye,None],
                   [None,sparse.csr_matrix(cost),None,sparse.csr_matrix(-np.ones((k,1)))]],format='csr')
    with warnings.catch_warnings():
        # SciPy forwards the HiGHS thread option verbatim.
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*threads.*',category=OptimizeWarning)
        solved=linprog(np.r_[np.zeros(m+n),np.full(m,penalty),1.],
            A_ub=A,b_ub=np.r_[y,-y,target,-target,np.zeros(k)],
            A_eq=np.r_[np.ones(m),np.zeros(n+m+1)][None,:],b_eq=[1.],
            bounds=[(0,None)]*(2*m+n)+[(None,None)],method='highs-ds',
            options=dict(threads=1,primal_feasibility_tolerance=1.e-9,dual_feasibility_tolerance=1.e-9))
    if not solved.success:
        raise RuntimeError(solved.message)
    w=np.maximum(solved.x[:m],0.)
    w/=w.sum()
    primal=(cost@abs(x@w-y)).max()+penalty*abs(w-target).sum()
    dual=-solved.ineqlin.marginals
    alpha=np.maximum(dual[-k:],0.)
    alpha=alpha/alpha.sum() if alpha.sum()>0. else np.full(k,1/k)
    allowance=alpha@cost
    v=np.clip(dual[:n]-dual[n:2*n],-allowance,allowance)
    s=np.clip(dual[2*n:2*n+m]-dual[2*n+m:2*n+2*m],-penalty,penalty)
    bound=(v@x+s).min()-v@y-s@target
    # Guard the printed numerical bracket for double-precision dot products.
    lower=max(0.,float(bound)-1.e-9)
    upper=float(primal)+1.e-9
    assert lower<=upper and upper-lower<5.e-7 and lower-1.e-8<=solved.fun<=upper+1.e-8
    signs=np.divide(v,allowance,out=np.zeros(n),where=allowance>0.)
    return dict(weights=w,alpha=alpha,signs=signs,lower=lower,upper=upper)


def fit(x,y,predictors,sites,pairs):
    if predictors.shape!=(len(x),14):
        raise ValueError('Only the fourteen calibration components may enter fitting')
    cost=balance(sites,pairs)
    fitted={}
    for name,(omit,step,penalty) in CONFIG.items():
        design=None
        for site in np.unique(sites):
            take=sites==site
            block=expand(x[take],predictors[take],omit,step)
            if design is None:
                design=np.empty((len(x),block.shape[1]))
            design[take]=block
        prior=np.zeros(design.shape[1])
        prior[:14]=1./14
        if name=='uniform14':
            w,certificate=prior,None
        else:
            solution=solve(design,y,cost[None,:],penalty,prior)
            w=solution['weights']
            certificate=[solution['lower'],solution['upper']]
        fitted[name]=dict(weights=w.tolist(),step=step,omit=omit,penalty=penalty,
                          certificate=certificate,calibration_mae=float(cost@abs(design@w-y)))
    return fitted


def apply(fitted,x,predictors):
    return expand(x,predictors,fitted['omit'],fitted['step'])@np.asarray(fitted['weights'])
