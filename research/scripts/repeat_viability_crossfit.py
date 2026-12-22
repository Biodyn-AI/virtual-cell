"""Cross-fitted calibration of single-drug-only viability estimates."""
import numpy as np
from scipy.optimize import minimize
from scripts.repeat_viability_median import project
from scripts.repeat_viability_screen_rule import classify, project as screen


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def starting(x,bank,scope):
    a,b,c,d = [bank[k] for k in ('boost_raw','pooled_median','joint_no_indicator','full_order')]
    low,high = project(x,.5*(a+b)),.25*c+.75*d
    return (screen((1.-scope)*low+scope*high,scope),
            (1.-scope)*a+scope*c,(1.-scope)*b+scope*d)


MODES = ('cross_affine','cross_no_interactions','cross_no_difference','cross_shuffled','crossfit')
NEEDED = ('boost_raw','pooled_median','joint_no_indicator','full_order')


def features(x,base,first,second,flags):
    n = len(x)
    require(x.shape==(n,2,3) and np.shape(flags)==(n,) and np.isin(flags,[0.,.5,1.]).all()
            and all(a.shape==(n,3,3) for a in (base,first,second)),'Invalid input dimensions')
    a,b = x[:,0,:,None],x[:,1,None,:]
    i,j = np.indices((3,3))
    u,v,d = (base-75.)/50.,(a+b-150.)/100.,(i+j-2.)/2.
    z = ((x.mean((1,2))-75.)/50.)[:,None,None]
    e = (first-second)/20.
    raw = [np.ones_like(base),u,v,z,d,e,abs(a-b)/50.,np.ptp(x,(1,2))[:,None,None]/100.,
           abs(i-j)/2.,(np.maximum(a-100.,0.)+np.maximum(b-100.,0.))/20.,
           np.maximum(base-90.,0.)/10.,np.maximum(50.-base,0.)/50.,(a==100.)|(b==100.),
           (a==100.)&(b==100.),(base-a*b/100.)/20.,(base-np.minimum(a,b))/20.,
           u*d,v*d,u*v,u*e,d*e]
    block = np.stack(np.broadcast_arrays(*raw),axis=3).clip(-2.,2.)
    require(np.isfinite(block).all(),'Invalid features')
    return np.concatenate([block,block*(2.*np.asarray(flags)-1.)[:,None,None,None]],axis=3)


def mass(pair):
    _,index,count = np.unique(pair,return_inverse=True,return_counts=True)
    return np.broadcast_to((1./(9.*len(count)*count[index]))[:,None,None],(len(pair),3,3))


def objective(w,z,y,weights):
    error = z@w-y
    dev = np.hypot(error,1.)
    return weights@dev+.0125*(w@w),z.T@(weights*error/dev)+.025*w


def independent(z,y,weights):
    """Newton updates with curvature from each held row, separate from BFGS."""
    k = z.shape[1]
    w = np.zeros(k)
    for _ in range(60):
        err = np.sum(z*w,axis=1)-y
        dev = np.sqrt(1.+err*err)
        gradient = np.sum(z*(weights*err/dev)[:,None],axis=0)+w/40.
        if abs(gradient).max()<2.e-10:
            break
        hessian = z.T@(z*(weights/dev**3)[:,None])+np.eye(k)/40.
        delta = np.linalg.solve(hessian,gradient)
        initial = objective(w,z,y,weights)[0]
        step = 1.
        while objective(w-step*delta,z,y,weights)[0]>initial+1.e-14:
            step /= 2.
            require(step>1.e-10,'Independent line search')
        w -= step*delta
    require(abs(gradient).max()<1.e-8,'Independent stationarity')
    return w


def fit(phi,residual,pair,site):
    require(phi.shape==(*residual.shape,42) and residual.shape==(len(pair),3,3) and
            np.isfinite(residual).all() and set(site)=={0,1},'Cross-fit alignment')
    rng = np.random.default_rng(33801)
    shuffled = residual.copy()
    for flag in (0,1):
        chosen = np.flatnonzero(site==flag)
        shuffled[chosen] = residual[rng.permutation(chosen)]
    weights = mass(pair).ravel()
    require(abs(weights.sum()-1.)<1.e-12,'Invalid weights')
    coef = np.zeros((len(MODES),42))
    report = {}
    keep_all = np.arange(42)
    masks = [np.r_[:6,21:27],np.arange(21),np.setdiff1d(keep_all,[5,19,20,26,40,41]),keep_all,keep_all]
    for i,(name,indices) in enumerate(zip(MODES,masks,strict=True)):
        z = np.ascontiguousarray(phi.reshape(-1,42)[:,indices])
        y = (shuffled if name=='cross_shuffled' else residual).ravel()
        result = minimize(objective,np.zeros(len(indices)),jac=True,args=(z,y,weights),
                          method='BFGS',options={'gtol':1.e-10,'maxiter':1000})
        gradient = float(np.max(abs(result.jac)))
        delta = float(np.max(abs(independent(z,y,weights)-result.x)))
        require(gradient<1.e-7 and delta<5.e-6,'No agreement on optimum')
        coef[i,indices] = result.x
        report[name] = dict(terms=len(indices),gradient=gradient,newton_delta=delta,
                            iterations=int(result.nit),status=str(result.message),objective=float(result.fun))
    return coef,report


def corrections(x,bank,coef):
    require(set(bank)==set(NEEDED) and coef.shape==(5,42),'Only four precomputed components permitted')
    scope = classify(x)
    base,a,b = starting(x,bank,scope)
    z = features(x,base,a,b,np.full(len(x),scope))
    out = {'local_only':base}
    for name,w in zip(MODES,coef,strict=True):
        out[name] = screen(base+z@w,scope)
    return out
