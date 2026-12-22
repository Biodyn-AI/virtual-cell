"""Recover squared-error inner products and test common weights across cohorts."""
import numpy as np
from scipy.optimize import minimize


def require(condition,reason):
    if not condition: raise ValueError(reason)


def recover(points,names):
    """Residual Gram from equal pairs, verified on both quarter mixtures."""
    i,j=np.triu_indices(len(names),1)
    diag=np.asarray([points[k] for k in names])
    def pair(prefix):
        return np.asarray([points[f'{prefix}{names[a]}+{names[b]}'] for a,b in zip(i,j)])
    off=2*pair('')-.5*(diag[i]+diag[j])
    err=max(float(abs(pair(p)-w*w*diag[i]-(1-w)**2*diag[j]-2*w*(1-w)*off).max())
            for p,w in [('25:',.25),('75:',.75)])
    g=np.zeros((diag.shape[1],len(names),len(names)))
    k=np.arange(len(names))
    g[:,k,k]=diag.T
    g[:,i,j]=g[:,j,i]=off.T
    mineig=float(np.linalg.eigvalsh(g).min())
    require(err<2e-12 and mineig>-1e-10,'Invalid Gram matrix or inconsistent pair score')
    return g,err,mineig


def _simplex(g):
    """Active-set convex minimization with a linearization certificate."""
    require(np.isfinite(g).all(),'Invalid training input')
    n=len(g)
    original=g
    # Nearly coincident forecast columns can be singular after CSV rounding.
    # Stabilize the active set only, then certify against the original matrix.
    g=g+np.eye(n)*1e-10
    x=np.zeros(n)
    x[np.argmin(np.diag(g))]=1.
    for _ in range(5*n+100):
        v=g@x
        enter=int(v.argmin())
        gap=2*(x@v-v[enter])
        if gap<2e-12:
            unregularized=original@x
            return x,max(float(2*(x@unregularized-unregularized.min())),0.)
        idx=np.union1d(np.flatnonzero(x>0),[enter])
        while True:
            # Optimize over the active affine hull. Duplicate columns may
            # produce a singular matrix, for which least squares suffices.
            h=g[np.ix_(idx,idx)]
            system=np.ones((len(idx)+1,)*2)
            system[:-1,:-1]=h-h.mean()
            system[-1,-1]=0.
            target=np.zeros(len(system))
            target[-1]=1.
            z=np.linalg.lstsq(system,target,rcond=1e-14)[0][:-1]
            if z.min()>=-1e-13:
                x[:]=0.
                x[idx]=z.clip(0.)
                x/=x.sum()
                break
            neg=z<0.
            step=np.min(x[idx][neg]/(x[idx][neg]-z[neg]))
            x[idx]+=step*(z-x[idx])
            x[x<1e-14]=0.
            x/=x.sum()
            idx=np.flatnonzero(x>0)
    raise RuntimeError('Simplex failed to certify')


def optimise(grams):
    w,gap=zip(*[_simplex(g) for g in grams])
    return np.stack(w),float(np.mean(gap))


def out_of_lab(grams,held):
    return optimise(np.delete(grams,held,0).mean(0))


def objective(grams,w):
    return np.einsum('mi,lmij,mj->l',w,grams,w)/w.shape[0]


def minimax(grams,best):
    """Relative loss ratio. Dual variables weight laboratories on the simplex."""
    normalized=grams/best[:,None,None,None]
    n=len(best)
    best_hi,best_lo=np.inf,-np.inf
    def dual(alpha):
        nonlocal best_hi,best_lo,best_weights,dual_weights
        a=np.maximum(alpha,0.)
        a/=a.sum()
        w,gap=optimise(np.tensordot(a,normalized,axes=1))
        costs=objective(normalized,w)
        value=a@costs
        if max(costs)<best_hi: best_hi,best_weights=float(max(costs)),w
        if value-gap>best_lo: best_lo,dual_weights=float(value-gap),a
        # The gradient of the minimum over weights is the laboratory loss vector.
        return (1-value)*1000,(1-costs)*1000
    best_weights=dual_weights=None
    minimize(dual,np.ones(n)/n,jac=True,method='SLSQP',bounds=[(0.,1.)]*n,
             constraints={'type':'eq','fun':lambda a:a.sum()-1,'jac':lambda a:np.ones(n)},
             options={'ftol':1e-14,'maxiter':500})
    require(-1e-11<=best_hi-best_lo<1e-8,f'Minimax certificate gap {best_hi-best_lo}')
    return best_weights,dual_weights,best_lo,best_hi
