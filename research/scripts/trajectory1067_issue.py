"""Link the auxiliary series to the other program only through cross-covariance."""
from pathlib import Path
import sys
import numpy as np
from scripts import trajectory1065_issue as prior
from scripts.trajectory1061_issue import basis,pulse,sources

PLAN = '6aba76c02d418d15a3d3a43c8cdf395f3e3525f8a4135e7eae48ccd3b9ac0020'
NAMES = ['1067.'+k for k in ('linked','fallback','magnitude','sign','weak','strong','uniform',
                             'up','down','reverse','linear','half','quarter','flat')]


def evidence(y,cov):
    """Compare conditional and marginal Wolfer densities, leaving each marginal intact."""
    masks,ids = np.unique(np.isfinite(y),axis=0,return_inverse=True)
    stats = np.zeros((len(y),5))
    v = cov[-1,-1]
    for i,mask in enumerate(masks):
        k = np.flatnonzero(mask[:-1])
        if not mask[-1] or not len(k):
            continue
        take = np.flatnonzero(ids==i)
        w = y[take,-1]
        a = np.linalg.solve(cov[np.ix_(k,k)],cov[k,-1])
        mu = y[np.ix_(take,k)]@a
        r2 = cov[k,-1]@a/v
        assert 0.<=r2<1.
        def ratio(z):
            return .5*(z*z/v-(z-mu)**2/(v*(1.-r2))-np.log1p(-r2))
        stats[take] = np.column_stack((ratio(w),np.tanh(.5*mu*mu/v),np.sign(mu*w),
                                       ratio(w[::-1]),np.full(len(w),r2)))
    return stats


def predict(lab,y,t,q,var,noise,mean):
    assert t[-1]==120 and not noise[-1,:-1].any()
    b = basis(np.r_[t,q])
    shared = (b*var)@b.T
    n = len(t)
    cov = shared[:n,:n]+noise
    stats = evidence(y,cov)
    def linear(errors):
        out = mean.copy()
        masks,ids = np.unique(np.isfinite(y),axis=0,return_inverse=True)
        for i,mask in enumerate(masks):
            if mask.any():
                k = np.flatnonzero(mask)
                out[ids==i] += y[ids==i][:,k]@np.linalg.solve(errors[np.ix_(k,k)],shared[k,n:])
        return out*(1. if lab=='Kiselev' else .4)
    base = linear(cov)
    fallback = (.75*base+.25*linear(shared[:n,:n]+np.diag(np.diag(noise)))
                if lab=='Kiselev' else .375*base)
    rho2 = shared[n-1,n:]**2/np.maximum(shared[n-1,n-1]*np.diag(shared)[n:],1.e-30)
    link = np.tanh(.5*stats[:,0:1])
    shift = .75*rho2*link
    shifts = [shift,0.,.75*rho2*stats[:,1:2],.75*rho2*stats[:,2:3],.5*shift,2.*shift,
              .75*link,np.maximum(shift,0.),np.minimum(shift,0.),.75*rho2*np.tanh(.5*stats[:,3:4])]
    adjusted = [fallback*np.clip(1.+d,0.,2.) for d in shifts]
    return np.stack([*adjusted,base,.5*base,.25*base,np.zeros_like(base)]),stats,rho2


def issue(root,lab,pin):
    pulse.lock(root,'issue',pin)
    pulse.check('docs/trajectory1067_plan.md',PLAN)
    genes,y,t,g,q,var,r,mean = prior.inputs(lab)
    assert (g==g.max()).sum()==1 and g[-1]==g.max() and sources(lab)[-1]=='GSE14987'
    pred,stats,time = predict(lab,y,t,q,var,r,mean)
    assert np.isfinite(pred).all() and pred.shape==(14,19301,len(q))
    path = root/(lab+'.npz')
    with path.open('xb') as f:
        np.savez_compressed(f,genes=genes,minutes=q,models=NAMES,sources=sources(lab),
                            variance=var,noise=r,predictions=pred,stats=stats,rho2=time)
    active = stats[:,4]>0
    print(lab,int(sum(active)),stats[active].mean(0),time,pulse.digest(path),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]),*sys.argv[2:])
