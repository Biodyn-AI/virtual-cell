"""Source-only, linearized catalytic response inference with masked observations."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg

TIME = np.array([0.,1.,2.,3.,4.,5.,7.,8.,9.,10.,12.,15.])
SAMPLE = np.array([0.,2.,4.,8.,10.,12.])
SOURCE = np.array([1.,2.,3.,5.,7.,9.,12.,15.])


def kernel(minutes,tau):
    t = np.asarray(minutes)
    if (t.ndim!=1 or len(t)<2 or t[0]!=0 or not np.isfinite(t).all()
        or not np.isfinite(tau) or tau<=0 or np.min(np.diff(t))<=0):
        raise ValueError('Invalid times or decay constant')
    midpoint = (t[:-1]+t[1:])/2.
    prior = np.exp(-abs(midpoint[:,None]-midpoint)/4.)
    # Each row maps all previous interval inputs to the state at a knot.
    transfer = np.zeros((len(t),len(midpoint)))
    for i,dt in enumerate(np.diff(t)):
        transfer[i+1] = np.exp(-dt/tau)*transfer[i]
        transfer[i+1,i] = -np.expm1(-dt/tau)
    return transfer@prior@transfer.T


def layers(writers,erasers,genes,residue):
    n = len(genes)
    def group(axis):
        _,ids = np.unique(axis,return_inverse=True)
        return sparse.csr_matrix((np.full(n,.25),(np.arange(n),ids)))
    return dict(common=sparse.csr_matrix(np.full((n,1),.30)),residue=group(residue),
        enzyme=.5*(writers-erasers),substrate=group(genes),site=.45*sparse.eye(n,format='csr'))


def condition(residual,k,features,sigma,rtol=1.e-10):
    """Solve only at observed positions. No dense site-by-site matrix is materialized."""
    used = np.isfinite(residual)
    if (not used.any() or np.isinf(residual).any() or sigma<=0 or not np.isfinite(sigma)
            or k.shape!=(len(residual),len(residual))):
        raise ValueError('No valid training design')
    h = sparse.hstack(list(features.values()),format='csr')
    g = h.T.tocsr()
    y = residual[used]
    def expand(v):
        a = np.zeros(residual.shape)
        a[used] = v
        return k@a
    def product(v):
        return (h@(g@expand(v).T)).T[used]+sigma**2*v
    op = LinearOperator((len(y),len(y)),matvec=product,dtype=float)
    calls = 0
    def count(_):
        nonlocal calls
        calls += 1
    dual,status = cg(op,y,rtol=rtol,atol=0.,maxiter=5000,callback=count)
    gap = float(np.linalg.norm(product(dual)-y)/max(1.e-30,np.linalg.norm(y)))
    if status or not np.isfinite(gap) or gap>1.e-7:
        raise ArithmeticError('Unresolved Gaussian update '+str((status,gap)))
    state = expand(dual)
    effects = {label:(f@(f.T@state.T)).T for label,f in features.items()}
    enzyme = (features['enzyme'].T@state.T).T if 'enzyme' in features else None
    estimate = (h@(g@state.T)).T
    np.testing.assert_allclose(sum(effects.values()),estimate,atol=1.e-10,rtol=1.e-10)
    return estimate,effects,enzyme,dict(iterations=calls,residual=gap)


def simple(y,t,genes,residue,base):
    def curve(z):
        good = np.isfinite(z)&(t>0)
        return np.interp(t,np.r_[0.,t[good]],np.r_[0.,z[good]])
    post = np.flatnonzero(np.isfinite(y).any(1))
    mean,median = np.full(len(t),np.nan),np.full(len(t),np.nan)
    mean[post],median[post] = np.nanmean(y[post],1),np.nanmedian(y[post],1)
    def grouped(labels,reduce,fallback):
        out = np.empty_like(y)
        for group in np.unique(labels):
            ids = labels==group
            z = fallback.copy()
            rows = np.flatnonzero(np.isfinite(y[:,ids]).any(1))
            if len(rows):
                z[rows] = reduce(y[rows][:,ids],axis=1)
            out[:,ids] = curve(z)[:,None]
        return out
    by_residue = grouped(residue,np.nanmedian,median)
    direct = np.stack([curve(row) for row in y.T],1)
    valid = np.isfinite(y).any(0)
    return dict(global_median=np.broadcast_to(curve(median)[:,None],y.shape),
                global_mean=np.broadcast_to(curve(mean)[:,None],y.shape),
                substrate_mean=grouped(genes,np.nanmean,mean),residue_median=by_residue,
                direct_zero=direct,direct_residue=np.where(valid,direct,by_residue),
                direct_native=np.where(valid,direct,base),mixed_native=base)


def permutation(residue,seed):
    rng = np.random.default_rng(seed)
    ids = np.arange(len(residue))
    for label in np.unique(residue):
        keep = residue==label
        ids[keep] = rng.permutation(ids[keep])
    return ids


def forecasts(values,genes,residue,writers,erasers,primary,alternative,wait=lambda:None):
    if (primary.shape!=alternative.shape or primary.shape!=(len(TIME),len(genes))
        or values.shape!=(len(SOURCE),len(genes)) or len(residue)!=len(genes)
        or np.isinf(values).any() or not np.isfinite([primary,alternative]).all()
        or primary[0].any() or alternative[0].any()):
        raise ValueError('Mismatched sensor or prior panel')
    y = np.full(primary.shape,np.nan)
    y[np.searchsorted(TIME,SOURCE)] = values
    base = (primary+alternative)/2.
    loadings = layers(writers,erasers,genes,residue)
    runs = {}
    def fit(label,features=loadings,driver=base,tau=2.,sigma=.3,training=y,tol=1.e-10):
        wait()
        err = np.clip(training-driver,-3.,3.)
        z,contributions,enzyme,info = condition(err,kernel(TIME,tau),features,sigma,tol)
        runs[label] = info
        return driver+z,contributions,enzyme
    main,parts,enzyme = fit('catalyst')
    check = fit('precision',tol=1.e-12)[0]
    gap = float(np.max(np.abs(main-check)))
    if not np.isfinite(gap) or gap>1.e-5:
        raise ArithmeticError('Precision discrepancy')
    runs['precision']['difference'] = gap
    bank = {'catalyst':main}
    for name in loadings:
        label = 'without_'+name
        bank[label] = fit(label,{k:v for k,v in loadings.items() if k!=name})[0]
    bank['local_only'] = fit('local_only',{k:v for k,v in loadings.items()
                                        if k not in ('common','residue')})[0]
    rotated = loadings['enzyme'][permutation(residue,674)]
    for label,x in [('shuffled_enzymes',rotated),('writers_only',.5*writers),
                    ('wrong_eraser',.5*(writers+erasers))]:
        bank[label] = fit(label,dict(loadings,enzyme=x))[0]
    for label,driver in [('no_native',base*0.),('original_medium',primary),('zero_medium',alternative)]:
        bank[label] = fit(label,driver=driver)[0]
    for label,tau,sigma in [('fast_sites',.25,.3),('slow_sites',8.,.3),
                            ('more_error',2.,.6),('less_error',2.,.15)]:
        bank[label] = fit(label,tau=tau,sigma=sigma)[0]
    bank['shuffled_prior'] = fit('shuffled_prior',training=y[:,permutation(residue,1674)])[0]
    bank.update(simple(y,TIME,genes,residue,base))
    return bank,parts,enzyme,runs
