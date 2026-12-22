"""One fixed signed adjustment and five controlled variants."""
import numpy as np
from scripts import repeat_panel_shift_diagnostics as basis
from scripts.repeat_surface_fusion import project

METHODS=('matched_proxy387','matched_no_reference387','matched_no_state387','matched_no_visible387',
         'matched_unshrunk387','matched387')


def validate(p):
    if (p.shape[-2:]!=(7,64) or not np.isfinite(p).all() or p.min()<0 or p.max()>1 or
            np.any(p[...,1:]<p[...,:-1])):
        raise ValueError('Invalid CDF')


def equations(x,y,p):
    """16-cell blocked design and responses based only on measured references."""
    if p.shape!=(128,7,64): raise ValueError('Expected exactly 128 reference forecasts')
    g,_=basis.summarize(p,y,x,y,basis.prepare(x,y,True))
    return g


def solve(gram,exclude):
    """Diagonal ridge. Refit after removing the indicated terms."""
    labels=basis.roster()
    active=[j for j,(kind,_) in enumerate(labels) if kind not in ('bands',exclude)]
    g=gram[:,active,:][:,:,active]
    rhs=gram[:,active,-1]
    factor=np.array([1. if labels[j][0]=='visible' else .2 for j in active])
    ix=np.arange(len(active))
    g[:,ix,ix]+=factor*np.maximum(1e-6,g[:,ix,ix])
    w=np.zeros((7,len(labels)))
    w[:,active]=np.linalg.solve(g,rhs[:,:,None])[:,:,0]
    assert np.isfinite(w).all()
    np.testing.assert_allclose((g@w[:,active,None])[:,:,0],rhs,atol=2e-12,rtol=0.)
    return w


def learn(grams,n):
    if n<=0: raise ValueError('Reference count must be positive')
    proxy,matched=grams
    fraction=n/(n+4096.)
    raw=solve(matched,None)
    return np.stack([fraction*solve(proxy,None),
                     fraction*solve(matched,'reference'),
                     fraction*solve(matched,'state'),
                     fraction*solve(matched,'visible'),
                     raw,fraction*raw])


def query_state(p):
    z=np.column_stack(((1-p)@basis.WIDTHS,(p*(1-p))@basis.WIDTHS))
    return ((z-z.mean(0))/np.repeat([1.,.25],7)).clip(-4,4)


def correction(x,y,p,weights):
    """Apply the same regression design to all 768 simultaneously visible cells."""
    if p.shape!=(768,7,64) or weights.shape!=(len(METHODS),7,len(basis.roster())):
        raise ValueError('Unaligned forecasts or fitted coefficients')
    p=p.astype(float,copy=False)
    validate(p)
    # Compute visible moments in a deterministic order so that nearly tied
    # neighbor distances do not change under query permutation.
    order=np.lexsort(x[128:].T)
    undo=np.argsort(order)
    fixed=np.vstack((x[:128],x[128:][order]))
    context=tuple(z[undo] for z in basis.prepare(fixed,y,False))
    levels=query_state(p[order])[undo]
    result=np.empty((len(METHODS),*p.shape),dtype=float)
    for j in range(7):
        a,b,d=basis.features(x,y,p,j,context,levels)
        cut=a.shape[1]
        end=cut+b.shape[1]
        w=weights[:,j]
        delta=((w[:,:cut]@a.T)[:,:,None]*d[:,:,0]+(w[:,cut:end]@b.T)[:,:,None]*d[:,:,1])
        result[:,:,j]=delta+np.einsum('md,ctd->mct',w[:,end:],d[:,:,2:])
    if not np.isfinite(result).all(): raise ValueError('Nonfinite direction')
    return result


def forecast(x,y,p,weights):
    values=project(p+correction(x,y,p,weights))
    validate(values)
    return values
