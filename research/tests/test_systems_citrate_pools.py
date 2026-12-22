import numpy as np
from scipy.optimize import minimize
from scipy.special import rel_entr

from scripts import systems_citrate_pools as model


def test_coupling_matches_explicit_product_mixture():
    rng = np.random.default_rng(451)
    a = rng.dirichlet(np.ones(5),size=4)
    b = rng.dirichlet(np.ones(3),size=4)
    pa = rng.dirichlet(np.ones(5),size=4)
    pb = rng.dirichlet(np.ones(3),size=4)
    q = a[:,:,None]*b[:,None]
    other = pa[:,:,None]*pb[:,None]
    actual = model.coupled(q,other,1)
    np.testing.assert_allclose(actual.sum(1),b,rtol=0.,atol=1.e-12)
    np.testing.assert_allclose(actual.sum(2),a,rtol=0.,atol=1.e-12)
    np.testing.assert_allclose(.5*(actual+model.coupled(q,other,-1)),q,rtol=0.,atol=1.e-12)
    np.testing.assert_allclose(model.coupled(q,q,1),q,rtol=0.,atol=1.e-12)
    assert np.min(actual)>=0 and np.abs(actual-q).max()>1.e-4


def test_dual_derivative_and_direct_primal_fit():
    rng = np.random.default_rng(23)
    q = rng.dirichlet(np.full(14,3.))
    g = rng.dirichlet(np.full(6,3.))
    a,b = model.measurement(q,g,'full')
    u = rng.normal(size=len(b))
    obj,grad,h,_ = model.dual(u,np.log(q),a,b)
    for j,d in enumerate(1.e-5*np.eye(len(b))):
        plus,minus = [model.dual(z,np.log(q),a,b) for z in (u+d,u-d)]
        np.testing.assert_allclose((plus[0]-minus[0])/2.e-5,grad[j],atol=1.e-8)
        np.testing.assert_allclose((plus[1]-minus[1])/2.e-5,h[j],atol=1.e-8)
    def loss(w):
        return rel_entr(w,q).sum()+.5*np.sum((a@w-b)**2)
    result = minimize(loss,q,jac=lambda w:np.log(w/q)+1+a.T@(a@w-b),method='SLSQP',
                      bounds=[(1.e-11,1.)]*len(q),constraints=[dict(type='eq',fun=lambda p:p.sum()-1.)],
                      options={'ftol':1.e-13,'maxiter':500})
    assert result.success and np.isfinite(obj)
    fit,gap = model.adjust(q,g,'full')
    assert gap<1.e-8 and loss(fit)<loss(q)
    np.testing.assert_allclose(fit,result.x,rtol=0.,atol=1.e-6)


def test_missing_product_and_zero_support():
    q = np.r_[0.,0.,np.ones(12)/12]
    for g,mode in [(np.eye(6)[0],'full'),(np.eye(6)[2],'no_product')]:
        fit,gap = model.adjust(q,g,mode)
        np.testing.assert_allclose(fit,q,rtol=0.,atol=1.e-12)
    fit,gap = model.adjust(q,np.eye(6)[2],'full')
    assert gap<1.e-8 and np.all(fit[:2]==0.) and np.isclose(fit.sum(),1.)
    assert np.allclose(model.SPECTRUM.sum(0),1.)
    assert np.allclose(model.SURVIVE[4].sum(0),1.)


def test_reference_mixture_excludes_unavailable_and_preserves_known_total():
    raw = np.zeros((2,31+4+5+4))
    raw[:,[0,4,10,16,20,25,31,35,40]] = 1.
    raw[:,9] = .8
    raw[0,31:35] = [0.,0.,1.,0.]
    x,g = model.profiles(raw,[4,5,4],True)
    assert np.allclose(x[:,0,0],.8)
    np.testing.assert_array_equal(g[:,0],np.ones(2))
    assert x[0,0,1]>0 and x[1,0,1]==0
    z = np.column_stack([raw,np.zeros_like(raw),np.tile(np.r_[.2,np.zeros(5)],(2,1))])
    contexts,stats = model.contexts(z,[4,5,4],raw.shape[1])
    p,change,paired = contexts['full']
    assert np.max(abs(p+change+paired-np.eye(6)[0]))<1.e-10
    assert stats['pool_gap']<1.e-8
