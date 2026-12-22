"""Synthetic tests for a calibrated image probability and bounded conditional allocation."""
import numpy as np
import pytest
from scripts.repeat_live_hurdle import (components,mixture,activity_fit,fit,predict,coherent,
                                         METHODS,ALLOCATIONS,IMAGE_CONTROLS)


def example():
    field=np.tile(np.repeat([4,7,9],4),12)
    hours=np.repeat(np.arange(24,48,2),12)
    z=np.random.default_rng(42).uniform(.01,.65,(len(field),10))
    z[:,:2]=[.2,.1]
    y=np.zeros(72,bool)
    y[[0,1,13,24,36,49,60,8,56]]=1
    return z,field,hours,y


def test_nonempty_conditional_formula_and_zero_fallback():
    p=np.array([[.4,.1,1.,0.],[.2,0.,.3,0.]])
    a,v=components(p)
    np.testing.assert_allclose(a,[.52,.1,1.,0.])
    np.testing.assert_allclose(v,[[.4/.52,1.,1.,.5],[.2/.52,0.,.3,.5]])
    assert np.all(v.sum(0)>=1-1.e-14)
    a,v=components(np.array([[1.e-20],[1.e-20]]))
    np.testing.assert_allclose(a,[2.e-20],rtol=1.e-14,atol=0.)
    np.testing.assert_allclose(v,.5)


def test_coherence_rejects_bad_marginals():
    coherent(np.array([[.25,.25],[.5,.1]]),np.array([.6,.25]))
    for g in ([.4,.25],[.8,.25],[.6,.5],[.6,np.nan]):
        with pytest.raises(ValueError):coherent(np.array([[.25,.25],[.5,.1]]),np.array(g))


def test_penalized_activity_intercept_even_for_pure_strata():
    from scipy.special import expit
    x=np.array([[1.,1.,0.]]*6+[[1.,0.,1.]]*6)
    y=np.r_[np.ones(6),np.zeros(6)]
    b=activity_fit(x,np.zeros(12),y,np.ones(12),2.)
    np.testing.assert_allclose(b[1],-b[2],atol=1.e-10)
    assert 0.<b[1]<2. and abs(b[0])<1.e-10
    np.testing.assert_allclose(6*(1-expit(b[1])),2*b[1],atol=1.e-9)


def test_conditional_mixture_against_naive_grid_and_boundary():
    x=np.array([[1.,0.],[.2,.8],[.8,.1]])
    y=np.array([0.,1.,1.])
    w=np.array([.25,.25,.5])
    solution=mixture(x,y,w,.125)
    grid=np.linspace(0,1,10001)
    errors=(w[:,None]*(x@np.vstack([grid,1-grid])-y[:,None])**2).sum(0)+.25*(grid-1)**2
    assert abs(solution[0]-grid[np.argmin(errors)])<1.e-4
    np.testing.assert_allclose(mixture(x,y,0*w,.125),[1.,0.])
    np.testing.assert_allclose(mixture(np.eye(2),np.array([1.,0.]),np.ones(2),.125),[1.,0.])


@pytest.mark.parametrize('status',['mixed','empty','full'])
def test_finite_empty_and_active_records(status):
    z,f,h,y=example()
    if status!='mixed':y.fill(status=='full')
    m=fit(z[:72],f[:72],h[:72],y)
    q,g,v=predict(z[72:],f[72:],h[72:],m)
    assert q.shape==g.shape==(72,len(METHODS)) and v.shape==(72,len(ALLOCATIONS))
    assert len(METHODS)==17 and len(ALLOCATIONS)==7 and len(IMAGE_CONTROLS)==11
    np.testing.assert_allclose(q[:,-1],g[:,-1]*v[:,-1],rtol=0.,atol=1.e-13)
    for i in range(0,len(q),4):
        assert np.all(g[i:i+4]==g[i]) and 0.<g[i,-1]<1.
        coherent(q[i:i+4],g[i])
        assert (v[i:i+4].sum(0)>=1.-1.e-12).all()
    if status=='empty':np.testing.assert_allclose(v[:,0],v[:,-1])


def test_issue_history_is_fixed_and_permutation_equivariant():
    z,f,h,y=example()
    m=fit(z[:72],f[:72],h[:72],y)
    full=predict(z[72:],f[72:],h[72:],m)
    for t in range(36,48,2):
        part=h==t
        for expected,actual in zip(full,predict(z[part],f[part],h[part],m)):
            np.testing.assert_array_equal(expected[h[72:]==t],actual)
    order=np.random.default_rng(45).permutation(72)
    ix=order+72
    for actual,expected in zip(predict(z[ix],f[ix],h[ix],m),full):
        np.testing.assert_allclose(actual,expected[order],atol=1.e-12,rtol=0.)
    with pytest.raises(ValueError):fit(z[:72],f[:72],h[:72]+2,y)
    with pytest.raises(ValueError):predict(z[72:],f[72:]+1,h[72:],m)
    with pytest.raises(ValueError):predict(z[72:],f[72:],h[72:]+2,m)
