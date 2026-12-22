import numpy as np
from vhcell import systems_amplitudes as a
from vhcell.systems_triangulation import Source


def test_transition_endpoints_and_prior_fit():
    p = a.transitions()
    np.testing.assert_allclose(p.sum(1),1.)
    np.testing.assert_array_equal(p[0],[1,0,0,0,0,0])
    np.testing.assert_allclose(p[-1],[0.,0.,0.,0.,.15,.85])
    np.testing.assert_allclose(a.prior(np.ones((8,6))),np.ones(6)/6)
    one = np.tile([0.,1.,0.],(6,1))
    np.testing.assert_allclose(a.prior(one),[1./9,7./9,1./9])


def test_obs_likelihood_matches_scalar_and_missing():
    y = np.array([[.2,np.nan,.3],[np.nan]*3,[.3,.7,.84]])
    g = np.array([.5,.7,1.])
    cov = np.tile(.005+np.eye(3)*.008,(3,1,1))
    curves = np.random.default_rng(42).normal(size=(3,3,10))
    src = Source(np.array([15,20,40]),y,cov,g)
    for gaussian in (False,True):
        ll = a.likelihood([src],curves,np.arange(3),gaussian)
        assert ll.shape==(3,3,6)
        np.testing.assert_array_equal(ll[1],1.)
        direct = np.stack([a.pulse.evidence(src,curves[:,:,[0,1,3]]*scale,gaussian) for scale in a.A],axis=-1)
        np.testing.assert_allclose(ll,np.exp(direct-direct.max(axis=(1,2),keepdims=True)),atol=2e-14)


def test_pooled_likelihood_marginalization_recurrence_and_symmetry():
    rng = np.random.default_rng(99)
    x,y = rng.uniform(.1,1.,(2,7,5,6))
    identity = np.eye(6)
    noise = a.posterior([x,y],identity,[0.])
    np.testing.assert_allclose(noise[:,0,0],1.)
    np.testing.assert_array_equal(noise[:,1:],0.)
    matched = a.posterior([x,y],identity,[1.],uniform=True)
    ref = x*y
    np.testing.assert_allclose(matched,ref/ref.sum((1,2),keepdims=True))
    forward = a.posterior([x,y],a.transitions(),[0.,.6,1.])
    reverse = a.posterior([y,x],a.transitions(),[0.,.6,1.])
    np.testing.assert_allclose(forward,reverse)
    np.testing.assert_allclose(forward.sum((1,2)),1.)
    np.testing.assert_allclose(a.private(x),x.mean(1)@a.prior(x.mean(1)))


def test_library_shape_and_error_kernel():
    history = np.array([[0,0.,0.],[8,1.,2.],[30,1.,1.],[90,.2,.3],[300,.1,.2]])
    shapes = a.library(history,np.array([[16.,240.],[32.,360.]]),'response')
    np.testing.assert_allclose(np.mean(shapes**2,axis=-1),1.)
    assert shapes.shape==(2,64,10)
    p = np.zeros((2,64,6))
    p[:,0,0] = 1.
    z = a.forecast_curves(shapes,np.arange(2),np.array([15,30,120]),p,.15)
    np.testing.assert_allclose(z,0.,atol=1.e-7)
    p[:,:,:] = 0.
    p[:,1,2] = 1.
    z = a.forecast_curves(shapes,np.arange(2),np.array([15,30,120]),p,.3)
    np.testing.assert_allclose(z,shapes[:,1,[0,2,6]]*.12,atol=1.e-7)


def test_end_to_end_and_fixed_scaling():
    n = 20
    history = np.array([[0,0.,0.],[8,1.,2.],[30,1.,1.],[90,.2,.3],[300,.1,.2]])
    genes = np.arange(n).astype(str)
    rng = np.random.default_rng(20)
    training = {key:(genes,np.array([20,60,120]),rng.normal(size=(n,3))*.22)
                for key in ('GSE33538','GSE53405','E-MTAB-9881')}
    gains = {key:np.ones(n) for key in training}
    curves = a.forecast(training,gains,rng.normal(size=n),np.array([15,30,120]),history,
                        np.full(n,16.),np.full(n,240.),None)
    assert len(curves)==16
    assert all(v.shape==(n,3) and np.isfinite(v).all() for v in curves.values())
    np.testing.assert_array_equal(curves['amp_recurrent'],curves['amp_common'])
    np.testing.assert_array_equal(curves['amp_recurrent']*.75,curves['amp_scaled_three_quarters'])
