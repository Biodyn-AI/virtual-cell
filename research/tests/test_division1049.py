import numpy as np
from scipy.stats import multivariate_normal
from scipy.special import softmax
from scripts import division1049 as m


def test_observation_model_matches_literal_gaussian_conditioning():
    rng = np.random.default_rng(49)
    velocity = rng.normal(size=(5,4,2))
    error = rng.uniform(.1,.9,size=(5,5))
    d = np.diff(np.eye(5),axis=0)
    posterior = m.features(velocity,error,'joint').reshape(5,5,5)
    for i,(x,sd) in enumerate(zip(velocity,error,strict=True)):
        logs = []
        for j,v in enumerate(m.covariances(False)):
            c = v+d@np.diag(sd**2)@d.T
            law = multivariate_normal(np.zeros(4),c)
            logs.append(law.logpdf(x[:,0])+law.logpdf(x[:,1]))
            u = v@np.linalg.solve(c,x)
            expected = [1.,np.log1p(u[-1]@u[-1]),np.log1p((u*u).sum()/4),
                        np.log1p(np.sum((x[-1]-u[-1])**2)),
                        u[-1]@u[-2]/np.sqrt((1+u[-1]@u[-1])*(1+u[-2]@u[-2]))]
            np.testing.assert_allclose(posterior[i,j]/posterior[i,j,0],expected,atol=2.e-12)
        np.testing.assert_allclose(posterior[i,:,0],softmax(logs),atol=1.e-13)


def test_motion_features_ignore_rotation_and_reflection():
    rng = np.random.default_rng(3)
    v = rng.normal(size=(10,4,2))
    error = rng.uniform(.1,.9,size=(10,5))
    for mode in m.FITS:
        actual = m.features(v@np.array([[.6,.8],[.8,-.6]]),error,mode)
        expected = m.features(v,error,mode)
        np.testing.assert_allclose(actual,expected,rtol=0.,atol=2.e-13)
    zero = m.features(v,error,'exact').reshape(10,5,5)
    np.testing.assert_allclose(zero[:,:,3],0.,atol=1.e-14)
    np.testing.assert_allclose(zero[:,:,1].sum(1),np.log1p((v[:,-1]**2).sum(1)),atol=2.e-14)


def test_peer_motion_uses_only_same_image_and_excludes_self():
    x = np.arange(6*4*2).reshape(6,4,2).astype(float)
    field = np.array([4,4,4,4,4,5])
    clock = np.array([2,4,2,2,4,2])
    drift = m.drift(x,field,clock)
    np.testing.assert_allclose(drift[0],(x[2]+x[3])/6)
    np.testing.assert_allclose(drift[1],x[4]/5)
    np.testing.assert_allclose(drift[5],0.)
    x[0] += 2.
    np.testing.assert_allclose(m.drift(x,field,clock)[0],drift[0])


def test_position_error_respects_endpoints_and_chronology():
    seq = np.zeros((1,5,4))
    seq[0,:2,0] = [.6,.15]
    seq[0,:3,2] = [0.,1.,3.]
    v,e = m.steps(seq)
    np.testing.assert_allclose(v[0,:,0],[-0.,-3.,2.,1.])
    np.testing.assert_allclose(e[0],[.1,.1,.25,.7,1.0],atol=1.e-13)
