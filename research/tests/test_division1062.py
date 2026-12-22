import numpy as np
from scripts import division1062 as m


def test_native_increments_keep_intermediate_motion_and_clock_direction():
    path = np.zeros((2,9,4))
    path[:,:,2:] = 1.
    path[:,1,0] = 1.
    path[:,1,2] = np.exp(.1)
    x = m.increments(path,np.ones(2))
    assert x.shape==(2,8,4)
    np.testing.assert_allclose(x[:,0],-x[:,1])
    np.testing.assert_allclose(x[:,0,0],-np.arcsinh(1.))
    np.testing.assert_allclose(x[:,0,2],-np.arcsinh(5.))
    np.testing.assert_equal(m.increments(path[:,::2],np.ones(2)),0.)


def test_frequency_marginalization_and_identity():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(20,4,4))
    labels = np.zeros(len(x),int)
    stats = m.moments(x,labels)
    for mode in ('joint','pooled','gaussian','shape','motion'):
        np.testing.assert_allclose(m.evidence(x,stats,mode),0.,atol=2.e-12)
    labels[:5] = [1,2,3,4,1]
    z = m.evidence(x,m.moments(x,labels),'joint')
    assert (z[:,-1]>=z[:,:4].min(1)-1.e-12).all()
    assert (z[:,-1]<=z[:,:4].max(1)+1.e-12).all()


def test_motion_scores_do_not_depend_on_orientation():
    rng = np.random.default_rng(4321)
    x = rng.normal(size=(101,8,4))
    labels = rng.integers(5,size=len(x))
    old = m.evidence(x,m.moments(x,labels),'joint')
    x[:,:,2:] = x[:,:,2:]@np.array([[.6,.8],[.8,-.6]])
    np.testing.assert_allclose(old,m.evidence(x,m.moments(x,labels),'joint'),atol=1.e-12)


def test_crossfit_labels_cannot_affect_the_same_recording():
    rng = np.random.default_rng(25)
    x = rng.normal(size=(48,4,4))
    y = rng.integers(5,size=48)
    field = np.arange(48)%6
    stats = m.fold_stats(x,y,field)
    changed = y.copy()
    changed[field==1] = 0
    other = m.fold_stats(x,changed,field)
    np.testing.assert_equal(stats[1],other[1])
    assert np.max(abs(stats[6]-other[6]))>0
