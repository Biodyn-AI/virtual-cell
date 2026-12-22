import numpy as np
from scripts import division1068 as m


def test_controls_share_the_image_and_ties_are_stable():
    x = np.array([[0.],[8.],[1.],[2.],[1.],[2.],[5.],[0.]])
    fields = np.array([3,3,3,3,3,1,1,4])
    hours = np.array([2,4,2,2,2,4,4,2])
    labels = np.array([1,0,0,0,0,1,0,1])
    ids = m.choose(x,fields,hours,labels)
    np.testing.assert_equal(ids,[[5,6,6],[0,2,3]])


def test_midpoints_and_profile_invariance():
    n = 96
    z = np.arange(n)[:,None].astype(float)
    ids = m.choose(z,np.repeat(np.arange(n//2),2),np.ones(n),np.arange(n)%2==0)
    np.testing.assert_equal(ids[:,0],np.arange(2,n,4))
    rng = np.random.default_rng(42)
    a = rng.uniform(.1,2,(12,9,4))
    scale = np.full(12,1.)
    shifted = a*[3.,3.,9.,1.]+[7.,3.,0.,0.]
    x = m.describe(a,scale)
    assert x.shape==(12,34)
    np.testing.assert_allclose(x,m.describe(shifted,scale*3),atol=2.e-12)


def test_similarity_is_signed_and_pair_order_matters():
    x = np.array([[0.],[1.],[.5]])
    prototypes = np.array([[[0.],[1.],[.5]]])
    z = m.contrast(x,prototypes,'joint')
    assert z[0,0]>0 and z[1,0]<0 and z[2,0]==0
    np.testing.assert_allclose(z,-m.contrast(x,prototypes[:,[1,0,2]],'joint'))
