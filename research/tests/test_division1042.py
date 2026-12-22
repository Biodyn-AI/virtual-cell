import numpy as np
from scripts import division1042 as m


def test_pairs_never_treat_missing_link_or_interruption_as_a_control():
    y = np.array([0,2,1,1,0,0,0,1])
    link = np.array([2,-1,-1,-1,3,-1,7,-1])
    j,i = m.pairs(y,link)
    np.testing.assert_equal(j,[0,4,6])
    np.testing.assert_equal(i,[2,3,7])


def test_pair_design_is_invariant_to_a_constant_added_to_both_rows():
    x = np.arange(24.).reshape(3,4,2)
    raw = m.features(x)
    a,b = np.tanh(x[1,2]/2)
    np.testing.assert_allclose(raw[1,10:15],[a,b,a*a,a*b,b*b])
    z = m.design(raw,raw.mean(0),1,'joint')
    np.testing.assert_allclose(z[:,:20].mean(0),0.,atol=1.e-14)
    np.testing.assert_allclose(z[:,40:60],z[:,:20]/2)
    np.testing.assert_allclose(m.design(raw,raw.mean(0),1,'older')[:,:5],0.)
    np.testing.assert_allclose(m.design(raw,raw.mean(0),1,'linear')[:,2:5],0.)
    np.testing.assert_allclose(np.diff(z,axis=0),np.diff(m.design(raw,np.zeros(20),1,'joint'),axis=0),atol=1e-14)
