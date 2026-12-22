import numpy as np
import pytest
from scripts import repeat_nci_replicates as r


def test_equal_date_weight_and_exclusion():
    hist=np.array([[20.,30.,40.],[10.,20.,30.],[0.,10.,20.],[30.,40.,50.],[999.]*3])
    dates=np.array(['a','a','a','b','c'])
    out=r.summary(hist,dates,'c',np.array([25.,40.,40.]))
    np.testing.assert_array_equal(out,[5.,10.,0.,20.,2.,10.])
    np.testing.assert_array_equal(r.summary(hist[-1:],dates[-1:],'c',np.ones(3)),np.zeros(6))


def test_spike_and_support():
    current=np.array([[110.,110.]])
    z=np.array([[[0.,20.,0.,0.,3.,0.],[20.,20.,20.,0.,3.,0.]]])
    # For 3 dates and zero MAD, half of the isolated spike is removed,
    # against one quarter for the shared shift.
    np.testing.assert_allclose(r.clean(current,z,'replicate')[0],[[100.,105.]])
    np.testing.assert_allclose(r.clean(current,z,'replicate_middle')[0],[[100.,100.]])
    z[:,:,5]=12.
    np.testing.assert_allclose(r.clean(current,z,'replicate')[0],[[105.,107.5]])
    np.testing.assert_allclose(r.clean(current,z,'replicate_plain')[0],[[100.,105.]])
    z[:]=0.
    for arm in r.ARMS:
        np.testing.assert_array_equal(r.features(current,z,arm),0.)


def test_symmetry():
    g=np.random.default_rng(42)
    middle=np.array([[120.,99.],[-5.,0.],[111.,111.]])
    z=g.normal(size=(3,2,6))
    z[:,:,4:]=2.
    for arm in r.ARMS:
        direct=r.features(middle,z,arm)
        np.testing.assert_allclose(direct,r.features(middle[:,::-1],z[:,::-1],arm))
        if arm=='replicate_middle':
            copy=z.copy()
            copy[:,:,[0,2,3]]=999.
            np.testing.assert_array_equal(direct,r.features(middle,copy,arm))
    z[0,0,0]=np.inf
    with pytest.raises(ValueError):
        r.features(middle,z,'replicate')
