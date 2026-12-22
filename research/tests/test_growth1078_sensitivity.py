import numpy as np
from scripts import growth1078_sensitivity as analysis


def test_true_zero_uses_full_initial_slope():
    u = np.array([4.,-5.])
    history = np.array([[0,0,6,9],[0,0,-6,-2]],float)
    assert np.allclose(analysis.exact(u,history),[4+1+3.75,-5-.5+2.25])


def test_axis_symmetric_development_only_limits():
    x = np.arange(600,dtype=float).reshape(100,6)
    bounds = analysis.limits([x[:10],x[10:]])
    np.testing.assert_array_equal(bounds,analysis.limits([x[:,[3,4,5,0,1,2]]]))
    np.testing.assert_allclose(bounds[:,:3],bounds[:,3:])
    np.testing.assert_allclose(bounds[:,0],np.percentile(x[:,::3],[.5,99.5]))


def test_fixed_margins_and_correction_sign():
    z = np.arange(11,dtype=float)[None,:]
    np.testing.assert_array_equal(analysis.gain(z),[[1,1,2,1,2,-3,-3,-3,-6,-6,-6]])
