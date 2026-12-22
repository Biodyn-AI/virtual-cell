import numpy as np
from scripts import division1040_calibration as c


def test_equal_probabilities_are_tied_and_monotonic():
    p = np.array([.5,.3,.2,.3,.1])
    y = np.array([1.,0.,1.,1.,0.])
    weights = np.array([1.,2.,1.,1.,1.])
    x,z = c.pava(p,y,weights)
    np.testing.assert_equal(x,[.1,.2,.3,.5])
    np.testing.assert_allclose(z,[0.,.5,.5,1.])


def test_opposing_rank_order_with_a_single_shared_scale():
    samples = [(np.array([.2,.8]),np.array(y),np.array([.5,.5]))
               for y in ([0.,1.],[1.,0.],[0.,0.])]
    report = c.monotone(samples,np.array([.5,.5,.5]))
    np.testing.assert_allclose(report['gains'],[50.,50.,50.],atol=1.e-6)
    assert abs(report['upper']-50.)<1.e-6
    np.testing.assert_allclose(report['local_gains'],[[100.,-100.,0.],[50.,50.,50.],[0.,0.,100.]])
