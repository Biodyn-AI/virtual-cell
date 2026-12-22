import numpy as np
from repeat_p53_nutlin_rebound import mature, convex


def test_overlapping_target_stays_unavailable_until_observed():
    assert mature(13)==[] and mature(15)==[11] and mature(16)==[11,13] and mature(19)==[11,13,15,16]


def test_balanced_maximum_weights_can_recover_exact_forecast():
    a=np.array([[1.,-1.,2.],[-1.,1.,1.],[2.,-2.,1.]])
    weights=convex([a], [np.ones(len(a))/len(a)], np.array([1.]), False)
    assert np.isclose(weights.sum(),1.) and np.max(weights)<=.500001
    np.testing.assert_allclose(a@weights,0.,atol=1e-8)
