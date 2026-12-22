import numpy as np
from scripts.systems_growth_edges_contrast import diagnose


def test_sign_equal_or_opposite_to_error():
    x = np.array([3.,8.,5.])
    y = np.array([3.,7.,6.])
    w = np.array([.2,.3,.5])
    wrong = diagnose(x,x-y,y,w)
    assert np.isclose(wrong['right_derivative'],.8)
    assert wrong['oracle_gain']==0.
    improved = diagnose(x,2.*(y-x),y,w)
    assert np.isclose(improved['oracle_gain'],.8)
    assert np.isclose(improved['right_derivative'],-1.6)
    assert np.isclose(improved['gain'],0.)


def test_ties_and_zero_correction():
    x = np.ones(2)
    w = np.array([.9,.1])
    y = np.array([1.,2.])
    assert diagnose(x,x,y,w)['oracle_gain']==0.
    assert diagnose(x,np.zeros_like(x),y,w)['oracle_gain']==0.
    assert np.isclose(diagnose(x,x,y,w)['right_derivative'],.8)
