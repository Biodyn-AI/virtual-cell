"""An exhaustive discrete check of the confidence ordering bound."""
from itertools import combinations_with_replacement
import numpy as np
from scripts.systems_growth_calibration_ordering import limits


def test_increasing_weight_with_ties_reverse_signs_and_degenerate_interval():
    a = np.array([4.,5.,8.,1.,0.])
    b = np.array([3.,8.,5.,1.,1.])
    y = np.array([3.5,8.5,7.,-4.,.25])
    rank = np.array([0.,0.,.9,.5,.5])
    mass = np.array([[.4,.6,0,0,0],[0,0,.4,.3,.3]])
    q = np.array([0.,.1,.5,1.])
    z = np.column_stack([q,1-q])@mass
    cost = []
    for pattern in combinations_with_replacement([0.,.25,1./3,.5,1.],3):
        h = np.array(pattern)[[0,0,2,1,1]]
        cost.append(z@abs(a+(b-a)*h-y))
    bound,check = limits(a,b,y,rank,mass,q)
    np.testing.assert_allclose(bound,np.min(cost,axis=0),atol=1.e-10)
    assert check<1.e-10


def test_empty_movement():
    a = np.arange(5.)
    got,err = limits(a,a,np.ones(5),-a,np.ones((2,5))/5.,[.5])
    np.testing.assert_allclose(got,[1.4])
    assert err<1.e-10
