import numpy as np
from scripts import systems_division_residuals_frontier as m


def test_paired_lexical_order_is_irrelevant_to_earlier_contest():
    old,new = m.split(['c','a','late','fresh','c+a','c+late','c+fresh','a+late','a+fresh','late+fresh'],2)
    np.testing.assert_equal(old,[0,1,2,4])
    np.testing.assert_equal(new,[3,5,6,7,8,9,10])


def test_weighted_percentile_equals_direct_expansion():
    v = np.array([[.4,.8],[.9,.2],[.4,.5]])
    mass = np.array([4,1,8])
    actual = m.bounds(v,mass)
    np.testing.assert_allclose(actual,np.quantile(np.repeat(v,mass,axis=0),m.LEVELS,axis=0).T)
