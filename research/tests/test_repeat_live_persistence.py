import numpy as np
import pytest
from scripts.repeat_live_persistence import joined, log_pool


def test_equal_odds_match_direct_geometric_formula_and_handle_extremes():
    a = np.array([.01,.5,.75,0.,1.])
    b = np.array([.02,.5,.02,1.,0.])
    p = log_pool(a,b)
    odds = np.sqrt((a[:3]/(1.-a[:3]))*(b[:3]/(1.-b[:3])))
    np.testing.assert_allclose(p[:3],odds/(1.+odds))
    np.testing.assert_allclose(p[3:],.5)
    np.testing.assert_allclose(log_pool(b,a),p)
    with pytest.raises(ValueError):
        log_pool(a,b*2)


def test_pilot_statistics_do_not_see_the_future_and_empty_blocks_are_zero():
    rng = np.random.default_rng(328)
    train = rng.normal(size=(8,10)).astype('f')
    test = rng.normal(size=(5,10)).astype('f')
    history = rng.normal(size=(13,24)).astype('f')
    original = joined(train,test,history)
    history[-1] += 1000
    a,b = joined(train,test,history)
    np.testing.assert_array_equal(a,original[0])
    np.testing.assert_array_equal(b[:-1],original[1][:-1])
    np.testing.assert_array_equal(a[:,:10],train)
    np.testing.assert_array_equal(b[:,:10],test)
    x,y = joined(train,test,history*0.)
    assert not np.any(x[:,10:]) and not np.any(y[:,10:])
    with pytest.raises(ValueError):
        joined(train,test,history[:10])
