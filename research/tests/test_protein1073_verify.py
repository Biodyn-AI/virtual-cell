import numpy as np
from scripts import protein1073_verify as audit
from scripts import protein1073_score as score


def test_independent_minima_and_resampling():
    n = [3,5,4,8,7,5]
    w,s = score.weights(n,100)
    z,t = audit.design(n,100)
    np.testing.assert_allclose(w,z,atol=1.e-15)
    np.testing.assert_array_equal(s,t)
    matrix = np.random.default_rng(16).normal(size=(sum(n),52))
    best = audit.minima(z,matrix,width=13)
    np.testing.assert_allclose(best,(w@matrix).min(1),atol=1.e-14)


def test_wrong_winner_is_detected():
    x = np.arange(36).reshape(6,6)
    with np.testing.assert_raises(AssertionError):
        audit.review_winners(np.eye(6),x,np.ones(6,int),x[:,0])
