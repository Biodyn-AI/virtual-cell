import numpy as np
from repeat_p21_probability109_support import neighbor,profile


def test_source_excludes_only_its_own_row_and_matches_naive_absolute_distance():
    x=np.arange(100,dtype=float).reshape(20,5);q=x[[1,3,14]]
    original=np.abs(x[:,None]-x).mean(2);np.fill_diagonal(original,np.inf)
    np.testing.assert_equal(neighbor(x,x,True,3),np.sort(original,axis=1)[:,2])
    np.testing.assert_equal(neighbor(q,x,False,3),np.sort(np.abs(q[:,None]-x).mean(2),axis=1)[:,2])


def test_support_is_invariant_to_an_acquisition_gain_and_background():
    rng=np.random.default_rng(109);x=rng.normal(size=(64,16))
    np.testing.assert_allclose(profile(7*x+12),profile(x),atol=2e-14)
