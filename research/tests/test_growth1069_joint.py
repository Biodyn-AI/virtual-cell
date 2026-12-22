import numpy as np
from scripts.growth1069_joint import combine


def test_equal_sites_and_pairs_despite_unbalanced_wells():
    x = np.arange(4*17).reshape(4,17)
    y = -np.ones((2,17))
    grouped,w = combine([(x,np.array([1,1,1,2])),(y,np.array([1,1]))])
    np.testing.assert_array_equal(np.column_stack(grouped),np.vstack([x,y]))
    np.testing.assert_allclose(w,[[1/12,1/12,1/12,.25,.25,.25]])
