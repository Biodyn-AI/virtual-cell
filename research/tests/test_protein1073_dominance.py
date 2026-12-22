import numpy as np
from scripts.protein1073_dominance import comparisons


def test_strict_site_dominance_is_distinct_from_pooled_rank_and_ties():
    x = np.array([[2.,1.,.05,3.,2.],[2.,1.,3.,3.,1.]])
    better,worse = comparisons(x,0)
    np.testing.assert_array_equal(better,[1])
    np.testing.assert_array_equal(worse,[3])
