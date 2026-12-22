"""951 post hoc. Verify partition boundaries, omissions and exact additivity."""
import numpy as np
from scripts import systems_growth_geometry_contrast as extra


def test_partition_and_decomposition():
    keys = extra.strata(np.array([1,1,3,3,5]),np.array([1,3,1,3,6]))
    np.testing.assert_array_equal(keys,[0,0,1,2,2])
    w = np.array([[.25,.25,.5,0,0],[0.,0.,.5,.3,.2]])
    diff = np.arange(10,dtype=float).reshape(5,2)
    scores = extra.decompose(w,diff,keys)
    np.testing.assert_allclose(scores.sum(1),w@diff)
    np.testing.assert_array_equal(scores[[0,1],[2,0]],0.)
    np.testing.assert_array_equal(scores[:,1],np.tile(diff[2]*.5,(2,1)))


def test_methods_with_names_containing_plus():
    labels=['old231.25:dose_equal+Pittsburgh','dose','b']
    estimates=np.array([[4.,7.,6.],[3.,5.,1.]])
    np.testing.assert_allclose(extra.forecast(labels,estimates,labels[0]),[4,3])
    np.testing.assert_allclose(extra.forecast(labels,estimates,'dose+b'),[6.5,3.])
