"""Study 984. Conditional contributions must keep the original pair weights."""
import numpy as np
from scripts.systems_growth_neighbors_availability import split


def test_partition_preserves_total_without_normalizing_rare_group():
    w = np.array([[.25,.25,.5],[.5,.5,0.],[0.,0.,1.]])
    change = np.array([3.,1.,-5.])
    selected = np.array([0,2,2])
    gain = w@split(change,selected)
    np.testing.assert_array_equal(gain.sum(1),w@change)
    np.testing.assert_array_equal(gain[:,0],[.75,1.5,0.])
    np.testing.assert_array_equal(gain[:,1],[-2.25,.5,-5.])
