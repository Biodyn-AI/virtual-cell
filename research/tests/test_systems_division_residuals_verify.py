import numpy as np
from scripts import systems_division_residuals_verify as check


def test_repeated_recordings_do_not_change_weighting():
    # Two equal-sized groups. The ridge adds one pseudo-observation at target zero.
    x = np.array([[1.],[1.],[1.],[1.]])
    y = np.array([3.,3.,1.,1.])
    np.testing.assert_allclose(check.solve(x,y,np.array([1,1,2,2])),[1.6])
    np.testing.assert_allclose(check.solve(x,np.array([3.,1.,1.,1.]),np.array([1,2,2,2])),[1.6])
