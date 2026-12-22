import numpy as np
from repeat_turnover_fibroblast134 import measured_donors


def test_source_labs_have_equal_weight_after_clock_conversion():
    boston=np.array([[.25,.25],[.5,.5],[np.nan,np.nan]])
    colorado=np.array([[1.,1.,1.],[np.nan,np.nan,np.nan],[np.nan,np.nan,np.nan]])
    target,available=measured_donors(boston,colorado)
    np.testing.assert_allclose(target[:,0],[.5625,.5**1.5,np.nan],equal_nan=True)
    np.testing.assert_equal(available,[[True,True],[True,False],[False,False]])
