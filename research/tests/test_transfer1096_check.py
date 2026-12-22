import numpy as np
from scripts.transfer1096_check import point_losses, retrieval, gains


def test_ignore_missing_outputs_and_split_rank_ties():
    y = np.array([[0.,2.,np.nan],[0.,3.,np.nan]])
    p = np.array([[1.,2.,100.],[0.,3.,-100.]])
    np.testing.assert_allclose(point_losses(y,p),[.5,0.])
    assert retrieval(y,p)==.5


def test_removing_one_group_keeps_file_balancing():
    x = gains([np.array([1.,3.]),np.full(3,2.)],[np.array([2.,2.]),np.full(3,2.)])
    assert x['pct']==0.
    np.testing.assert_allclose(x['omission_range'],[-25.,25.])
