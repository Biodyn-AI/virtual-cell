"""956. Model-implied variance ordering and effect on calibrated forecasts."""
import numpy as np
import pytest
from scripts import systems_growth_covariance_contrast as extra


def test_nested_order_and_sparse():
    f = np.zeros((5,4,16))
    f[2,:,5],f[1,:,5],f[4,:,5] = [4,4,4,0],[2,2,2,0],[1,1,1,0]
    f[-1,:,4] = [1.,4.,8.,0.]
    moved = np.array([.5,2.,4.,.25])
    counts = np.array([10,4,3,2])
    report = extra.changes(f,counts,moved)
    assert report['variance_gain']==75 and report['center_gain']==75
    assert report['raw']==4 and report['final']==2 and report['fallback']==.25
    assert extra.changes(f[:,3:],counts[3:],moved[3:])['final'] is None
    f[4,0,5] = 2.01
    with pytest.raises(AssertionError):
        extra.changes(f,counts,moved)
