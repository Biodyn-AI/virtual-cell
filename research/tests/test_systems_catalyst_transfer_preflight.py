"""Private 679 preflight uses forecasts and source support only."""
import numpy as np
import pytest
from scripts import systems_catalyst_transfer_preflight as check


def test_minute_ten_is_a_distinct_clock():
    matrix=np.arange(72.).reshape(3,6,4)
    t=np.array([0,2,4,8,10,12])
    assert np.array_equal(check.at_ten(t,matrix),matrix[:,4])
    with pytest.raises(ValueError):
        check.at_ten(t[::-1],matrix)
    with pytest.raises(ValueError):
        check.at_ten(t,np.delete(matrix,3,axis=1))
    matrix[0,3,1]=np.nan
    with pytest.raises(ValueError):
        check.at_ten(t,matrix)


def test_diagnostics_do_not_collapse_ties():
    x=np.array([[1.,-1.,0.],[1.,-1.,0.],[0.,0.,0.]])
    report=check.duplicates(x,["a","b","z"])
    assert report==[["a","b"]]
    np.testing.assert_array_equal(x[0],x[1])
