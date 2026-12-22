"""Only an exactly identical issued alternative can have a guaranteed zero gain."""
import numpy as np
import pytest
from scripts.growth1046_ties import exact_gain


def test_identical_forecast_only_with_authenticated_winner():
    errors = np.array([3.e-15,-1.e-16,2.e-15])
    winners = np.array([1,1,2])
    actual = np.array([4.,9.,10.])
    g,details = exact_gain(errors,winners,1,actual,actual.copy())
    np.testing.assert_array_equal(g,[0.,0.,2.e-15])
    assert details['equal']==2 and details['positive_roundoff']==1
    with pytest.raises(AssertionError):
        exact_gain(errors,winners,1,actual,actual+.001)
    with pytest.raises(AssertionError):
        exact_gain(errors+.001,winners,1,actual,actual)
