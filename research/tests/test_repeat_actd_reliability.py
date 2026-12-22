import numpy as np
import pytest
from repeat_actd_reliability import culture_variance, transport_slope


def test_noise_free_forecast_and_shared_error_have_distinct_limits():
    assert transport_slope(1.5, 4., 0., 0.) == 1.5
    assert transport_slope(1.5, 4., 4., 0.) == 0.
    assert transport_slope(1.5, 4., 4., 2.) == .5
    assert transport_slope(1.5, 4., 2., 1.) == 1.
    assert transport_slope(1.5, 0., 0., 0.) == 0.


def test_lane_offsets_do_not_create_culture_variance():
    expression = np.arange(6.)[:,None] + np.array([-.75,0.,.75])
    training = np.array([True,True,True,True,False,False])
    np.testing.assert_allclose(culture_variance(expression,training),np.zeros(6),atol=1e-12)
    expression[-1,0] += 3.
    np.testing.assert_allclose(culture_variance(expression,training),[0,0,0,0,0,3])


def test_single_culture_does_not_identify_its_variance():
    with pytest.raises(ValueError):
        culture_variance(np.ones((6,1)),np.ones(6,bool))
