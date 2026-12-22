import numpy as np
import pytest

from repeat_drug_control_growth import growth_percent, historical_projections


@pytest.mark.parametrize("rate", [-.5, 0, .45, 1, 1.15])
def test_growth_rate_transfers_on_a_synthetic_exponential_trajectory(rate):
    prior_control = np.log([2., 4., 1.5, 3.])
    prior_treated = rate * prior_control
    prior_growth = growth_percent(prior_treated, prior_control)
    present_control = np.log(3.7)
    guesses = historical_projections(prior_growth, prior_treated, prior_control, present_control)
    expected = growth_percent(rate * present_control, present_control)
    assert guesses["division_normalized"] == pytest.approx(expected, abs=1e-10)
    assert guesses["regularized_rate"] == pytest.approx(expected, abs=1e-10)


def test_native_growth_switches_denominator_at_the_initial_count():
    np.testing.assert_allclose(growth_percent(np.log([.5, 1., 1.5, 2.]), np.log(2.)), [-50, 0, 50, 100])


def test_growth_forecasts_require_growing_controls_and_chronological_history():
    with pytest.raises(ValueError):
        historical_projections([1, 2, 3], [.2, .3, .4], [.4, .5, 0], .7)
    with pytest.raises(ValueError):
        historical_projections([1], [.2], [.4], .7)
