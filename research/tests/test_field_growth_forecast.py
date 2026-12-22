from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_fractional_forecast_matches_two_known_geometric_steps_and_constant_growth_limit():
    from field_growth_forecast import count_forecast
    hours = np.array([24., 30., 36., 48.])
    np.testing.assert_allclose(count_forecast(16, 1., 1., hours), 16 * 2.**((hours-24.)/12.))
    np.testing.assert_allclose(count_forecast(16, 1., .5, hours)[[0,2,3]], [16., 16*2**.5, 16*2**.75])


def test_count_predictor_preserves_stationary_fields_and_declines_invalid_counts():
    from field_growth_forecast import external_forecasts
    for pred in external_forecasts([10,10,10], [36,48], .5).values():
        np.testing.assert_allclose(pred, [10,10])
    with pytest.raises(ValueError, match="positive"):
        external_forecasts([5,0,1], [48], .5)


def test_empirical_regression_uses_only_donors_and_weakly_shrinks_unseen_receivers():
    from field_growth_forecast import empirical_forecasts
    donor_counts = np.array([[10,15,20],[20,30,40],[8,12,16],[4,6,8]])
    ratios = np.full((4,2), .5)
    pred = empirical_forecasts([10,15,20], donor_counts, ratios)
    for val in pred.values():
        np.testing.assert_allclose(val, [20*2**.5]*2)
