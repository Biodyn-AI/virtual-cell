import numpy as np
import pytest
from repeat_actd_external_rates import signed_two_hour_change, center_source_rates, average_available


def test_spike_normalized_exponential_loss_and_growth_have_opposite_signs():
    start = np.array([4., 7.])
    slopes = np.array([-.25, .125])
    measurements = np.column_stack((start * 2**(3*slopes), start, start * 2**(6*slopes), start))
    np.testing.assert_allclose(signed_two_hour_change(measurements), 2*slopes)
    measurements[:, 0] = 0.
    np.testing.assert_allclose(signed_two_hour_change(measurements), 2*slopes)
    measurements[:, 2] = np.nan
    assert np.isnan(signed_two_hour_change(measurements)).all()


def test_centering_uses_only_training_genes_and_preserves_a_missing_source():
    values = np.array([[0., np.nan], [1., np.nan], [2., np.nan], [100., 2.]])
    fit = np.array([True, True, True, False])
    normalized = center_source_rates(values, fit)
    np.testing.assert_allclose(normalized[:, 0], [-.98, 0., .98, .98])
    assert np.isnan(normalized[:, 1]).all()
    np.testing.assert_allclose(average_available(np.array([[2., np.nan],[np.nan,np.nan],[0.,2.]])), [2., 0., 1.])


def test_rate_requires_two_ordered_post_and_baseline_pairs():
    with pytest.raises(ValueError):
        signed_two_hour_change(np.ones((4, 3)))
