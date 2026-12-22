import numpy as np
import pytest
from repeat_drug_aml_copula import conditional_median, forecast_distribution


def test_single_component_median_is_analytic_conditional_mean():
    joint_mean = np.arange(5, dtype=float)[None, :]
    joint_covariance = np.eye(5)
    joint_covariance[0, 4] = joint_covariance[4, 0] = 0.5
    observed = np.array([[2.0, 1.0, 2.0, 3.0], [-4.0, 1.0, 2.0, 3.0]])
    median = conditional_median(observed, [1.0], joint_mean, [joint_covariance])
    np.testing.assert_allclose(median, [5.0, 2.0], atol=2e-6)


def test_constant_assay_is_reproduced_without_query_labels():
    calibrated = np.ones((16, 5)) * 0.69
    measured = np.ones((3, 4)) * 0.69
    prediction = forecast_distribution(
        calibrated, np.repeat("x", 16), measured, ["x", "y", "x"], 1
    )
    np.testing.assert_allclose(prediction, 0.69, atol=1e-8)
    with pytest.raises(ValueError, match="four"):
        forecast_distribution(
            calibrated, np.repeat("x", 16), calibrated[:3], ["x", "y", "x"], 1
        )


def test_two_components_condition_on_which_curve_shape_was_observed():
    means = np.array([[0.0] * 5, [3.0] * 5])
    covariances = np.repeat(np.eye(5)[None, :, :] * 0.09, 2, axis=0)
    posterior = conditional_median(
        np.array([[0.0] * 4, [3.0] * 4]), [0.5, 0.5], means, covariances
    )
    np.testing.assert_allclose(posterior, [0.0, 3.0], atol=2e-6)
