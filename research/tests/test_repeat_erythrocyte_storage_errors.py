import numpy as np
from repeat_erythrocyte_storage_errors import (
    absolute_error_components,
    signed_movements,
)


def test_forecast_and_observed_movements_share_the_actual_unequal_clocks():
    first = np.array([[30.0, 3.0], [20.0, 8.0]])
    second = np.array([[24.0, 6.0], [18.0, 10.0]])
    end = np.array([[22.0, 10.0], [16.0, 12.0]])
    initial, later = signed_movements(first, second, end, [[2.0], [1]], [[4.0], [2]])
    np.testing.assert_allclose(initial, [[3, 1.5], [2, 2]])
    np.testing.assert_allclose(later, [[0.5, 1], [1, 1]])


def test_center_bias_and_dispersion_sum_to_donor_mean_absolute_error():
    error = np.array([[-2.0, 1.0], [2.0, 3.0], [3.0, 2.0]])
    parts = absolute_error_components(error)
    np.testing.assert_allclose(parts["signed_bias"], [1, 2])
    np.testing.assert_allclose(parts["mean_absolute_error"], [7 / 3, 2])
    np.testing.assert_allclose(parts["opposing_individual_errors"], [4 / 3, 0])
