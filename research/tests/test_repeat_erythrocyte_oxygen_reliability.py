import numpy as np
from repeat_erythrocyte_oxygen_reliability import reliability_curve


def test_independent_later_draw_ignores_the_measured_reference():
    gases = np.array([[28.0, 40, 7.4], [28.0, 40, 7.4]])
    values = reliability_curve(
        gases, gases, np.array([45.0, 67.0]), "severinghaus", 0.15, 0.04, 0.75, 0
    )
    np.testing.assert_allclose(values[0], values[1], rtol=0, atol=1e-12)


def test_partial_retention_is_informed_by_the_first_specimen_and_remains_bounded():
    gases = np.array([[28.0, 40, 7.4], [28.0, 40, 7.4]])
    values = reliability_curve(
        gases, gases, np.array([45.0, 67.0]), "dash", 0.15, 0.04, 0.75, 0.5
    )
    assert 0 < values[0] < values[1] < 100
