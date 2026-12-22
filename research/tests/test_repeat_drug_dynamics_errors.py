import numpy as np
from repeat_drug_dynamics_errors import describe


def test_acceleration_is_measured_relative_to_the_early_trajectory():
    report = describe(
        np.array([1.0, -0.5, 0.0]),
        np.array([0.5, -0.5, 0.5]),
        np.array([0.5, 0.0, 0.0]),
        np.array([0.4, -0.2, 0.2]),
    )
    assert report["rows"] == 3 and report["declining"]["rows"] == 1
    assert (
        report["future_accelerated"]["rows"] == 1
        and report["future_decelerated"]["rows"] == 2
    )
    assert report["declining"]["nominee_signed_bias"] == 0.0
