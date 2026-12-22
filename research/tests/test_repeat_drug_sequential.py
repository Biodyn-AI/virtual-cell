import numpy as np
from repeat_drug_sequential import crossed_gain


def test_crossed_reselected_rival_exact_constant_gain():
    families = np.repeat(["a", "b", "c", "d"], 2)
    drugs = np.tile(["x", "y"], 4)
    forecasts = np.array([[0.5] * 8, [0.625] * 8, [1.0] * 8])
    info = crossed_gain(forecasts, np.zeros(8), families, drugs, 0, 0.001, 600)
    assert info["lower_one_sided"] == 0.125
    assert info["gain"] == 0.125
    assert info["minimum_leave_one_family_gain"] == 0.125
    assert info["minimum_leave_one_drug_gain"] == 0.125
