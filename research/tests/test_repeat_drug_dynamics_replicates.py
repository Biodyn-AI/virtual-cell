import numpy as np
from repeat_drug_dynamics_replicates import repeat_gain


def test_a_well_never_appears_in_its_own_reference():
    y = np.array([0.0, 2.0, 8.0])
    p = y.copy()
    assert np.allclose(repeat_gain(y, p, np.ones((1, 3), int)), [(5.0 + 2.0 + 7.0) / 3])
    assert np.allclose(repeat_gain(y, p, np.array([[2, 1, 0]])), [2.0])
