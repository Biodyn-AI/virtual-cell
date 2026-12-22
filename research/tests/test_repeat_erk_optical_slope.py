import numpy as np
from repeat_erk_optical_slope import optical_fit


def test_slope_recovers_the_shared_fraction_after_removing_dose_effect():
    x = np.array([-2.0, 1.0, 3.0, -1.0, 2.0, -3.0])
    z = np.column_stack([np.ones(len(x)), [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]])
    y = 0.4 * x + z @ np.array([0.3, -1.2])
    slope, control = optical_fit(x, y, z, np.ones(len(x)))
    np.testing.assert_allclose(slope, 0.4, atol=1e-10)
    np.testing.assert_allclose(control, [0.3, -1.2], atol=1e-10)


def test_absent_independent_optical_variation_preserves_a_known_default():
    z = np.ones((5, 1))
    x = np.ones(5)
    b, adjust = optical_fit(x, np.arange(5.0), z, np.ones(5), fallback=0.2)
    assert b == 0.2
    np.testing.assert_allclose(adjust, [1.8])
