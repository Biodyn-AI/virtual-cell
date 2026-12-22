import numpy as np
import pytest

from repeat_nci_control_shift import curve_control_shift


def test_shift_uses_a_whole_profile_and_preserves_input_order():
    curve = [11, 12, 11, 12, 12, 11]
    dose = [2, 1, 0, 0, 2, 1]
    changes = np.log(2) * np.array([3., 0.1, -0.5, 0.3, -0.2, 0.4])
    shift, bands = curve_control_shift(curve, dose, changes, np.zeros(6))
    np.testing.assert_allclose(shift, [0.5, 0.2, 0.5, 0.2, 0.2, 0.5])
    np.testing.assert_array_equal(bands, [1, 0, 1, 0, 0, 1])


def test_band_boundaries_and_raw_signal_fold_units():
    change = np.repeat([0.25, 1.0], 3) * np.log(2)
    _, bands = curve_control_shift([4, 4, 4, 8, 8, 8], [0, 1, 2] * 2, change, np.zeros(6))
    np.testing.assert_array_equal(bands, [1, 1, 1, 2, 2, 2])


@pytest.mark.parametrize("doses", [[0, 1], [0, 1, 1]])
def test_each_curve_must_contain_all_three_distinct_doses(doses):
    with pytest.raises(ValueError):
        curve_control_shift(np.zeros(len(doses)), doses, np.zeros(len(doses)), np.zeros(len(doses)))
