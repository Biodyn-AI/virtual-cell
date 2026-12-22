import numpy as np
import pytest

from repeat_nci_plate_comparison import paired_plate_errors


def test_uses_every_distinct_ordered_plate_pair_with_identical_targets():
    measured = np.array([[1., 10., 4.], [7., 8., 1.], [3., 12., 6.]])
    predictions = np.array([[3., 5.], [11., 9.], [2., 3.]])
    errors = paired_plate_errors(measured, predictions)
    expected = []
    for source in range(len(measured)):
        for target in range(len(measured)):
            if source != target:
                forecasts = np.column_stack((predictions, measured[source]))
                expected.append(abs(forecasts - measured[target, :, None]))
    np.testing.assert_allclose(errors, np.mean(expected, axis=0))
    np.testing.assert_allclose(paired_plate_errors(measured[[2, 0, 1]], predictions), errors)


def test_two_identical_plates_have_zero_measurement_disagreement():
    plates = [[1., 2., 3.], [1., 2., 3.]]
    np.testing.assert_array_equal(paired_plate_errors(plates, np.array(plates[:1]).T), np.zeros((3, 2)))


@pytest.mark.parametrize("measured", [[[1., 2., 3.]], [[1., 2., 3.], [2., 3., np.nan]]])
def test_requires_two_complete_finite_three_dose_plates(measured):
    with pytest.raises(ValueError):
        paired_plate_errors(measured, np.zeros((3, 1)))
