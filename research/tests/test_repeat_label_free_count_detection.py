import numpy as np
from repeat_label_free_count_detection import detection_inverse, fit_response


def test_identifies_false_positive_floor_and_calibration_sensitivity():
    counts = np.arange(0, 25, dtype=float)
    channels = np.column_stack((30 + 2 * counts, 4 * counts, 12 + counts, 70 - counts))
    background, sensitivity = fit_response(channels, counts)
    np.testing.assert_allclose(background[:3], [30, 0, 12], atol=1e-8)
    np.testing.assert_allclose(sensitivity[:3], [2, 4, 1], atol=1e-8)
    assert sensitivity[-1] == 0
    predictions = detection_inverse(channels, counts, channels[[0, 5, 15, 24]])
    np.testing.assert_allclose(predictions, [0, 5, 15, 24], atol=0.12)


def test_constant_calibrators_and_detector_permutations():
    channels = np.column_stack((np.arange(24), 2 * np.arange(24)))
    np.testing.assert_array_equal(
        detection_inverse(channels, np.full(24, 4), channels[:3]), [4, 4, 4]
    )
    values = np.sqrt(np.arange(24))
    a = detection_inverse(channels, values, channels[:4])
    b = detection_inverse(channels[:, ::-1], values, channels[:4, ::-1])
    np.testing.assert_allclose(a, b)
