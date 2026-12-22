from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_empirical_reliability_is_one_for_repeated_measurements_and_zero_for_opposed_signal():
    from competitive_wtc_recurrence30_agreement import reliability

    x = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert reliability(x, x) == 1.0
    assert reliability(x, -x) == 0.0
    assert reliability(x, np.zeros_like(x)) == 0.0
    assert reliability(np.zeros_like(x), np.zeros_like(x)) == 0.0


def test_common_and_intervention_effect_estimates_keep_their_separate_recurrence():
    from competitive_wtc_recurrence30_agreement import components

    average = np.array([2.0, 4.0, 6.0])
    residual = np.array([[-1.0, 1.0, 0.0], [1.0, -1.0, 0.0]])
    first, second = average + residual, average - residual
    common, specific, weights = components(np.stack((first, second)))
    assert weights == (1.0, 0.0)
    np.testing.assert_array_equal(common, average)
    np.testing.assert_array_equal(specific, 0)
