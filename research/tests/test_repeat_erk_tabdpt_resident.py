import numpy as np
import pytest
from repeat_erk_tabdpt_resident import capture_inputs, rebroadcast_regression


def test_regression_rebroadcast_preserves_the_original_average():
    rng = np.random.default_rng(42)
    original = rng.normal(size=(5, 2048)).astype("f4")
    received = sum(
        rebroadcast_regression(original, i)[:, 0, 16:] for i in range(8)
    ) / np.float32(8)
    np.testing.assert_array_equal(received, original)


def test_refuse_mutated_transformed_receiving_inputs():
    xs = np.zeros((1, 6, 128), dtype="f4")
    y = np.zeros((1, 4), dtype="f4")
    saved = {"case_00_x": xs.copy(), "case_00_y": y.copy()}
    capture_inputs(saved, "case_00", xs, y)
    xs[0, -1, 0] = 9
    with pytest.raises(ValueError, match="original"):
        capture_inputs(saved, "case_00", xs, y)
