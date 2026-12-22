import numpy as np
import pytest
from repeat_tabdpt_resident import validate_inputs, validate_outputs


def test_receiving_cases_share_their_original_context_without_transmitting_labels():
    x = np.zeros((2, 45, 128), np.float32)
    y = np.ones((2, 40), np.float32)
    assert validate_inputs({"a_x": x, "a_y": y}) == {"a": (5, 2, 2064)}
    for unsafe in (
        {"a_x": x},
        {"a_x": x, "a_y": y, "truth": y},
        {"a_x": x, "a_y": x[:, :, 0]},
    ):
        with pytest.raises(ValueError):
            validate_inputs(unsafe)


def test_native_forecasts_must_match_shape_and_finite_values():
    shape = {"fold": (2, 1, 2064)}
    validate_outputs({"fold": np.ones(shape["fold"], np.float32)}, shape)
    for wrong in (
        {},
        {"fold": np.ones((1, 2, 2064), np.float32)},
        {"fold": np.full(shape["fold"], np.nan, np.float32)},
    ):
        with pytest.raises(ValueError):
            validate_outputs(wrong, shape)
