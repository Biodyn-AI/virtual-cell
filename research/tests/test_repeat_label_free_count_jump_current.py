import numpy as np
import pytest
from repeat_label_free_count_jump_current import (
    calibrated_components,
    measured_instances,
)


def test_native_mask_uses_unique_actual_objects_and_full_image_area():
    instance = np.array([[0, 8, 8], [9, 0, 9]], dtype=np.uint16)
    out = measured_instances(instance, (2, 3))
    assert out["count"] == 2
    assert out["occupied_pixels"] == 4
    with pytest.raises(ValueError):
        measured_instances(instance, (3, 2))


def test_equal_input_count_calibration_matches_known_reference_offset():
    c = [
        {"count": 3, "occupied_pixels": 15},
        {"count": 7, "occupied_pixels": 35},
        {"count": 15, "occupied_pixels": 75},
    ]
    q = [{"count": 11, "occupied_pixels": 55}]
    out = calibrated_components(c, [7, 15, 31], q)
    assert np.isclose(out["calibrated_count"][0], 23)
    assert out["raw_count"][0] == 11
