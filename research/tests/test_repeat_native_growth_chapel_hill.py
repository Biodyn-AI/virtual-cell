import numpy as np
import pytest
from repeat_native_growth_chapel_hill import label_count, plane_range


def test_native_plane_ranges_use_original_four_channel_time_major_hyperstack():
    layout = {"offset": 124, "bytes": 16, "channels": 4, "frames": 288, "minutes": 10}
    assert plane_range(layout, 0) == (172, 187)
    assert plane_range(layout, 1) == (556, 571)
    with pytest.raises(ValueError):
        plane_range(layout, 48)


def test_instance_labels_not_number_of_pixels_or_maximum_and_binary_rejected():
    assert label_count(np.array([[0, 3, 5, 5], [6, 8, 8, 0]], dtype=">u2")) == 4
    with pytest.raises(ValueError, match="binary"):
        label_count(np.array([[0, 255], [255, 0]], dtype=">u2"))


def test_external_singleton_field_exposes_equal_errors_without_inferring_replication():
    from repeat_native_growth_chapel_hill import descriptive_errors

    ordered = descriptive_errors(
        ["one", "two", "three"], np.array([3.0, 1.0, 1.0]), 0.0
    )
    assert [(row["name"], row["rank"]) for row in ordered] == [
        ("two", 1),
        ("three", 1),
        ("one", 3),
    ]
    assert [row["error"] for row in ordered] == [1.0, 1.0, 3.0]
    assert all("success" not in row for row in ordered)
