import numpy as np
import pytest

from repeat_erk_receptor import disk_means, controls, earlier_pages


def test_disk_reads_xy_and_preserves_undefined_edges():
    pixels = np.arange(63).reshape(7, 9)
    centers = np.array([[3, 5], [8, 1], [3, 0]])
    values = disk_means(pixels, centers, 1)
    assert values[0] == pixels[5, 3]
    assert np.isnan(values[1:]).all()


def test_displaced_sample_excludes_neighbors_and_reverses_at_edge():
    centers = np.array([[20, 50], [71, 50], [158, 50]])
    points = controls(centers, centers, (120, 180))
    assert np.isnan(points[0]).all()
    np.testing.assert_array_equal(points[1:], [[121, 50], [108, 50]])


def test_requires_one_native_page_per_logged_pulse_and_an_earlier_event():
    registry = {"pulses": [20, 50, 80], "events": {"calibration": [20], "held": [80]}}
    assert earlier_pages(registry, 3) == [(0, 20)]
    with pytest.raises(ValueError):
        earlier_pages(registry, 2)
    registry["events"]["calibration"] = [80]
    with pytest.raises(ValueError):
        earlier_pages(registry, 3)
