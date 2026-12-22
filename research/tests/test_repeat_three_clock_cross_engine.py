import pytest

from repeat_three_clock_cross_engine import compare


def record(digest, points, count=None):
    return {"date": "20211119", "field": "XY003", "clocks": [
        {"hour": 24, "image_sha256": digest, "points_yx": points,
         "count": len(points) if count is None else count}
    ]}


def test_cross_engine_keys_pixels_and_points_independently():
    native = [record("raw", [[2., 4.], [3., 6.]])]
    port = [record("raw", [[3, 6], [2, 4]])]
    answer = compare(native, port)
    assert (answer["images"], answer["matching_center_sets"], answer["native_centers"]) == (1, 1, 2)
    assert compare(native, [record("raw", [[3, 5], [2, 4]])])["matching_center_sets"] == 0
    with pytest.raises(ValueError, match="pixel"):
        compare(native, [record("changed", [])])
    with pytest.raises(ValueError, match="duplicate"):
        compare(native + native, port)
    with pytest.raises(ValueError, match="center count"):
        compare(native, [record("raw", [[2, 4]], count=2)])
