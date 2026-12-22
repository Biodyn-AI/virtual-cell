import numpy as np
from repeat_native_growth_centers import compare_centers


def test_separated_regions_can_share_a_label_and_distinct_spot_id():
    pixels = np.array([[1, 0, 1, 0, 2], [1, 0, 0, 0, 2]])
    positions = [("a", 0.0, 0.0), ("b", 1.0, 0.0), ("c", 2.0, 0.0)]
    report = compare_centers(pixels, positions, 2.0)
    assert report["unmatched_labels"] == []
    assert report["centers_on_background"] == 0
    assert report["repeated_labels"] == [
        {"label": 1, "spot_ids": ["a", "b"], "connected_regions": 2, "center_components": [1, 2]}
    ]
