import numpy as np
import pytest
from repeat_label_free_count_jump_optical import (
    capture,
    matching_size,
    optical_summaries,
)


def test_matching_uses_distinct_objects_and_reassigns_competing_pairs():
    # A greedy first-edge choice could strand the second bright object.
    a = np.array([[0, 1], [0, 0]])
    b = np.array([[0, 0], [0, 2]])
    assert matching_size(a, b, 1) == 2
    assert matching_size(a, b[:1], 1) == 1
    assert matching_size(a[:0], b, 1) == 0


def test_chapman_and_marginal_controls_on_known_capture():
    out = capture(9, 14, 4)
    assert out == {"bright": 9, "dark": 14, "union": 19, "matched": 4, "chapman": 29.0}
    assert capture(0, 0, 0)["chapman"] == 0
    with pytest.raises(ValueError):
        capture(3, 5, 4)


def test_real_and_shifted_matches_share_all_marginals():
    y, x = np.indices((80, 80))
    image = np.zeros((80, 80))
    for cx, cy in [(16, 20), (35, 40), (60, 53)]:
        image += 40 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 8)
        image -= 40 * np.exp(-((x - cx - 3) ** 2 + (y - cy) ** 2) / 8)
    features = optical_summaries(image)
    assert len(features) == 60
    assert any(
        features[f"match_real_r{r}_m{m}_matched"] > 0 for r in (2, 4, 8) for m in (1, 2)
    )
    for r in (2, 4, 8):
        for m in (1, 2):
            for feature in ["bright", "dark"]:
                assert (
                    features[f"match_real_r{r}_m{m}_{feature}"]
                    == features[f"match_shift_r{r}_m{m}_{feature}"]
                )
