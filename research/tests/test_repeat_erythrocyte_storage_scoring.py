import numpy as np
import pytest
from repeat_erythrocyte_storage_scoring import compare, sign_test


def test_three_bags_cannot_reach_five_percent_even_with_three_wins():
    assert sign_test([1, 2, 1]) == pytest.approx(0.125)
    assert sign_test([0, 0, 0]) == 1.0


def test_rival_is_reselected_within_donor_draw_and_method_alias_is_disclosed():
    # Two rivals dominate different donors and a separately named candidate alias is present.
    loss = np.array([[1.0, 0.0, 4.0, 1.0], [1.0, 4.0, 0.0, 1.0], [1.0, 0.0, 4.0, 1.0]])
    report = compare(
        loss,
        ["VC", "left", "right", "same"],
        "VC",
        np.array([False, False, False, True]),
    )
    assert report["all"]["point_gain"] == 0.0
    assert report["distinct"]["point_gain"] == pytest.approx(1 / 3)
    assert report["distinct"]["two_sided_95"][0] < 0.0
    assert report["all"]["tied_at_nominee"] == 2
