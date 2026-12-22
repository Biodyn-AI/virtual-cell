import numpy as np
from repeat_three_clock_stardist import normalize, held_reference, agreement


def test_sparse_fluorescent_image_preserves_signal_even_if_high_quantile_is_zero():
    raw = np.full((100, 100), 7, np.uint8)
    raw[12, 12] = 17
    prepared = normalize(raw, 99.8)
    assert prepared[12, 12] == 2 and np.count_nonzero(prepared) == 1


def test_four_prespecified_unique_fields_keep_twelve_new_images_separate():
    roster = [{"date": str(i), "field": str(j)} for i in range(6) for j in range(6)]
    withheld = held_reference(roster)
    assert len({(r["date"], r["field"]) for r in withheld}) == 12
    assert {r["hour"] for r in withheld} == {0, 12, 24}
    assert agreement([2]*12, [2]*12)["accepted"]
    assert not agreement([2]*12, [5]*12)["accepted"]
