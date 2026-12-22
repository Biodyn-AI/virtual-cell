import numpy as np
from repeat_label_free_count_axial import axial_coverage


def test_three_dimensional_object_ids_and_section_offsets():
    slices = [(0, [1, 2]), (1, [2]), (2, [1, 3]), (3, [3, 4]), (4, [4])]
    r = axial_coverage(slices, 2)
    assert r["whole_volume"] == 4
    assert r["middle_section"] == 2
    assert r["adjacent_one"] == 4
    assert np.isclose(r["fraction_intersecting_middle"], 0.5)
    assert r["objects_without_middle"] == [2, 4]


def test_empty_physical_field_keeps_its_zero_counts():
    row = axial_coverage([(0, [0]), (1, [0])], 1)
    assert row["whole_volume"] == row["middle_section"] == 0
    assert row["fraction_intersecting_middle"] is None


def test_axial_strata_account_for_empty_volumes_and_increasing_section_depth():
    import pytest
    from repeat_label_free_count_section_review import section_rows

    labels = [
        {"whole_volume": f, "middle_section": s, "adjacent_one": s, "adjacent_three": f}
        for f, s in [(0, 0), (4, 4), (4, 2), (4, 1)]
    ]
    reference, strata = section_rows(labels)
    assert reference["middle_section"].tolist() == [0, 4, 2, 1]
    assert all(mask.sum() == 1 for k, mask in strata.items() if k != "all")
    with pytest.raises(ValueError):
        section_rows([dict(labels[1], adjacent_three=1)])
