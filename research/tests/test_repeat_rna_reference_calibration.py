import numpy as np
import pytest
from repeat_rna_reference_calibration import align_rows, compare, exact_aliases


def test_keyed_join_reorders_and_rejects_repeated_or_wrong_cases():
    assert align_rows(["a", "b"], ["b", "a"]).tolist() == [1, 0]
    for wrong in (["b", "b"], ["b", "c"], ["b"]):
        with pytest.raises(ValueError):
            align_rows(["a", "b"], wrong)


def test_tied_nominee_remains_a_competitor_and_each_draw_reselects():
    values = np.array([[0.5, 0.5, 0, 1], [0.5, 0.5, 1, 0]])
    names = ["nominee", "alias", "a", "b"]
    summary = compare(values, np.zeros(2), names, "nominee", 1024, 17)
    assert exact_aliases(values, names) == [["nominee", "alias"]]
    assert summary["nominee"]["rank"] == 1
    assert summary["all_competitors"]["interval_95"] == [-0.5, 0.0]
    assert summary["methods"]["alias"]["gap_interval_95"] == [0.0, 0.0]
    assert summary["tie_groups_by_point_mae"] == [names]
