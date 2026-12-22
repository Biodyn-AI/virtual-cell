import numpy as np

import pytest

from repeat_erk_akt_original_45 import design, linked_outcomes, put, signal


def test_query_contains_all_issue_cells_independent_of_future_tracking():
    first = {"old": (0.0, 0.1, "1")}
    issue = {"a": (1.0, 0.3, "7"), "b": (2.0, 0.5, "8")}
    end = {"survivor": (3.0, 0.9, "8")}
    keys, values = design(first, issue)
    assert keys == ["a", "b"]
    assert np.allclose(values[:, :2], [[1.0, 0.3], [2.0, 0.5]])
    assert np.allclose(values[:, 2:], [[0.0, 0.1, 1.5, 0.4]] * 2)
    assert np.isnan(linked_outcomes(keys, issue, end)[0])
    assert linked_outcomes(keys, issue, end)[1] == 3.0


def test_duplicate_track_never_matches_one_arbitrary_descendant():
    issue = {"a": (0.0, 0.1, "7")}
    end = {"x": (0.1, 0.2, "7"), "y": (0.9, 0.8, "7")}
    assert np.isnan(linked_outcomes(["a"], issue, end)[0])


def test_missing_original_intensity_is_unmeasured():
    assert np.isnan(signal("", "0.5"))
    assert np.isnan(signal("0.4", "NA"))


def test_missing_segmentation_placeholders_do_not_become_physical_objects():
    frame = {}
    put(frame, "0", (np.nan, np.nan, "16"), True)
    put(frame, "0", (np.nan, np.nan, "29"), True)
    assert not frame
    with pytest.raises(ValueError, match="measured reporter"):
        put(frame, "0", (0.0, np.nan, "16"), True)
    put(frame, "7", (0.0, np.nan, "16"), True)
    with pytest.raises(ValueError, match="Duplicated"):
        put(frame, "7", (0.0, np.nan, "29"), True)
