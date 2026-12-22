import numpy as np
from repeat_nci_context_fit import subset_indices, cutoff, nomination


def test_select_only_declared_labels_and_order():
    ids = np.array(["c", "b", "a"])
    np.testing.assert_array_equal(subset_indices(ids, np.array(["a", "c"])), [2, 0])
    import pytest

    for target in (["z"], ["c", "c"]):
        with pytest.raises(ValueError):
            subset_indices(ids, np.array(target))


def test_cut_and_freeze():
    dates = np.array(["01", "02", "03", "04", "05", "02", "04", "06", "08", "10"])
    labs = np.array(["FF"] * 5 + ["FG"] * 5)
    fit, valid = cutoff(dates, labs)
    np.testing.assert_array_equal(np.flatnonzero(fit), [0, 1, 2, 5])
    np.testing.assert_array_equal(np.flatnonzero(valid), [3, 4, 8, 9])
    names = ["a", "b"]
    site = np.array(["FF", "FF", "FG", "FG"])
    cells = np.array(["1", "2", "1", "2"])
    y = np.zeros(4)
    predicted = np.array([[1.0, 2.0], [1, 2.0], [4, 2.0], [4, 2.0]])
    winner, ratios = nomination(names, predicted, y, np.ones(4) * 2, site, cells)
    assert winner == "b" and ratios["FG"]["b"] == 1
