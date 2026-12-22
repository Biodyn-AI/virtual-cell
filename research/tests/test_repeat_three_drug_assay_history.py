import numpy as np
import pytest

from scripts.repeat_three_drug_assay_history import paired_site_losses


def test_same_donor_and_all_three_pairs_stay_together_across_assays():
    donors = np.array(["a", "b", "b", "a"])
    sites = np.array(["Broad", "Broad", "Sanger", "Sanger"])
    labels = np.zeros((4, 3))
    predictions = np.arange(24, dtype=float).reshape(4, 3, 2) / 24
    names, losses = paired_site_losses(donors, sites, labels, predictions)
    assert names == ["a", "b"]
    expected = (predictions ** 2).mean(axis=1)
    np.testing.assert_array_equal(losses["Broad"], expected[[0, 1]])
    np.testing.assert_array_equal(losses["Sanger"], expected[[3, 2]])


def test_an_unmatched_or_duplicate_donor_fails_closed():
    for donors in (["a", "b", "b", "c"], ["a", "a", "a", "b"]):
        with pytest.raises(ValueError):
            paired_site_losses(donors, ["Broad", "Broad", "Sanger", "Sanger"],
                               np.zeros((4, 3)), np.zeros((4, 3, 1)))
