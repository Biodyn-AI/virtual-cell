import numpy as np
import pytest
from repeat_rna_splicing_release import compare, strata, expected_names, counts_fraction


def test_missing_later_rna_remains_missing_and_strongest_rival_is_reselected():
    y = counts_fraction(np.array([2, 0, 9]), np.array([2, 0, 1]))
    assert np.isnan(y[1])
    v = np.array([[0.4, 0.4, 0.6], [0.6, 0.6, 0.35], [0.4, 0.4, 0.6], [0.6, 0.6, 0.35]])
    t = np.array([0.4, 0.35, 0.4, 0.35])
    q = compare(
        t, v, ["native/calibrated_two_pool", "duplicate", "rival"], np.arange(4), 96, 17
    )
    assert q["all_equal_predictions"] == ["duplicate"]
    assert q["strongest_distinct"] == "rival"
    assert q["all_competitors"]["ordinary"][1] <= 1e-14
    assert (
        q["distinct_competitors"]["ordinary"][0]
        < 0
        < q["distinct_competitors"]["ordinary"][1]
    )


def test_precursor_coverage_requires_both_early_clocks_and_all_published_models():
    c = np.array([[2, 3, 7, 3, 2, 3, 4, 6], [1, 1, 7, 1, 2, 3, 5, 7]])
    assert strata(c).tolist() == [True, False]
    assert len(expected_names("native")) == 29
    assert len(expected_names("kumo_large")) == 4
