import numpy as np
import pytest
from repeat_drug_tabicl_transfer import hierarchy, response_bins


def test_response_bins_uses_calibration_statistics_only():
    seen = np.array(
        [
            [1, 0.8, 0.4, 0.1],
            [0.6, 0.6, 0.7, 0.65],
            [0.5, 0.4, 0.5, 0.5],
            [1.0, 0.8, 0.4, 0.2],
        ]
    )
    training = np.array([True, True, False, False])
    site = np.array(["s"] * 4)
    a = response_bins(seen, site, training)
    seen[3] = [900, -900, 900, -900]
    np.testing.assert_equal(a[:3], response_bins(seen, site, training)[:3])


def test_transfer_gates_never_use_query_y_and_prediction_respects_convex_hull():
    x = np.array(
        [[0.2, 0.7], [0.3, 0.5], [0.4, 0.8], [0.9, 0.6], [0.6, 0.2], [0.6, 0.7]]
    )
    site = np.array(["s"] * 6)
    drug = np.array(["x", "x", "z", "z", "x", "z"])
    fam = np.array(list("abcdef"))
    y = np.array([0.3, 0.4, 0.7, 0.65, np.nan, np.nan])
    cal = np.isfinite(y)
    bins = np.array([0, 1, 1, 1, 2, 1])
    v = hierarchy(x, y, site, drug, fam, bins, cal)
    for tag, a in v.items():
        assert (
            np.isfinite(a).all()
            and (a >= x[~cal].min(1) - 1e-8).all()
            and (a <= x[~cal].max(1) + 1e-8).all()
        ), tag
    with pytest.raises(ValueError, match="hidden"):
        hierarchy(x, np.nan_to_num(y), site, drug, fam, bins, cal)
