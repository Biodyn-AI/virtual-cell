import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from scripts.repeat_nci_net_loss import curve_minimum, net_loss_scores


def test_three_physical_doses_share_cell_and_zero_is_not_a_net_loss():
    curve = np.array([3, 5, 3, 5, 3, 5])
    cell = np.array(["A", "B", "A", "B", "A", "B"])
    growth = np.array([19., 2., 0., -3., 25., 4.])
    cells, observed, predicted = curve_minimum(curve, cell, growth, growth[:, None])
    np.testing.assert_array_equal(cells, ["A", "B"])
    np.testing.assert_array_equal(observed, [0., -3.])
    np.testing.assert_array_equal(predicted[:, 0], observed)
    with pytest.raises(ValueError):
        curve_minimum(curve[:-1], cell[:-1], growth[:-1], growth[:-1, None])
    with pytest.raises(ValueError):
        curve_minimum(curve, np.array(["A", "B", "A", "B", "Z", "B"]), growth, growth[:, None])


def test_weighted_ranking_ties_and_cell_balanced_confusion():
    cells = np.array(["A", "A", "A", "B"])
    target = np.array([-1., 1., 0., -3.])
    pred = np.array([[-2., 0.], [-2., 0.], [1., 0.], [2., 0.]])
    report = net_loss_scores(cells, target, pred, ["one", "flat"], "one", draws=32)
    first, flat = (report["methods"][n] for n in ("one", "flat"))
    weights = np.array([1/6, 1/6, 1/6, 1/2])
    for j, entry in enumerate((first, flat)):
        expected = average_precision_score(target < 0, -pred[:, j], sample_weight=weights)
        assert entry["average_precision"] == pytest.approx(expected)
    assert first["curve_counts"] == {"tp": 1, "fp": 1, "tn": 1, "fn": 1}
    assert first["sensitivity"] == pytest.approx(.25)
    assert first["specificity"] == pytest.approx(.5)
    assert flat["precision"] is None
    assert flat["average_precision"] == pytest.approx(report["weighted_prevalence"])
    assert report["strongest"]["balanced_accuracy"]["best"] == ["flat"]


def test_undefined_ranking_or_balanced_accuracy_preserves_physical_counts():
    report = net_loss_scores(["A", "B"], [0., 4.], [[1., -1.], [0., -2.]],
                             ["all_clear", "alarm"], "all_clear", draws=12)
    assert report["observed_positive_curves"] == 0
    assert report["methods"]["alarm"]["curve_counts"]["fp"] == 2
    for name in ("average_precision", "balanced_accuracy"):
        assert report["strongest"][name]["gain"] is None
        assert report["strongest"][name]["valid_cell_bootstraps"] == 0
