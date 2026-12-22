import numpy as np
import pytest

from scripts.repeat_nci_binary_score import score_probabilities


def test_real_sampling_units_and_label_budget_are_preserved():
    y = np.array([0, 0, 1, 1])
    predictions = np.column_stack([[.1, .2, .8, .7], [.2, .3, .6, .6], [0., 0., 1., 1.]])
    names = ["context/pooled/physical_full", "context/pooled/logistic", "all/pooled/logistic"]
    report = score_probabilities(y, predictions, names, ["A", "A", "A", "B"], ["x", "x", "z", "z"],
                                 ["1", "2", "1", "2"], names[0], draws=64)
    m = report["methods"][names[0]]
    expected = ((.01+.04+.04)/3 + .09)/2
    assert m["brier"] == pytest.approx(expected)
    assert report["fields"]["matched"]["gain"] > 0
    assert report["fields"]["full_history"]["gain"] == pytest.approx(-expected)
    assert m["average_precision"] == pytest.approx(1)
    assert m["roc_auc"] == pytest.approx(1)
    assert sum(r["curves"] for r in m["reliability"]) == 4
    assert m["counts"] == {"tp": 2, "tn": 2, "fp": 0, "fn": 0}
    assert set(report["omitted_plan_date_gains"]) == {"1","2"}


def test_one_available_class_preserves_brier_and_unidentified_discrimination():
    names = ["context/pooled/physical_full", "context/pooled/other"]
    m = score_probabilities([0,0], [[.3,.5],[.4,.5]], names, ["a","b"], ["d","d"],
                            ["1","2"], names[0], draws=12)["methods"][names[0]]
    assert m["brier"] == pytest.approx(.125)
    assert m["sensitivity"] is None and m["average_precision"] is None
