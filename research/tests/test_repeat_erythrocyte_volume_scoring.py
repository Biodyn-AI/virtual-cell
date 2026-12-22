import numpy as np
import pytest
from repeat_erythrocyte_volume_scoring import compare


def test_numeric_alias_precludes_all_named_advantage_and_distinct_rival_remains():
    y = np.array([80.0, 100.0])
    names = ["mechanism", "other_equation", "constant"]
    pred = np.array([[80, 100], [80, 100], [81, 102]])
    score = compare(y, pred, names, "mechanism")
    assert score["all"]["gain"] == 0
    assert score["distinct"]["gain"] == pytest.approx(1.5)
    assert score["rank"] == 1
    assert score["other_numerically_identical"] == ["other_equation"]


def test_family_adjustment_keeps_paired_effect_and_nominal_interval():
    truth = np.array([0.0, 0.0, 0.0, 0.0])
    names = ["nominee", "steady", "variable"]
    forecasts = np.array([[0, 1, 0, 1], [1, 1, 1, 1], [0, 3, 0, 4]])
    primary = compare(truth, forecasts, names, "nominee", family=57)
    followup = compare(truth, forecasts, names, "nominee", family=58)
    assert primary["all"]["gain"] == followup["all"]["gain"]
    assert primary["all"]["two_sided_95"] == followup["all"]["two_sided_95"]
    assert followup["all"]["search_adjusted_lower"] <= primary["all"]["search_adjusted_lower"]
