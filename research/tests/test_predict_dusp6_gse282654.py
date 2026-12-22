"""Model-only fixtures for the 24-hour EGF-versus-PBS RNA prediction."""
import copy
import math
import runpy
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def predict():
    return runpy.run_path(str(ROOT / "scripts/predict_dusp6_gse282654.py"))


def example():
    # Both control and EGF drift from their common starting amount. Using the
    # time-zero control denominator would give 4, whereas the paired answer is 2.
    traces = {}
    for dose, endpoint in ((0., 2.), (1., 3.), (1.56, 4.)):
        for tolerance in ("standard", "tight"):
            traces[(dose, tolerance)] = [1., endpoint]
    anchors = {"no_EGF": 2., "EGF_1nM": 3., "EGF_1nM_tight": 3.}
    return traces, anchors


def test_vehicle_at_same_time_and_one_nm_control(predict):
    traces, anchors = example()
    summary = predict["summarize"](traces, anchors)
    assert summary["EGF_over_PBS"][0] == 1
    assert summary["EGF_over_PBS"][1] == 2
    assert summary["log2_EGF_over_PBS"] == [0, 1]
    assert summary["reference_maximum_scaled_error"] == 0


@pytest.mark.parametrize("problem", ["zero", "nan", "short", "unequal_baseline",
                                     "tolerance", "wrong_control", "missing", "extra"])
def test_invalid_or_unreproduced_predictions_fail(predict, problem):
    traces, anchors = copy.deepcopy(example())
    if problem == "zero":
        traces[(0., "tight")][1] = 0.
    elif problem == "nan":
        traces[(1.56, "tight")][1] = math.nan
    elif problem == "short":
        traces[(0., "standard")] = [1.]
    elif problem == "unequal_baseline":
        traces[(1.56, "standard")][0] = 1.1
    elif problem == "tolerance":
        traces[(1.56, "standard")][1] = 4.01
    elif problem == "wrong_control":
        anchors["EGF_1nM"] = 2.
    elif problem == "missing":
        del traces[(1., "tight")]
    elif problem == "extra":
        traces[(3., "tight")] = [1., 2.]
    with pytest.raises(ValueError):
        predict["summarize"](traces, anchors)
