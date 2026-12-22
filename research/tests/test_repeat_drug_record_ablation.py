import numpy as np
import pytest

from repeat_drug_record_ablation import compare_errors


def test_endpoint_is_equally_weighted_by_family_and_controls_are_paired():
    truth = np.zeros(4)
    forecasts = np.array([[0, 1, 0], [1, 2, 1], [2, 3, 2], [8, 9, 8]])
    report = compare_errors(truth, forecasts, ["nominee", "worse", "copy"],
                            ["a", "a", "a", "b"], ["d", "e", "f", "d"],
                            [("matched", "nominee", "worse")],
                            {"new": ("nominee", ["worse", "copy"]),
                             "old": ("nominee", ["worse"])}, draws=256)
    assert report["mae"]["nominee"] == 4.5
    assert report["advantages"]["matched"]["crossed_95"] == pytest.approx([1, 1])
    assert report["strongest"]["new"]["crossed_95"] == pytest.approx([0, 0])
    assert report["strongest"]["old"]["observed"] == 1
    assert report["rank"]["nominee"] == report["rank"]["copy"] == 1


def test_incomplete_measurements_are_flagged():
    with pytest.raises(ValueError):
        compare_errors([1], [[np.nan]], ["a"], ["f"], ["d"], [], {}, draws=5)
