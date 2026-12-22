from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_painting_history_score import external_choice


def test_equal_site_weight_is_invariant_to_lab_scale_and_ties_are_stable():
    def row(scores):
        return {"scores": {k: {"mae": v} for k, v in scores.items()}}

    ref = "statistical/calibration_median"
    scores = {
        "7": row({ref: 2, "a": 1, "b": 1}),
        "15": row({ref: 200, "b": 150, "a": 150}),
    }
    selected = external_choice(scores)
    assert selected["method"] == "a"
    assert selected["normalized"]["a"] == 0.625
    del scores["15"]["scores"]["a"]
    with pytest.raises(ValueError):
        external_choice(scores)
