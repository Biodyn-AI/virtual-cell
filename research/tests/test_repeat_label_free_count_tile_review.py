import numpy as np
import pytest
from repeat_label_free_count_tile_review import aligned_trial


def test_repeated_calibration_cannot_enter_evaluation_and_source_counts_must_match():
    rows = {
        str(i): {"site": "S", "count": i, "group": "date", "tiles": np.zeros((16, 15))}
        for i in [1, 2, 3]
    }
    split = {"site": "S", "calibration": ["1"], "held": ["2", "3"]}
    fold = {"site": "S", "groups": ["date", "date"], "actual": [2, 3]}
    assert aligned_trial(rows, split, fold)[1][1].tolist() == [2, 3]
    with pytest.raises(ValueError):
        aligned_trial(rows, dict(split, calibration=["2"]), fold)
    with pytest.raises(ValueError):
        aligned_trial(rows, split, dict(fold, actual=[3, 2]))
