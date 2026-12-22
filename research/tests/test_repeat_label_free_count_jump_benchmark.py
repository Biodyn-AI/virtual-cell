import numpy as np
from repeat_label_free_count_jump_benchmark import compare_history


def test_history_weights_each_group_equally_and_uses_same_predictor_equivalence():
    y = np.zeros(4)
    folds = [
        {
            "site": "Alpha",
            "groups": ["g1", "g1", "g1", "g2"],
            "actual": y,
            "forecasts": {
                "coupled": np.array([0, 0, 0, 3]),
                "base": np.array([0, 0, 0, 3]),
                "other": np.zeros(4),
            },
        }
    ]
    scores, identical = compare_history(folds, ["coupled"])
    assert scores["Alpha"]["coupled"] == 1.0
    assert identical["Alpha"]["coupled"] == ["base"]
