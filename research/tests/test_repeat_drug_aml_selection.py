import numpy as np
from repeat_drug_aml_selection import historical_selection


def test_single_winner_weights_donors_then_labs_and_tie_by_name():
    names = ["robust_stack", "b", "a"]
    sites = {
        "one": [
            (
                np.array([[2, 2, 2], [0, 0, 3], [0, 0, 3]]),
                np.zeros(3),
                np.array(["A", "A", "B"]),
            )
        ],
        "two": [(np.array([[1], [0.2], [0.2]]), np.zeros(1), np.array(["P"]))],
    }
    winner, scores = historical_selection(names, sites)
    assert winner == "a"
    assert scores["a"]["relative_mae_mean"] == (0.75 + 0.2) / 2
