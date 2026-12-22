from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_matrix_monotherapy_score import select, selection_errors, REFERENCE


def test_minimax_selection_and_label_tie_break_with_equal_pair_weights():
    actual = np.zeros(4)
    pair = np.array(["a", "a", "a", "b"])
    assert (
        selection_errors({REFERENCE: np.array([3, 3, 3, 7])}, actual, pair)[REFERENCE]
        == 5
    )
    errors = {
        "FF": {REFERENCE: 4, "both_b": 3.92, "both_a": 3.92, "ff_only": 2},
        "FG": {REFERENCE: 7, "both_b": 6.86, "both_a": 6.86, "ff_only": 8},
    }
    assert select(errors)["nominee"] == "both_a"
