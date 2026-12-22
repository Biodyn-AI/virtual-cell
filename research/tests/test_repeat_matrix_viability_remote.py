import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_matrix_viability_remote import arithmetic


def test_pair_weights_and_rival_selection_are_independent_of_replicate_counts():
    predicted = np.array([[0, 0, 2], [0, 0, 2], [0, 12, 4]], float)
    observed = np.array([0, 0, 12])
    groups = np.array([[0, 0, 1], [1, 2, 1]])
    report = arithmetic(predicted, observed, groups, 2, 200)
    np.testing.assert_allclose(report["mae"], [6, 0, 5])
    assert report["rank"] == 2
    assert report["rows"] == 3
