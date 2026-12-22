import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_sparse_transfer import thin, transfer_features


def test_one_history_peptide_per_series_does_not_depend_on_file_order():
    d = pd.DataFrame(
        {
            "gene": ["X", "X", "X", "Y"],
            "physical": [0, 0, 1, 0],
            "sequence": ["A", "B", "C", "F"],
            "direct": [0.3, 0.4, 0.7, np.nan],
        }
    )
    a = thin(d)
    b = thin(d.iloc[::-1])
    assert (
        np.allclose(a.values, b.values) and list(a.index) == ["X"] and 0.49 < a.X < 0.56
    )


def test_history_features_exclude_source_own_protein_label():
    archive = {"A": {"X": (0.9, 0.2)}, "B": {"X": (0.85, 0.65)}}
    x1, first = transfer_features(np.array(["X"]), np.array([0.88]), archive, "A")
    archive["A"]["X"] = (0.2, 0.001)
    x2, second = transfer_features(np.array(["X"]), np.array([0.88]), archive, "A")
    assert np.array_equal(x1, x2) and all(
        np.array_equal(first[k], second[k]) for k in first
    )
