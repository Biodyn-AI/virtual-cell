import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_matrix_viability_verify import source_features


def test_reconstructs_neighbors_and_monos_from_physical_doses_in_any_order():
    ax = np.array([0.3, 1.0, 3.0])
    bx = np.array([2.0, 3.0, 5.0])
    records = []
    for a in ax:
        for b in bx:
            if a == 1 and b == 3:
                continue
            records.append((a, b, 10 * a + b, 3 * a, 2 * b))
    grid = pd.DataFrame(
        records, columns=["a", "b", "response", "single_a", "single_b"]
    ).sample(frac=1, random_state=8)
    actual = source_features(grid)
    np.testing.assert_allclose(actual[:8], [5, 6, 8, 12, 15, 32, 33, 35])
    np.testing.assert_allclose(actual[8:], [0.9, 3, 9, 4, 6, 10, *ax, *bx])


def test_repeat_doses_compare_native_decimal_strings_without_precision_binning():
    from repeat_matrix_viability_verify import exact_design

    forward = exact_design("A", "B", "1.23000000000", "2e-6")
    assert forward == exact_design("B", "A", "0.000002", "1.230")
    assert forward != exact_design("B", "A", "0.000002000001", "1.230")
