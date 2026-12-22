from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_protein_atlas import available_average, transport_delta


def test_available_average_ignores_absent_atlas_and_uses_backup_when_both_missing():
    a = np.array([[1.0, np.nan, np.nan]])
    b = np.array([[3.0, 5.0, np.nan]])
    np.testing.assert_array_equal(
        available_average(a, b, np.array([[0.0, 0.0, 7.0]])), [[2.0, 5.0, 7.0]]
    )


def test_anchor_shift_predicts_change_without_access_to_query_target():
    rng = np.random.default_rng(39)
    source = rng.normal(size=(100, 2))
    difference = rng.normal(size=(100, 2))
    outcome = np.c_[difference[:, 1], difference[:, 0]]
    out = transport_delta(
        source,
        source + difference,
        outcome,
        np.array([[1.0, 1.0]]),
        np.array([[2.0, 4.0]]),
        0.01,
    )
    assert out[0, 0] > 2.0 and 0.5 < out[0, 1] < 1.5
