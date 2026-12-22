import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_sparse_growth_independent import balanced, compound_draw, run_changes


def test_equal_plate_then_compound_then_dose():
    labs = np.array(["p1", "p1", "p1", "p2"])
    drugs = np.array(["a", "a", "b", "b"])
    scores = np.array([[0.0], [4.0], [10.0], [30.0]])
    np.testing.assert_array_equal(balanced(scores, labs, drugs), [18.0])
    cube = np.array([[[2.0], [10.0]], [[np.nan], [30.0]]])
    resampled = compound_draw(
        cube, np.array([[1, 1], [1, 0], [0, 1]]), np.array([[1, 1], [2, 0], [2, 0]])
    )
    np.testing.assert_allclose(resampled[:, 0], [18.0, 2.0, np.nan])


def test_run_repeats_rebuild_count_means_before_taking_log():
    early = np.array([[1.0, 2.0], [3.0, 6.0]])
    late = np.array([[3.0, 2.0], [np.nan, 10.0]])
    fixed, paired = run_changes(early, late, [0, 0])
    np.testing.assert_allclose(fixed, np.log2([4 / 3, 3 / 5]))
    np.testing.assert_allclose(paired, np.log2([4 / 2, 3 / 3]))
