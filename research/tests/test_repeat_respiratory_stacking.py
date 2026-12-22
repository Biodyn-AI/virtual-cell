from pathlib import Path
import numpy as np
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_penalty_pooling_and_ties_are_explicit():
    from repeat_respiratory_stacking import select, GRID

    anchor = np.array([0.4, 0.05, 0.55])
    np.testing.assert_array_equal(select(np.ones(len(GRID)), anchor, 0), anchor)
    loss = np.sum((GRID - np.array([1.0, 0.0, 0.0])) ** 2, axis=1)
    np.testing.assert_array_equal(select(loss, anchor, 0), [1, 0, 0])
    assert np.linalg.norm(select(loss, anchor, 100) - anchor) < np.linalg.norm(
        select(loss, anchor, 0.01) - anchor
    )
