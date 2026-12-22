from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_shared_responder_group_moves_before_nonresponders_and_meets_means():
    from competitive_population_shrink30_penetrance import respond

    sample = np.array([[2, 0, 2, 2], [3, 1, 5, 5], [0, 0, 0, 0], [0, 0, 3, 7]], dtype=np.float32)
    means = np.array([2, 2, 1, 1], dtype=np.float32)
    cells = respond(sample, means, 0.5, 10)
    np.testing.assert_allclose(cells.mean(axis=1, dtype=float), means, atol=1e-7)
    np.testing.assert_allclose(cells[0], [4, 0, 2, 2])
    np.testing.assert_allclose(cells[1], [0, 0, 4, 4])
    np.testing.assert_allclose(cells[2], [2, 2, 0, 0])
    np.testing.assert_allclose(cells[3], [0, 0, 1.2, 2.8], rtol=1e-6)


def test_responders_fill_before_secondary_cells_and_respect_marginal_ceiling():
    from competitive_population_shrink30_penetrance import respond

    sample = np.array([[0, 2, 2, 0], [0, 0, 0, 0]], dtype=np.float32)
    means = np.array([9.5, 10], dtype=float)
    cells = respond(sample, means, 0.25, 10)
    np.testing.assert_allclose(cells.mean(axis=1), means)
    assert np.all((cells >= 0) & (cells <= 10))
    assert cells[0, 0] == 10
    with pytest.raises(ValueError):
        respond(sample, np.array([1, 11]), 0.25, 10)
