"""Audit balances grids first and lines second, including incomplete designs."""

import numpy as np

from scripts import growth1129_audit as audit


def test_independent_grid_and_line_replay():
    weights = audit.weights(["a", "a", "b"], [2, 1, 1])
    np.testing.assert_array_equal(
        weights.toarray(), [[0.25, 0.25, 0.5, 0], [0, 0, 0, 1]]
    )
    costs = weights @ np.array([10, 6, 2, 7])
    np.testing.assert_allclose(costs, [5, 7])
