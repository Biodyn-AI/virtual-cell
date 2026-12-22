import numpy as np
import pytest

from repeat_adipocyte_pace import fit_weights, apply_weights


def test_known_transfer_is_recovered():
    earlier = np.arange(-3, 5, dtype=float)
    candidates = np.column_stack((earlier, np.ones_like(earlier), earlier**2))
    truth = 0.3 * earlier + 0.7
    weights = fit_weights(candidates, truth)
    np.testing.assert_allclose(weights, [0.3, 0.7, 0], atol=1e-8)
    np.testing.assert_allclose(apply_weights(candidates, weights), truth, atol=1e-8)


def test_refuse_nonfinite_and_nonconvex_inputs():
    with pytest.raises(ValueError):
        fit_weights(np.array([[np.nan]]), np.array([3.]))
    with pytest.raises(ValueError):
        apply_weights(np.array([[1., 2.]]), np.array([1.2, -0.2]))

