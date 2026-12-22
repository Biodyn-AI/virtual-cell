from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from superiority_carbon_slowdown import relaxation


def test_irregular_sampling_recovers_exact_first_order_relaxation():
    t = np.array([0.25, 0.5, 1.0])

    def values(hours):
        label = 0.7 * (1 - np.exp(-2 * np.asarray(hours)))
        return np.stack((1 - label, 0.6 * label, 0.4 * label), axis=-1)

    np.testing.assert_allclose(relaxation(t, values(t), 3.0), values(3.0), atol=1e-8)


def test_plateau_and_direction_reversal_suppress_extrapolation():
    t = [0.25, 0.5, 1.0]
    y = np.array([[0.9, 0.1], [0.5, 0.5], [0.5, 0.5]])
    np.testing.assert_array_equal(relaxation(t, y, 3), y[-1])
    y[-1] = [0.7, 0.3]
    np.testing.assert_array_equal(relaxation(t, y, 3), y[-1])
    with pytest.raises(ValueError):
        relaxation([1, 1, 1], y, 3)
