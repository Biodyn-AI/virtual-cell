from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from multitask_amino import two_carbon, coupling_gain


def test_removing_one_of_three_carbons_preserves_mass_and_endpoint_labels():
    projected = two_carbon(np.eye(4))
    np.testing.assert_allclose(projected, [[1, 0, 0], [1/3, 2/3, 0], [0, 2/3, 1/3], [0, 0, 1]])
    np.testing.assert_allclose(projected.sum(axis=1), 1)


def test_gain_is_zero_without_change_or_for_anticorrelated_response():
    change = np.array([[0.1, -0.1, 0], [-0.1, 0.1, 0]])
    assert coupling_gain(change, -change) == 0
    assert coupling_gain(np.zeros_like(change), change) == 0
    np.testing.assert_allclose(coupling_gain(change, 0.5 * change), 0.5)
