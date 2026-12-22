from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_matrix_decrease import to_viability, to_growth, partial_matrix


def test_invertible_nci_scale_including_cell_loss_and_plateau():
    r = np.array([0.2, 0.3, 0.8, 0.1])
    growth = np.array([-30.0, 0, 50, 130])
    np.testing.assert_allclose(to_growth(to_viability(growth, r), r), growth)
    np.testing.assert_allclose(
        to_viability(np.array([-100, 0, 100]), 0.20), [0, 20, 100]
    )


def test_constructs_only_registered_sides_and_neighbors():
    x = np.array([*np.arange(8), 0.5, 0.5, 20, 30, 40, 75, 60, 55, 100, 20])[None, :]
    grids, ratios = partial_matrix(x)
    assert np.isnan(grids[0, 2, 2])
    np.testing.assert_equal(np.isfinite(grids).sum(), 15)
    np.testing.assert_allclose(to_growth(grids[0, 1:, 0], ratios[0]), [20, 30, 40])
    np.testing.assert_equal(grids[0, 0, 0], 100)
